"""The study's results, from the sweeps (out/*.jsonl, see README) and from
direct runs of the final chips. Each command writes results/<name>.json.

    python3 results.py table out/gemm_C.jsonl   # cheapest design per format, and one chip for all formats
    python3 results.py frontier                 # per kernel, design, format: utilization and energy vs area
    python3 results.py final                    # the final B and C chips on every kernel and format
    python3 results.py gather                   # Muon alone: MoE row gathers and scatters vs smem banking

The sweeps `frontier` reads (KERNELS), for o in C B (file suffix _C / _B;
the GEMM sweep of C has none):
    python3 sweep.py --options $o --out out/tw128_none_$o.jsonl
    python3 sweep.py --options $o --epi gelu --out out/hbm128_gelu_$o.jsonl
    python3 sweep.py --options $o --epi requant --out out/hbm128_requant_$o.jsonl
    python3 sweep.py --options $o --epi transpose --epi-dst smem --tblk 8 --out out/sm128_transpose_b8_$o.jsonl
    python3 sweep.py --options $o --workloads projqk --tblk 8 --cluster-bus 128 --out out/projqk_cb128_b8_$o.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
from pathlib import Path

import archs
import energy
import runner
import sweep

HERE = Path(__file__).resolve().parent
OUT, RES = HERE / "out", HERE / "results"
DTYPES = sweep.DTYPES
TARGET = 0.95
# Kernel -> (sweep of C, sweep of B, sweep.set_knobs arguments).
KERNELS = {
    "GEMM": ("tw128_none", "tw128_none_B", {}),
    "GELU": ("hbm128_gelu_C", "hbm128_gelu_B", dict(epi="gelu")),
    "requant": ("hbm128_requant_C", "hbm128_requant_B", dict(epi="requant")),
    "transpose": ("sm128_transpose_b8_C", "sm128_transpose_b8_B", dict(epi="transpose", epi_dst="smem", tblk=8)),
    "proj + QK^T": ("projqk_cb128_b8_C", "projqk_cb128_b8_B", dict(tblk=8, projqk=True, cluster_bus=128)),
}
# The final chips: one smem bank of 8 x 32 B macros (XOR swizzle), Atlas port
# 256 B/cycle, an accumulator of 2 x 128 B banks (C: 3 tiles, B: 4), cluster
# bus 128 B/cycle; each format runs kc = its array depth.
FINAL_BUS = 128
FINAL = {o: dict(banks=1, subbanks=8, width=256, swizzle=True, atlas_port=256, tmem_cols=2, tmem_w=1024,
                 n_acc=n * archs.TILE * archs.TILE * 4 // 4096) for o, n in (("C", 3), ("B", 4))}
FIELDS = {f.name for f in fields(archs.Design)}


def load(path: Path) -> list[dict]:
    """The designs of a sweep with their utilization per workload; the
    sweep's knobs (from its meta) are set in archs."""
    args = json.loads(path.with_suffix(".meta.json").read_text())["args"]
    sweep.set_knobs(args.get("epi"), args.get("epi_dst") or "hbm", args.get("tblk", 0),
                    "projqk" in args["workloads"], args.get("cluster_bus") or 64)
    rows, seen = [], set()
    for line in open(path):
        r = json.loads(line)
        dd = {k: v for k, v in r["design"].items() if k in FIELDS}
        dd["layout"] = "flat" if dd["layout"] == "flat" else "banked"   # older sweeps: "split" = "banked"
        d = archs.Design(**dd)
        if d in seen or archs.valid(d):
            continue
        seen.add(d)
        a = archs.area(d)
        u = {w: (r["runs"].get(w) or {}).get("util") for w in args["workloads"]}
        if a is None or a["macro_count"] >= archs.MAX_MACROS or None in u.values():
            continue
        rows.append({"d": d, "area": a["total"], "u": u, "min": min(u.values()), "label": d.label()})
    return rows


def one_chip(rows: list[dict]) -> dict:
    """option -> (area, {dtype: row}): the cheapest hardware passing every
    format (each format its own kc); its area is that of its largest format."""
    hw = ("option", "banks", "subbanks", "width", "swizzle", "layout", "atlas_port", "tmem_cols", "tmem_w", "n_acc")
    best = defaultdict(dict)
    for r in rows:
        if r["min"] >= TARGET:
            k = tuple(getattr(r["d"], f) for f in hw)
            if r["d"].dtype not in best[k] or r["area"] < best[k][r["d"].dtype]["area"]:
                best[k][r["d"].dtype] = r
    out = {}
    for k, m in best.items():
        if len(m) == len(DTYPES):
            a = max(r["area"] for r in m.values())
            if k[0] not in out or a < out[k[0]][0]:
                out[k[0]] = (a, m)
    return out


def table(path: str) -> None:
    rows = load(Path(path))
    print(f"{len(rows)} designs. Cheapest >= {TARGET:.0%} on every workload:")
    for dt in DTYPES:
        for opt in "BC":
            ok = [r for r in rows if r["d"].dtype == dt and r["d"].option == opt and r["min"] >= TARGET]
            if ok:
                w = min(ok, key=lambda r: r["area"])
                print(f"  {dt:9} {opt}: {w['area'] / 1e3:6.1f}k  {w['label']}")
    for opt, (a, m) in sorted(one_chip(rows).items()):
        print(f"one chip {opt}: {a / 1e3:.1f}k  " + "  ".join(f"{dt} {m[dt]['min'] * 100:.1f}%" for dt in DTYPES))


def frontier() -> dict:
    """Per kernel, design and format: the utilization frontier (the best
    worst-case utilization for the area; a point is kept when it gains
    > 0.2 points) and, among designs >= 95 %, the energy frontier, the
    cheapest and the lowest-energy design."""
    res = {}
    for kern, (fc, fb, _) in KERNELS.items():
        for opt, f in (("C", fc), ("B", fb)):
            rows = load(OUT / f"{f}.jsonl")
            for dt in DTYPES:
                mine = [r for r in rows if r["d"].dtype == dt]
                util, best = [], -1
                for r in sorted(mine, key=lambda r: (r["area"], -r["min"])):
                    if r["min"] > best + 0.002:
                        util.append((round(r["area"] / 1e3, 1), round(r["min"] * 100, 1)))
                        best = r["min"]
                pts = sorted((r["area"] / 1e3, sum(energy.energy(r["d"], w, u)["total"] for w, u in r["u"].items())
                              / len(r["u"]), r["label"]) for r in mine if r["min"] >= TARGET)
                e = None
                if pts:
                    cheap, low = pts[0], min(pts, key=lambda p: (p[1], p[0]))
                    front, be = [], 1e9
                    for a, x, _ in pts:
                        if x < be - 1e-4:
                            front.append((round(a, 1), round(x, 4)))
                            be = x
                    e = dict(cheapest=dict(area=round(cheap[0], 1), pj_mac=round(cheap[1], 4), label=cheap[2]),
                             lowest=dict(area=round(low[0], 1), pj_mac=round(low[1], 4), label=low[2]),
                             cheapest_over_lowest=round((cheap[1] / low[1] - 1) * 100, 1), front=front)
                res.setdefault(kern, {}).setdefault(opt, {})[dt] = dict(util=util, energy=e)
            print(kern, opt, {dt: len(v["util"]) for dt, v in res[kern][opt].items()}, file=sys.stderr)
    return res


def final_design(opt: str, dt: str) -> archs.Design:
    return archs.Design(opt, archs.MACS[dt], dt, kc=archs.KS[dt], **FINAL[opt])


def _final_run(job):
    opt, dt, kern, wl = job
    sweep.set_knobs(**{**KERNELS[kern][2], "cluster_bus": FINAL_BUS})
    d = final_design(opt, dt)
    kp, sp = archs.kernel_point(d, wl), archs.sim_point(d)
    return job, sweep.run_one((None, sp, kp))[1]


def final() -> dict:
    """The final chips on every kernel and format: utilization per workload,
    energy (pJ/MAC on the chip's own macros) and area. The chip holds the
    largest working set of any kernel and format."""
    caps = {}
    for opt in "CB":
        for kern, (*_, knobs) in KERNELS.items():
            sweep.set_knobs(**knobs)
            for dt in DTYPES:
                c = archs.capacities(final_design(opt, dt))
                caps[opt] = {k: max(v, caps.get(opt, {}).get(k, 0)) for k, v in c.items()}
    jobs = [(opt, dt, kern, wl) for opt in "CB" for dt in DTYPES for kern, (*_, kn) in KERNELS.items()
            for wl in (["projqk"] if kn.get("projqk") else sweep.GEMMS)]
    with ProcessPoolExecutor(64) as ex:
        runs = dict(ex.map(_final_run, jobs))
    res = {}
    for opt in "CB":
        d0 = final_design(opt, "bf16")
        a = archs.area(d0, caps[opt])
        out = res[opt] = dict(design={k: v for k, v in asdict(d0).items() if k in FINAL[opt]},
                              smem_kib=caps[opt]["smem"] / 1024, acc_kib=caps[opt]["tmem"] / 1024,
                              area=round(a["total"] / 1e3, 1), macros=a["macro_count"],
                              inventory={k: v[3] for k, v in a["inventory"].items()}, kernels={})
        inv = archs.macros(d0, caps[opt])
        for kern, (*_, knobs) in KERNELS.items():
            sweep.set_knobs(**knobs)
            for dt in DTYPES:
                d = final_design(opt, dt)
                u = {wl: runs[(o, t, k, wl)]["util"] for (o, t, k, wl) in runs if (o, t, k) == (opt, dt, kern)}
                ok = None not in u.values()
                e = sum(energy.energy(d, w, x, inv)["total"] for w, x in u.items()) / len(u) if ok else None
                out["kernels"].setdefault(kern, {})[dt] = dict(
                    util={w: round(x * 100, 1) if x else None for w, x in u.items()},
                    min=round(min(u.values()) * 100, 1) if ok else None, pj_mac=round(e, 4) if e else None)
        print(opt, out["area"], {k: {dt: v["min"] for dt, v in m.items()} for k, m in out["kernels"].items()},
              file=sys.stderr)
    return res


# Muon alone (no Atlas, no DMA): 16 tasks per core of 16 KiB in and out,
# reads gathering rows of `row` bytes from a 64 KiB table (or contiguous),
# writes contiguous; or the reverse (scatter).
TASK, TASKS, SPAN = 16384, 16, 64 << 10
GATHER_SMEM = [(8, 256), (16, 128), (32, 64), (64, 32)]   # subbanks x width (bits): 256 B/cycle each
GATHER_ROWS = [0, 64, 256, 1024, 4096]                     # 0: random 4 B words


def _gather_run(job):
    sub, w, word, kind, row = job
    d = replace(final_design("C", "fp4"), subbanks=sub, width=w)
    kp = dict(mode="muon", m=TASKS, tm=16, epi_ops=TASK // 4, epi_out=TASK, wr_word=word,
              rd_span=SPAN if kind == "gather" else 0, wr_span=SPAN if kind == "scatter" else 0,
              rd_pitch=row if kind == "gather" else 0, wr_pitch=row if kind == "scatter" else 0)
    r = runner.run(archs.sim_point(d), None, **kp)
    return job, round(2 * TASKS * TASK / r["cycles"], 1) if r.get("cycles") else r.get("error")


def gather() -> dict:
    """B/cycle Muon moves (in + out) per smem banking, lane word (4 or 16 B)
    and access: contiguous, or gathers / scatters of rows (0: 4 B words)."""
    jobs = [(s, w, word, "contig", 0) for s, w in GATHER_SMEM for word in (4, 16)]
    jobs += [(s, w, word, k, row) for s, w in GATHER_SMEM for word in (4, 16) for k in ("gather", "scatter")
             for row in GATHER_ROWS]
    with ProcessPoolExecutor(64) as ex:
        runs = dict(ex.map(_gather_run, jobs))
    res = {}
    for (s, w, word, k, row), bpc in runs.items():
        res.setdefault(f"{s}x{w // 8}B", {}).setdefault(f"word {word} B", {})[k if k == "contig" else f"{k} {row}"] = bpc
    return res


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    if argv[:1] == ["table"]:
        table(argv[1])
        return 0
    fn = {"frontier": frontier, "final": final, "gather": gather}[argv[0]]
    RES.mkdir(exist_ok=True)
    (RES / f"{argv[0]}.json").write_text(json.dumps(fn(), indent=1) + "\n")
    print(f"wrote {RES / argv[0]}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
