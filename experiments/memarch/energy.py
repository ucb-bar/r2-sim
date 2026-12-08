"""SRAM energy per MAC of every simulated design (areas from the current
catalogue, `area.Catalogue`, as in analyze.py).

    python3 energy.py out/sweep2.jsonl      # tables on stdout, figs/energy_*.svg

Energy (pJ per useful MAC, SRAM and port crossbar wires: no Atlas datapath)
  = dynamic: sum over memories of accesses x energy per access, from the
    analytic traffic of each workload at full rate (archs.demands_*),
  + leakage: every macro's leakage over the simulated cycles (1 GHz).
Access counting (assumptions, see ACCESS):
  - Atlas operands, partials, DMA and Muon row streams: full-width accesses
    (bytes / column width).
  - Muon column, gather and scatter words: one full-width access per 4 B
    word; 32 B segments: one per segment (or per column width if narrower).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze  # noqa: E402
import archs  # noqa: E402

HERE = Path(__file__).resolve().parent
WL = analyze.WORKLOADS
MUON_BG = archs.MUON_LOAD * archs.LANES * archs.WORD * archs.MUON_CORES   # B/cycle in and out
ACCESS = {"row": None, "col": 4, "gather": 4, "gather32": 32}             # useful bytes per access (None: full width)


def inventory(d: archs.Design) -> dict:
    """memory -> (columns, array of one column, column width in bytes)."""
    inv = archs.macros(d)
    return {k: (c, arr, arr.slices * arr.macro.io // 8) for k, (c, arr) in inv.items()}


def traffic(d: archs.Design, wl: str) -> list[tuple[str, str, float, str, str]]:
    """(memory, 'rd'|'wr', bytes per MAC, pattern, port crossbar) of a workload."""
    if wl == "attn":
        dem, _, _ = archs.demands_attn(d)
    else:
        dem = archs.demands_gemm(d, "mid" if wl in archs.BG_WORKLOADS else wl)
    out = []
    for k, v in dem.items():
        mem, rw = k.split("_")
        if mem not in ("smem", "tmem"):
            continue
        if mem == "smem":
            port = "muon_smem" if d.option == "A" else ("atlas_smem" if rw == "rd" else "dma_smem")
        else:
            port = "atlas_tmem" if rw == "rd" or d.option in "BC" else "dma_tmem"
        out.append((mem, rw, v / d.macs, "row", port))
    if wl in archs.BG_WORKLOADS:
        r, w = archs.PATTERN_OF[wl]
        out += [("smem", "rd", MUON_BG / d.macs, r, "muon_smem"), ("smem", "wr", MUON_BG / d.macs, w, "muon_smem")]
    return out


def energy(d: archs.Design, wl: str, util: float) -> dict:
    """pJ per MAC: SRAM dynamic per memory, crossbar wires, and leakage."""
    inv = inventory(d)
    xb = archs.ports(d)
    lg = archs.logic()
    dyn = defaultdict(float)
    for mem, rw, bpm, pat, port in traffic(d, wl):
        cols, arr, wbytes = inv[mem]
        per = ACCESS[pat]
        accesses = bpm / (wbytes if per is None else min(per, wbytes))
        dyn[mem] += accesses * (arr.e_read if rw == "rd" else arr.e_write)
        dyn["xbar"] += bpm * 8 * xb[port].pj_per_bit(lg)
    leak_uw = sum(c * arr.leak for c, arr, _ in inv.values())
    leak = leak_uw * 1e-3 / (d.macs * util)          # uW x 1 ns = 1e-3 pJ per cycle
    return {"dyn": dict(dyn), "leak": leak, "total": sum(dyn.values()) + leak}


def main(argv=None) -> int:
    path = Path((argv or sys.argv[1:] or ["out/sweep2.jsonl"])[0])
    rows = []
    for r in analyze.load(path):
        d = archs.Design(**r["d"])
        a = archs.area(d)
        if a is None:
            continue
        e = {w: energy(d, w, r["u"][w]) for w in WL}
        rows.append({**r, "dd": d, "area": a["total"], "macros": a["macro_count"],
                     "e": e, "emean": sum(x["total"] for x in e.values()) / len(WL),
                     "ok": r["min"] >= analyze.TARGET and a["macro_count"] < archs.MAX_MACROS})
    print(f"{len(rows)} designs; areas recomputed with the compiler catalogue")

    with open(path.with_name(path.stem + "_energy.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["option", "dtype", "label", "area_um2", "macros", "min_util",
                    *[f"pJ_per_mac_{x}" for x in WL], "pJ_per_mac_mean"])
        for r in rows:
            w.writerow([r["d"]["option"], r["d"]["dtype"], r["label"], round(r["area"]),
                        r["macros"], round(r["min"], 4), *[round(r["e"][x]["total"], 4) for x in WL],
                        round(r["emean"], 4)])

    groups = defaultdict(list)
    for r in rows:
        groups[(r["d"]["dtype"], r["d"]["option"])].append(r)

    def show(r):
        dyn = defaultdict(float)
        for x in WL:
            for k, v in r["e"][x]["dyn"].items():
                dyn[k] += v / len(WL)
        leak = sum(r["e"][x]["leak"] for x in WL) / len(WL)
        parts = " ".join(f"{k} {v:.3f}" for k, v in sorted(dyn.items())) + f" leak {leak:.3f}"
        per = " ".join(f"{r['e'][x]['total']:.3f}" for x in WL)
        return f"{r['area'] / 1e3:6.0f}k {r['macros']:4} {r['emean']:.3f} [{parts}] per wl {per}"

    print(f"\n== Passing all 7 (>= 95%): cheapest area, and lowest energy (pJ/MAC, mean of 7 workloads)")
    print(f"   per wl order: {' '.join(WL)}")
    for key in sorted(groups):
        ok = [r for r in groups[key] if r["ok"]]
        if not ok:
            print(f"{key[0]} {key[1]}: none")
            continue
        ca = min(ok, key=lambda r: r["area"])
        ce = min(ok, key=lambda r: r["emean"])
        print(f"{key[0]} {key[1]} cheapest area : {show(ca)}\n          {ca['label']}")
        print(f"{key[0]} {key[1]} lowest energy: {show(ce)}\n          {ce['label']}")

    # Like pareto_min, with energy on the x axis: worst-of-7 utilization vs mean pJ/MAC.
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["d"]["dtype"]][r["d"]["option"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, dt in zip(axes, ["bf16", "fp8"]):
        p = archs.MACS[dt]
        analyze.panel(ax, by[dt], lambda r: r["min"], f"{dt}, {p} MAC/cycle: worst of 7 workloads", True,
                      x_of=lambda r: r["emean"], tag_fmt="{:.3f} pJ/MAC", best="lowest")
        # Zoom on designs >= 50% (leakage per MAC explodes near zero utilization).
        xs = [r["emean"] for r in rows if r["d"]["dtype"] == dt and r["min"] >= 0.5]
        ax.set_xlim(min(xs) * 0.95, max(xs) * 1.02)
        ax.set_xlabel("SRAM + wire energy (pJ/MAC, mean of 7 workloads)", color=analyze.INK2, fontsize=10)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].set_ylabel("Atlas utilization (%)", color=analyze.INK2, fontsize=10)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(HERE / "figs" / f"pareto_energy.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"plot: {HERE}/figs/pareto_energy.svg")

    # Small multiples: every workload, its utilization vs its energy, bf16 and fp8.
    fig, axes = plt.subplots(2, len(WL), figsize=(3.0 * len(WL), 6.4), sharey=True)
    for i, dt in enumerate(["bf16", "fp8"]):
        for j, wl in enumerate(WL):
            ax = axes[i][j]
            analyze.panel(ax, by[dt], lambda r, wl=wl: r["u"][wl], f"{analyze.NAMES[wl]}\n{dt}", False,
                          x_of=lambda r, wl=wl: r["e"][wl]["total"], tag_fmt="{:.3f} pJ/MAC", best="lowest")
            ax.title.set_fontsize(9)
            xs = [r["e"][wl]["total"] for r in rows if r["d"]["dtype"] == dt and r["u"][wl] >= 0.5]
            ax.set_xlim(min(xs) * 0.95, max(xs) * 1.02)
            if i == 1:
                ax.set_xlabel("Energy (pJ/MAC)", color=analyze.INK2, fontsize=9)
        axes[i][0].set_ylabel("Atlas util (%)", color=analyze.INK2, fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(HERE / "figs" / f"pareto_energy_workloads.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"plot: {HERE}/figs/pareto_energy_workloads.svg")

    # Area vs energy among passing designs.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, dt in zip(axes, ["bf16", "fp8"]):
        analyze.style(ax)
        for opt in "ABC":
            ok = [r for r in groups.get((dt, opt), []) if r["ok"]]
            if not ok:
                continue
            xs = [r["area"] / 1e3 for r in ok]
            ys = [r["emean"] for r in ok]
            ax.scatter(xs, ys, s=10, color=analyze.COLOR[opt], alpha=0.35, linewidths=0)
            f, best = [], 1e9
            for x, y in sorted(zip(xs, ys)):
                if y < best:
                    f.append((x, y))
                    best = y
            ax.step([p[0] for p in f], [p[1] for p in f], where="post", color=analyze.COLOR[opt], linewidth=2,
                    label=f"{analyze.OPTION[opt]} ({len(ok)} pass)")
        ax.set_title(f"{dt}: designs >= 95% on all 7 workloads", fontsize=11, color=analyze.INK, loc="left")
        ax.set_xlabel("Area (k µm²)", color=analyze.INK2, fontsize=10)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("SRAM energy (pJ/MAC, mean of 7)", color=analyze.INK2, fontsize=10)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(HERE / "figs" / f"energy_area.{ext}", dpi=200, facecolor="white")
    print(f"\nplot: {HERE}/figs/energy_area.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
