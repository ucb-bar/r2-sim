"""GEMM-only study (archs.GEMM_ONLY, inner-product Atlas): B and C over the
output tile (tm, tn), bf16 / fp8 / fp4 (mxfp4).

    python3 gemm_study.py out/sweep6_gemm.jsonl    # tables on stdout, figs/gemm_pareto.svg

Prints, per option and dtype, the cheapest design >= 95% on all three GEMMs
and the cheapest per tile, and the utilization of the same memory design
across element widths (kc = 256, valid for all three).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze  # noqa: E402
import archs  # noqa: E402

HERE = Path(__file__).resolve().parent
WL = ["square", "skinny", "kheavy"]
DTYPES = ["bf16", "fp8", "fp4", "fp8xfp4", "bf16xfp4"]


def load(path: Path) -> list[dict]:
    rows = []
    for line in open(path):
        r = json.loads(line)
        d = archs.Design(**r["design"])
        a = archs.area(d)
        if a is None or a["macro_count"] >= archs.MAX_MACROS:
            continue
        u = {w: (r["runs"].get(w) or {}).get("util") for w in WL}
        if any(v is None for v in u.values()):
            continue
        rows.append({"d": asdict(d), "dd": d, "label": d.label(), "area": a["total"], "macros": a["macro_count"],
                     "inv": {k: v[3] for k, v in a["inventory"].items()}, "u": u, "min": min(u.values()),
                     "runs": r["runs"]})
    return rows


def main(argv=None) -> int:
    path = Path((argv or sys.argv[1:] or ["out/sweep6_gemm.jsonl"])[0])
    rows = load(path)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["d"]["dtype"]][r["d"]["option"]].append(r)

    print(f"{len(rows)} designs. Cheapest >= 95% on {', '.join(WL)}:")
    for dt in DTYPES:
        for opt in "BC":
            w = analyze.cheapest(by[dt][opt])
            if not w:
                print(f"  {dt:4} {opt}: none")
                continue
            dem = archs.demands_gemm(w["dd"], "square")
            print(f"  {dt:4} {opt}: {w['area'] / 1e3:4.0f}k {w['macros']:3} macros  {w['label']}")
            print(f"         {w['inv']}  square demand " + ", ".join(f"{k} {v:.0f}" for k, v in dem.items()))

    print("\nCheapest >= 95% per tile (area k um^2), tm x tn:")
    tiles = [(a, b) for a in archs.TILE_SIDES for b in archs.TILE_SIDES]
    print(f"  {'':8}" + "".join(f"{f'{a}x{b}':>9}" for a, b in tiles))
    for dt in DTYPES:
        for opt in "BC":
            cells = []
            for t in tiles:
                ok = [r for r in by[dt][opt] if (r["d"]["tm"], r["d"]["tn"]) == t]
                w = analyze.cheapest(ok)
                cells.append(f"{w['area'] / 1e3:8.0f}k" if w else f"{'-':>9}")
            print(f"  {dt:4} {opt}  " + "".join(cells))

    # Same memory design, three element widths (kc = 256 is valid for all).
    same = defaultdict(dict)
    for r in rows:
        if r["d"]["kc"] == 256 and r["d"]["dtype"] in ("bf16", "fp8", "fp4"):
            key = tuple((k, v) for k, v in r["d"].items() if k not in ("macs", "dtype"))
            same[key][r["d"]["dtype"]] = r
    trip = [m for m in same.values() if len(m) == 3]
    print(f"\nSame memory design across widths ({len(trip)} designs at kc 256), worst of 3 GEMMs:")
    for a, b in [("fp8", "bf16"), ("fp4", "fp8")]:
        dif = sorted(m[a]["min"] - m[b]["min"] for m in trip)
        n = len(dif)
        print(f"  {a} - {b}: median {dif[n // 2]:+.3f}, 5% {dif[n // 20]:+.3f}, 95% {dif[-n // 20]:+.3f}, "
              f"|diff| > 1%: {sum(abs(x) > 0.01 for x in dif)}")

    # Pareto: worst of the three GEMMs vs area, one panel per dtype.
    fig, axes = plt.subplots(1, len(DTYPES), figsize=(5 * len(DTYPES), 4.6), sharey=True)
    for ax, dt in zip(axes, DTYPES):
        analyze.panel(ax, by[dt], lambda r: r["min"], f"{dt}, {archs.MACS[dt]} MAC/cycle: worst of 3 GEMMs", True)
        ax.set_xlabel("Area (k µm²)", color=analyze.INK2, fontsize=10)
        ax.set_xlim(100, 500)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].set_ylabel("Atlas utilization (%)", color=analyze.INK2, fontsize=10)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(HERE / "figs" / f"gemm_pareto.{ext}", dpi=200, facecolor="white")
    print(f"\nplot: {HERE}/figs/gemm_pareto.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
