"""Fit `area.Catalogue` to the memory compiler's quick-reference table (PDF).

    python3 fit_catalogue.py TABLE.pdf [--corner tt0p8v85c] [--vt ulvt] [--volts 0.8]

The table lists, per corner and periphery Vt, every macro shape (words x io,
column mux) with its area, timing, read and write charge per access
(uA/MHz, i.e. pC per access), and leakage (uA). Each column is linear in
the macro's geometry per mux and Vt:

    y = cell * words * io + col * io * mux + row * words / mux + fixed

This script fits that for the area, the read, write and leakage columns at
the chosen corner and Vt, converts charge to energy per access (pJ) and
leakage to power (uW) at `--volts`, and prints the coefficients to paste
into `area.Catalogue` with the fit error. Nothing of the table is written
anywhere; the table is under NDA and only the coefficients leave it.
"""

from __future__ import annotations

import argparse
import collections
import re


COLUMNS = {"area": 5, "access": 6, "cycle": 7, "readc": 14, "writec": 15, "rwc": 16, "leak": 17, "leak_slp": 18}


def read(path: str) -> dict:
    """{(corner, vt): [(words, io, mux, {column: value})]}."""
    from pypdf import PdfReader

    out = collections.defaultdict(list)
    corner = None
    for page in PdfReader(path).pages:
        for line in page.extract_text().splitlines():
            f = line.split()
            if len(f) == 1 and re.fullmatch(r"[a-z]+[0-9p]+v[m0-9]*c", f[0]):
                corner = f[0]
            elif corner and len(f) >= 22 and f[1].isdigit() and f[2].isdigit() and f[3].isdigit():
                try:
                    vals = {k: float(f[i]) for k, i in COLUMNS.items()}
                except ValueError:
                    continue
                out[(corner, f[21])].append((int(f[1]), int(f[2]), int(f[3]), vals))
    return out


def fit(rows: list, key: str, scale: float = 1.0):
    """Per mux: (cell, col, row, fixed), max and rms relative error, shapes."""
    import numpy as np

    out = {}
    for mux in sorted({r[2] for r in rows}):
        pts = [r for r in rows if r[2] == mux]
        W = np.array([p[0] for p in pts], float)
        IO = np.array([p[1] for p in pts], float)
        Y = np.array([p[3][key] for p in pts]) * scale
        X = np.c_[W * IO, IO * mux, W / mux, np.ones(len(pts))]
        c, *_ = np.linalg.lstsq(X, Y, rcond=None)
        err = (X @ c - Y) / Y
        out[mux] = (c, 100 * abs(err).max(), 100 * float(np.sqrt((err ** 2).mean())),
                    (int(W.min()) // mux, int(W.max()) // mux, int(IO.min()) * mux, int(IO.max()) * mux))
    return out


def show(name: str, res: dict, unit: str) -> None:
    print(f"  {name} ({unit}):")
    for mux, (c, mx, rms, (r0, r1, c0, c1)) in res.items():
        print(f"    mux {mux}: cell {c[0]:.6g}  col {c[1]:.6g}  row {c[2]:.6g}  fixed {c[3]:.6g}"
              f"   max err {mx:.1f} % rms {rms:.1f} %   rows {r0}..{r1} cols {c0}..{c1}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--corner", default="tt0p8v85c")
    ap.add_argument("--vt", default=None, help="periphery Vt (default: every one in the table)")
    ap.add_argument("--volts", type=float, default=None, help="supply for energy and power (default: from the corner name)")
    a = ap.parse_args()
    table = read(a.table)
    corners = sorted({c for c, _ in table})
    vts = sorted({v for _, v in table})
    print(f"{len(corners)} corners ({', '.join(corners)}); periphery Vt {vts}")
    volts = a.volts or float(re.search(r"(\d+p?\d*)v", a.corner).group(1).replace("p", "."))
    for vt in ([a.vt] if a.vt else vts):
        rows = table.get((a.corner, vt))
        if not rows:
            raise SystemExit(f"no rows for corner {a.corner} Vt {vt}")
        cyc = [r[3]["cycle"] for r in rows]
        print(f"\n== {a.corner}, periphery {vt}: {len(rows)} shapes, {volts} V; cycle time {min(cyc):.3f}..{max(cyc):.3f} ns, "
              f"access {min(r[3]['access'] for r in rows):.3f}..{max(r[3]['access'] for r in rows):.3f} ns")
        show("area", fit(rows, "area"), "um^2")
        show("e_read", fit(rows, "readc", volts), "pJ per access")
        show("e_write", fit(rows, "writec", volts), "pJ per access")
        show("leak", fit(rows, "leak", volts), "uW")
        show("cycle", fit(rows, "cycle"), "ns")


if __name__ == "__main__":
    main()
