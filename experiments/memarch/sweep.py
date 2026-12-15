"""The memarch sweep: enumerate the designs of B and C, prune those that
cannot be built or whose analytic bound is low, simulate the rest on every
workload, and write JSON lines (and <out>.meta.json with the arguments).
Identical simulator inputs run once.

    python3 sweep.py --options C --out out/gemm_C.jsonl
    python3 sweep.py --options B --epi gelu --out out/gelu_B.jsonl
    python3 sweep.py --options C --workloads projqk --tblk 8 --cluster-bus 128 --out out/projqk_C.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import archs
import runner
import simconfig

SCRATCH = Path(os.environ.get("MEMARCH_SCRATCH", tempfile.gettempdir()))
GEMMS = ["square", "skinny", "kheavy"]
DTYPES = ["bf16", "fp8", "fp4", "fp8xfp4", "bf16xfp4"]


def sim_key(sp: simconfig.SimPoint, kp: dict) -> str:
    return hashlib.sha1((simconfig.sm_yaml(sp) + json.dumps(kp, sort_keys=True)).encode()).hexdigest()


def run_one(job: tuple[str, simconfig.SimPoint, dict]) -> tuple[str, dict]:
    key, sp, kp = job
    d = Path(tempfile.mkdtemp(prefix="ma-", dir=SCRATCH))
    try:
        r = runner.run(sp, d, **kp)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    out = {"cycles": r.get("cycles"), "error": r.get("error"), "util": runner.util(r, kp, sp.macs)}
    if r.get("phase"):
        out["culprits"] = r["phase"]["culprits"]
        out["busiest"] = r["phase"]["busiest"]
    return key, out


def set_knobs(epi=None, epi_dst="hbm", tblk=0, projqk=False, cluster_bus=64) -> None:
    archs.EPI, archs.EPI_DST, archs.TBLK, archs.PROJQK, archs.CLUSTER_BUS = epi, epi_dst, tblk, projqk, cluster_bus


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--options", default="BC")
    ap.add_argument("--dtypes", nargs="+", default=DTYPES)
    ap.add_argument("--workloads", nargs="+", default=GEMMS, help="GEMMs (square skinny kheavy) or projqk")
    ap.add_argument("--epi", choices=sorted(archs.EPI_OPS), default=None, help="a Muon epilogue on every GEMM tile")
    ap.add_argument("--epi-dst", choices=sorted(archs.EPI_DSTS), default="hbm",
                    help="epilogue output: Muon writes HBM, or an smem buffer that stays")
    ap.add_argument("--tblk", type=int, choices=[0, 8, 16], default=0,
                    help="transpose: Muon transposes TBLK x TBLK blocks in its lanes (0: 4 B strided writes)")
    ap.add_argument("--cluster-bus", type=int, default=64, help="B/cycle between the accumulator and the DMA")
    ap.add_argument("--bound-min", type=float, default=0.6, help="simulate designs whose analytic bound reaches this")
    ap.add_argument("--jobs", type=int, default=64)
    a = ap.parse_args(argv)
    set_knobs(a.epi, a.epi_dst, a.tblk, "projqk" in a.workloads, a.cluster_bus)

    t0 = time.time()
    designs, pruned = [], {}
    for opt in a.options:
        for dt in a.dtypes:
            for d in archs.enumerate_designs(opt, dt):
                ev = archs.evaluate(d)
                why = ev.get("pruned") or ("bound" if ev["bound"] < a.bound_min else None)
                if why:
                    pruned[why.split(" ")[-1]] = pruned.get(why.split(" ")[-1], 0) + 1
                    continue
                designs.append(ev)
    print(f"{len(designs)} designs to simulate; pruned {pruned}; {time.time() - t0:.0f}s", file=sys.stderr)

    jobs, refs = {}, []
    for ev in designs:
        sp = archs.sim_point(ev["design"])
        for wl in a.workloads:
            kp = archs.kernel_point(ev["design"], wl)
            k = sim_key(sp, kp)
            jobs[k] = (sp, kp)
            refs.append((ev, wl, k, kp))
    print(f"{len(jobs)} unique runs", file=sys.stderr)
    results = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (k, r) in enumerate(ex.map(run_one, [(k, *v) for k, v in jobs.items()], chunksize=4)):
            results[k] = r
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(jobs)} runs, {time.time() - t0:.0f}s", file=sys.stderr)
    for ev, wl, k, kp in refs:
        ev.setdefault("runs", {})[wl] = {**results[k], "kernel": kp}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for ev in designs:
            f.write(json.dumps({"design": asdict(ev["design"]), "label": ev["design"].label(), "area": ev["area"],
                                "bound": ev["bound"], "runs": ev["runs"]}) + "\n")
    meta = {"args": vars(a) | {"out": str(a.out)}, "seconds": time.time() - t0}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {a.out}; {time.time() - t0:.0f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
