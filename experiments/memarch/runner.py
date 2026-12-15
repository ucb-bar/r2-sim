"""Run a kernel point (kernels/gemm/host/run.py Point fields) on a design
point (simconfig.SimPoint) with r2sim.

  MEMARCH_R2SIM   r2sim binary (default: ../../target/release/r2sim)
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import simconfig

HERE = Path(__file__).resolve().parent
R2SIM = Path(os.environ.get("MEMARCH_R2SIM", HERE.parents[1] / "target" / "release" / "r2sim"))

_spec = importlib.util.spec_from_file_location("gemm_run", HERE / "kernels" / "gemm" / "host" / "run.py")
grun = importlib.util.module_from_spec(_spec)
sys.modules["gemm_run"] = grun
_spec.loader.exec_module(grun)


def run(sim: simconfig.SimPoint, run_dir: Path | None = None, **kernel) -> dict:
    """The result line of `kernel` on `sim` (cycles, phase stats) or an error."""
    run_dir = Path(run_dir or tempfile.mkdtemp(prefix="memarch-"))
    cfg = simconfig.write(sim, run_dir / "cfg")
    try:
        return grun.run_point(str(R2SIM), cfg.resolve(), grun.Point.of(**kernel), run_dir.resolve())
    except ValueError as e:
        return {"point": kernel, "error": str(e)}


def util(res: dict, kp: dict, macs: int) -> float | None:
    """Atlas utilization of a run: useful MACs / (cycles x MAC rate)."""
    import archs
    if not res or not res.get("cycles"):
        return None
    return archs.macs_of(kp) / (res["cycles"] * macs)
