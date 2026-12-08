"""Run one point of the memarch kernel on r2sim.

Writes the parameter block and the image file into a run directory, runs
r2sim (`--param args=params`, `--phase-stats`, `--stats`) with the Neutrino and
instruction costs at 0, and returns the cycles between the SM program's marks
0 and 1 and the busy cycles of every resource.

    python3 run.py --r2sim R2SIM --config DEVICE.yaml --run DIR key=value ...
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = HERE.parent / "out" / "images" / "memarch.bin"
MODES = ["gemm", "muon", "attn"]
DTYPES = {"bf16": 0, "fp8": 2, "fp4": 3}
MEMS = {"smem": 0, "tmem": 1}
PARAMS_AT = "root.scratch+0x100"
COST_NODES = ["root", "root.sm0"]
COST_KEYS = ["c_invoke", "c_base", "c_dep", "c_word", "c_complete", "c_wait"]


@dataclass
class Point:
    mode: str = "gemm"
    dtype: str = "bf16"
    m: int = 1024
    n: int = 1024
    k: int = 1024
    tm: int = 128
    tn: int = 128
    bm: int = 32
    bn: int = 32
    kc: int = 64
    opmem: str = "smem"
    accmem: str = "smem"
    epi_ops: int = 0
    tasks: int = 16
    ops: int = 16384
    bytes_in: int = 65536
    bytes_out: int = 32768
    mmem: str = "smem"
    cores: int = 2
    qblocks: int = 1
    kvblocks: int = 8
    d: int = 128
    sm_ops: int = 8
    bg: int = 0
    ks: int = 0
    bdtype: str = ""          # element type of B ("" = dtype)


def params_block(p: Point) -> bytes:
    vals = [MODES.index(p.mode), DTYPES[p.dtype], p.m, p.n, p.k, p.tm, p.tn, p.bm, p.bn, p.kc,
            MEMS[p.opmem], MEMS[p.accmem], p.epi_ops, p.tasks, p.ops, p.bytes_in, p.bytes_out,
            MEMS[p.mmem], p.cores, p.qblocks, p.kvblocks, p.d, p.sm_ops, p.bg, p.ks,
            DTYPES[p.bdtype or p.dtype]]
    return struct.pack("<26I", *vals)


def check(p: Point) -> None:
    for a, b, what in [(p.m, p.tm, "m/tm"), (p.n, p.tn, "n/tn"), (p.tm, p.bm, "tm/bm"),
                       (p.tn, p.bn, "tn/bn"), (p.k if p.mode == "gemm" else p.d, p.kc, "k/kc")]:
        if p.mode != "gemm" and what in ("m/tm", "n/tn", "tn/bn"):
            continue
        if a % b:
            raise ValueError(f"{what}: {a} not a multiple of {b}")
    if p.mode == "attn":
        if (p.tm // p.bm) * (128 // p.bn) > 16 or (p.tm // p.bm) * (p.d // p.bn) > 16 or 128 % p.kc:
            raise ValueError("attn: more than 16 blocks per tile, or kc does not divide 128")
    elif (p.tm // p.bm) * (p.tn // p.bn) > 16:
        raise ValueError("more than 16 blocks per tile")


def run_point(r2sim: str, config: Path, p: Point, run: Path, sets: list[str] = ()) -> dict:
    check(p)
    run.mkdir(parents=True, exist_ok=True)
    (run / "params.bin").write_bytes(params_block(p))
    image = run / "image.toml"
    image.write_text(f'[[entry]]\nimem = "root"\nbin = "{IMAGE}"\n\n'
                     f'[[entry]]\nname = "params"\nat = "{PARAMS_AT}"\nbin = "params.bin"\n')
    stats = run / "stats.json"
    cmd = [r2sim, "run", "--config", str(config), "--program", "rv", "--image", str(image),
           "--param", "args=params", "--phase-stats", "--stats", str(stats),
           "--set", "global.rv_instruction_costs=zero"]
    for node in COST_NODES:
        cmd += [x for kk in COST_KEYS for x in ("--set", f"{node}.neutrino.{kk}=0")]
    for s in sets:
        cmd += ["--set", s]
    done = subprocess.run(cmd, cwd=run, capture_output=True, text=True)
    (run / "run.log").write_text(done.stdout + done.stderr)
    line = {"point": asdict(p)}
    if done.returncode != 0:
        line["error"] = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        return line
    s = json.loads(stats.read_text())
    phase = next((x for x in s.get("phase_stats", []) if x["name"] == "1"), None)
    if phase is None:
        line["error"] = "no phase between marks 0 and 1"
        return line
    line["cycles"] = phase["end"] - phase["start"]
    line["phase"] = phase
    line["end_time"] = s["end_time"]
    return line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2sim", required=True)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("fields", nargs="*")
    a = ap.parse_args(argv)
    kv = {}
    names = {f.name: f.type for f in fields(Point)}
    for f in a.fields:
        key, _, v = f.partition("=")
        kv[key] = int(v, 0) if v.lstrip("-").isdigit() or v.startswith("0x") else v
    line = run_point(a.r2sim, a.config.resolve(), Point(**kv), a.run.resolve(), a.sets)
    print(json.dumps({k: v for k, v in line.items() if k != "phase"}))
    return 1 if "error" in line else 0


if __name__ == "__main__":
    sys.exit(main())
