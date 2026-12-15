"""Run one point of the gemm kernel on r2sim.

Writes the parameter block and the image file into a run directory, runs
r2sim with the Neutrino and instruction costs at 0, and returns the cycles
between the SM program's marks 0 and 1 and the phase stats.
"""

from __future__ import annotations

import json
import struct
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = HERE.parent / "out" / "images" / "gemm.bin"
DTYPES = {"bf16": 0, "fp8": 2, "fp4": 3}
MODES = {"gemm": 0, "projqk": 1, "muon": 2}
PARAMS_AT = "root.scratch+0x100"
COST_NODES = ["root", "root.sm0"]
COST_KEYS = ["c_invoke", "c_base", "c_dep", "c_word", "c_complete", "c_wait"]


@dataclass
class Point:
    dtype: str = "bf16"
    bdtype: str = ""          # element type of B ("" = dtype)
    m: int = 1024
    n: int = 1024
    k: int = 1024
    tm: int = 32
    tn: int = 64
    kc: int = 64
    ks: int = 64
    epi_ops: int = 0          # Muon lane-ops per core per tile (0: no epilogue)
    epi_out: int = 0          # epilogue output bytes per tile
    epi_stage: int = 0        # 1: DMA the fp32 tile into smem before Muon (design B)
    epi_at: int = 0           # smem offset of the epilogue buffers (0: above the stages)
    rd_pitch: int = 0         # bytes between a Muon access's lanes, read / write (0: contiguous)
    wr_pitch: int = 0
    epi_dst: int = 0          # epilogue output: 0 straight to HBM, 1 an smem buffer that stays
    wr_word: int = 0          # bytes one Muon lane writes per access (0: its 4 B beat)
    mode: str = "gemm"        # "gemm"; "projqk": proj (m x n, k) then S = Q K^T per query tile (m2 rows); "muon"
    m2: int = 0               # projqk: query rows
    nslots: int = 2           # projqk: accumulator tile slots
    rd_span: int = 0          # muon: bytes its lanes gather from at random words (0: contiguous)
    wr_span: int = 0          # muon: bytes its lanes scatter to at random words (0: contiguous)

    @classmethod
    def of(cls, **kw) -> "Point":
        """A point from a dict that may carry other kernels' fields too."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in kw.items() if k in names})


def params_block(p: Point) -> bytes:
    return struct.pack("<24I", DTYPES[p.dtype], DTYPES[p.bdtype or p.dtype], p.m, p.n, p.k, p.tm, p.tn,
                       p.kc, p.ks, p.epi_ops, p.epi_out, p.epi_stage, p.epi_at, p.rd_pitch, p.wr_pitch,
                       p.epi_dst, p.wr_word, MODES[p.mode], p.m2, p.nslots, p.rd_span, p.wr_span, 0, 0)


def check(p: Point) -> None:
    for a, b, what in [(p.m, p.tm, "m/tm"), (p.n, p.tn, "n/tn"), (p.tn, 32, "tn/32"), (p.k, p.kc, "k/kc"),
                       (p.kc, p.ks, "kc/ks")]:
        if a % b:
            raise ValueError(f"{what}: {a} not a multiple of {b}")
    if p.tn // 32 > 16:
        raise ValueError("more than 16 column blocks per tile")
    if p.mode == "projqk" and (p.tm != p.tn or p.m2 % p.tm or not 2 <= p.nslots <= 4):
        raise ValueError("projqk: square tiles (tm = tn = d), m2 a multiple of tm, 2 to 4 slots")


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
