"""SRAM energy per useful MAC (pJ) of a design running a kernel: the SRAM
macros and their port wires; no Atlas datapath, no HBM.

  dynamic: bytes per MAC on each memory at full rate (archs.demands_gemm),
           in accesses of the macro column's width, x the catalogue's energy
           per read or write access; plus the port wires' energy per bit.
  leakage: every macro's leakage over the run (1 GHz) at the simulated
           utilization.
"""

from __future__ import annotations

from collections import defaultdict

import archs


def inventory(d: archs.Design, inv: dict | None = None) -> dict:
    """memory -> (columns, array of one column, column width in bytes)."""
    inv = inv or archs.macros(d)
    return {k: (c, arr, arr.slices * arr.macro.io // 8) for k, (c, arr) in inv.items()}


def traffic(d: archs.Design, dem: dict, share: float = 1.0) -> list[tuple[str, str, float, str]]:
    """(memory, "rd" | "wr", bytes per MAC, port) of a demand: smem reads are
    Atlas's, smem writes the DMA's; the accumulator's ports are Atlas's."""
    out = []
    for k, v in dem.items():
        mem, rw = k.split("_")
        if mem == "smem":
            out.append((mem, rw, v / d.macs * share, "atlas_smem" if rw == "rd" else "dma_smem"))
        elif mem == "tmem":
            out.append((mem, rw, v / d.macs * share, "atlas_tmem"))
    return out


def traffic_projqk(d: archs.Design) -> list:
    """proj + QK^T, half the MACs each. proj: a GEMM whose Muon epilogue
    writes K^T (B's type) into smem. QK^T: Q streams from HBM, K^T is read in
    place (no DMA of it), S drains in bf16."""
    p = archs.demands_gemm(d, "projqk", epi="requant", dst="smem", out_bytes=d.bb)
    q = archs.demands_gemm(d, "qkt", epi="")
    q["smem_wr"] -= d.bb / d.tm * d.macs
    return traffic(d, p, 0.5) + traffic(d, q, 0.5)


def energy(d: archs.Design, workload: str, util: float, inv: dict | None = None) -> dict:
    """pJ per MAC: SRAM dynamic per memory, port wires, and leakage. `inv`:
    the chip's macros (archs.macros) when they are sized for more than this
    kernel."""
    inv = inventory(d, inv)
    xb, lg = archs.ports(d), archs.logic()
    tr = traffic_projqk(d) if workload == "projqk" else traffic(d, archs.demands_gemm(d, workload))
    dyn = defaultdict(float)
    for mem, rw, bpm, port in tr:
        _, arr, wbytes = inv[mem]
        dyn[mem] += bpm / wbytes * (arr.e_read if rw == "rd" else arr.e_write)
        dyn["wires"] += bpm * 8 * xb[port].pj_per_bit(lg)
    leak = sum(c * arr.leak for c, arr, _ in inv.values()) * 1e-3 / (d.macs * util)   # uW x 1 ns = 1e-3 pJ
    return {"dyn": dict(dyn), "leak": leak, "total": sum(dyn.values()) + leak}
