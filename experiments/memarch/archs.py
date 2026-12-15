"""Design points of the SM memory study: capacities, SRAM macros, area, the
analytic traffic of each kernel, and the simulator configuration.

Atlas is an inner-product 32x32 PE array: a B block is held in the PEs, A rows
stream past, and every pass writes a 32-wide partial C row (fp32) to the
accumulator. Output tiles are 128 x 128.
  B  operands in smem; partial sums in an accumulator beside Atlas that Muon
     cannot reach (an epilogue first has the DMA copy the fp32 tile to smem).
  C  the same, with the accumulator as a TMEM Muon reads directly.
Every memory is simulated macro by macro in r2sim (`sim_point`).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import area as A
import simconfig

# ---------------------------------------------------------------- assumptions
LANES = 16                # lanes per Muon core
MUON_CORES = 2
MUON_OPS = 128            # lane-ops per cycle per core
WORD = 4                  # bytes per lane access
MUON_SCRATCH = 32 << 10   # Muon private data in smem
TMEM_W = 256              # wire slice of the accumulator ports (bits)
MAX_MACROS = 128          # hard limit: total macros < 128
SMEM_BW_MAX = 256         # hard limit: smem B/cycle per direction over all macros (banks x subbanks x width)
TMEM_BW_MAX = 512         # accumulator B/cycle per direction over all banks
TILE = 128                # output tile side (tm = tn)
# dtype "a" (A and B the same) or "axb" (activations A x weights B, e.g. fp8xfp4).
MACS = {"bf16": 2048, "fp8": 4096, "fp4": 8192,   # 32x32 PEs: 2 bf16, 4 fp8 or 8 fp4 MACs per PE per cycle
        "fp8xfp4": 4096, "bf16xfp4": 2048}        # mixed: the slower operand's rate
ELEM = {"bf16": 2, "fp8": 1, "fp4": 17 / 32}      # bytes per element (fp4: mxfp4, 4 bits + 1 scale byte per 32)
KS = {"bf16": 64, "fp8": 128, "fp4": 256, "fp8xfp4": 128, "bf16xfp4": 64}   # k-steps per pass (32 rows x MACs per PE)
ARRAY_N = 32              # array columns: outputs per A row per pass

# ------------------------------------------------------------ kernel knobs
# Set by sweep.py from its arguments (and by results.load from a sweep's meta).
EPI = None                # Muon epilogue per finished tile: None, "gelu", "requant" (row-wise mx) or "transpose"
EPI_OPS = {"gelu": 16, "requant": 10, "transpose": 2}   # Muon lane-ops per output element
EPI_DST = "hbm"           # epilogue output: "hbm" (Muon writes HBM) or "smem" (stays, a next matmul's operand)
EPI_DSTS = {"hbm": 0, "smem": 1}
TBLK = 0                  # transpose: Muon transposes TBLK x TBLK blocks in its lanes (0: 4 B strided writes)
# proj + QK^T (one attention head): K = X W (m x d, k), Muon requantizes K to
# B's type and transposes it into smem, then S = Q K^T for PROJQK_M2 query rows.
PROJQK = False
PROJQK_SHAPE = (1024, 128, 1024)   # m (kv rows), d (head dim = the tile side), k (hidden)
PROJQK_M2 = 1024
PROJQK_OPS = EPI_OPS["requant"] + EPI_OPS["transpose"]
ACC_SLOTS = [2, 3, 4]     # proj + QK^T: accumulator tiles
CLUSTER_BUS = 64          # B/cycle between the accumulator and the DMA
CLUSTER_HOP = 5           # cycles: hop latency of that link
SMEM_RANGE = 1 << 20      # the smem address range of the simulated SM (simconfig)
EPI_AT = 3 << 18          # Muon's epilogue buffers start here in smem (the swizzled range)

GEMMS = {"square": (1024, 1024, 1024), "skinny": (64, 4096, 4096), "kheavy": (256, 256, 8192),
         "projqk": PROJQK_SHAPE,                                        # its proj GEMM
         "qkt": (PROJQK_M2, PROJQK_SHAPE[0], PROJQK_SHAPE[1])}          # its QK^T GEMM (energy)


def operand_types(dtype: str) -> tuple[str, str]:
    """(A type, B type) of a dtype name."""
    a, _, b = dtype.partition("x")
    return a, b or a


@dataclass(frozen=True)
class Design:
    option: str               # "B" or "C"
    macs: int = 2048          # Atlas MACs per cycle
    dtype: str = "bf16"
    banks: int = 1            # smem: banks x subbanks macro columns of `width` bits
    subbanks: int = 8
    width: int = 256
    kc: int = 128             # k-steps per DMA chunk
    atlas_port: int = 256     # B/cycle Atlas reads from smem (one bank row)
    n_acc: int = 32           # accumulator capacity in 4 KiB units
    partitions: int = 2       # Muon lane partitions of the TMEM (C)
    tmem_cols: int = 2        # accumulator banks side by side
    tmem_w: int = 1024        # accumulator bank width (bits); wider than a macro: macros side by side
    swizzle: bool = False     # XOR address swizzle of Muon's smem range
    layout: str = "flat"      # smem address map: "flat" interleaves the banks, "banked" gives each a range
    tm: int = TILE
    tn: int = TILE

    @property
    def ba(self) -> float:
        return ELEM[operand_types(self.dtype)[0]]

    @property
    def bb(self) -> float:
        return ELEM[operand_types(self.dtype)[1]]

    def label(self) -> str:
        return (f"{self.option} {self.dtype} {self.banks}x{self.subbanks}x{self.width}b{' xor' if self.swizzle else ''}"
                f"{' banked' if self.layout != 'flat' else ''} kc{self.kc} Wa{self.atlas_port} "
                f"acc{self.n_acc} {self.tmem_cols}x{self.tmem_w}b t{self.tm}x{self.tn}")


def epi_stage(d: Design) -> bool:
    """B's accumulator has no Muon port: the DMA copies the fp32 tile into smem first."""
    return bool(EPI or PROJQK) and d.option == "B"


def epi_out_bytes(d: Design) -> float:
    """Epilogue output bytes per element: bf16, or requant's mx type (A's type;
    mxfp8 when A is bf16), one 8-bit scale per 32."""
    if EPI != "requant":
        return 2
    a = operand_types(d.dtype)[0]
    t = a if a in ("fp8", "fp4") else "fp8"
    return ELEM[t] + (1 / 32 if t == "fp8" else 0)


def epi_patterns() -> tuple[str, str]:
    """Muon's (read, write) smem patterns of the epilogue. Transpose writes
    C^T in bf16: 16 lanes down a column of rows TILE x 2 B apart."""
    return ("row", f"col{TILE // 2}") if EPI == "transpose" else ("row", "row")


def lane_pitch(pattern: str) -> int:
    """Bytes between a Muon access's lanes: "row" contiguous (0), "col<n>"
    down a column of n-word rows."""
    return int(pattern[3:]) * WORD if pattern.startswith("col") else 0


# ----------------------------------------------------------------- capacities
def capacities(d: Design) -> dict:
    """Bytes each memory must hold."""
    tm, tn, kc = d.tm, d.tn, d.kc
    ops = 2 * (tm * d.ba + tn * d.bb) * kc                      # two stages of A and B chunks
    stage = 2 * tm * tn * 4 if epi_stage(d) else 0              # B: two staged fp32 tiles
    out = 2 * tm * tn * epi_out_bytes(d) if EPI and EPI_DST == "smem" else 0
    if PROJQK:   # + two Q chunk stages and two K^T buffers (B's type)
        ops += 2 * tm * min(kc, tn) * d.ba
        out = 2 * tm * tn * d.bb
    return {"smem": ops + stage + out + MUON_SCRATCH, "tmem": d.n_acc * 4096}


def columns(bytes_: int, cols: int, width: int) -> tuple[int, A.Array] | None:
    """Macros for `bytes_` over `cols` macro columns of `width` bits: (cols,
    the array of one column) or None if the compiler has no shape for it."""
    arr = A.bank(width, max(1, math.ceil(bytes_ * 8 / cols / width)))
    return None if arr is None else (cols, arr)


def macros(d: Design, cap: dict | None = None) -> dict | None:
    """Macro inventory: memory -> (columns, array per column), sized for
    `cap` (default: the design's own capacities)."""
    cap = cap or capacities(d)
    out = {"smem": columns(cap["smem"], d.banks * d.subbanks, d.width),
           "tmem": columns(cap["tmem"], d.tmem_cols, d.tmem_w)}
    return None if any(v is None for v in out.values()) else out


# ------------------------------------------------------------------- area
_LOGIC = None


def logic() -> dict:
    global _LOGIC
    if _LOGIC is None:
        _LOGIC = A.load_logic()
    return _LOGIC


def ports(d: Design) -> dict:
    """Every port's wiring (area.Xbar), by name. Muon reaches every smem
    macro through a full crossbar, sliced per 32-bit lane word; Atlas and the
    DMA reach smem through fixed column wiring: slot j of the port is wired to
    every M-th macro column (M = slots) and selects one of the macros there.
    Accumulator banks are wired to Atlas and the DMA directly; in C each Muon
    core selects among its partition's banks."""
    ncols = d.banks * d.subbanks
    slots = max(1, min(ncols, d.atlas_port * 8 // d.width))
    per = max(1, ncols // slots)
    tc = d.tmem_cols
    out = {"muon_smem": A.Xbar("muon_smem", LANES * MUON_CORES, ncols, 32, 2, None, slice=32),
           "atlas_smem": A.Xbar("atlas_smem", per, 1, d.width, 1, copies=slots, slice=d.width),
           "dma_smem": A.Xbar("dma_smem", 1, per, d.width, 2, copies=slots, slice=d.width),
           "atlas_tmem": A.Xbar("atlas_tmem", 1, 1, d.tmem_w, 2, copies=tc, slice=TMEM_W),
           "dma_tmem": A.Xbar("dma_tmem", 1, 1, d.tmem_w, 1, copies=tc, slice=TMEM_W)}
    if d.option == "C":
        out["muon_tmem"] = A.Xbar("muon_tmem", tc // d.partitions, max(1, LANES * 32 // d.tmem_w), d.tmem_w, 2,
                                  copies=MUON_CORES, slice=32)
    return out


def area(d: Design, cap: dict | None = None) -> dict | None:
    lg = logic()
    inv = macros(d, cap)
    if inv is None:
        return None
    mac = {k: cols * arr.area for k, (cols, arr) in inv.items()}
    count = sum(cols * arr.macros for cols, arr in inv.values())
    ncols = d.banks * d.subbanks
    xb = {k: x.area(lg) for k, x in ports(d).items()}
    other = {"arbiters": A.arbiter_area(3, ncols, lg)}
    if d.swizzle:   # per lane: XOR log2(macros) address bits (a MUX2-sized gate each, read and write)
        other["addr_xor"] = lg["k_xp"] * LANES * MUON_CORES * 2 * max(1, math.ceil(math.log2(ncols)))
    other["tmem_arbiters"] = A.arbiter_area(3, d.tmem_cols, lg)
    xbar = sum(xb.values())
    return {"total": sum(mac.values()) + xbar + sum(other.values()), "macros": mac, "macro_count": count,
            "xbar": xbar, "xbars": xb, "other": other,
            "inventory": {k: [cols * arr.macros, arr.macro.words, arr.macro.io, f"{cols} cols of {arr.describe()}"]
                          for k, (cols, arr) in inv.items()}}


# ------------------------------------------------------------ analytic traffic
def caps(d: Design) -> dict:
    """B/cycle of every port at full rate."""
    smem = d.banks * d.subbanks * d.width / 8
    tmem = d.tmem_cols * d.tmem_w / 8
    return {"smem_rd": smem, "smem_wr": smem, "tmem_rd": tmem, "tmem_wr": tmem, "muon_smem": LANES * WORD,
            "muon_tmem": min(LANES * WORD, tmem / d.partitions) if d.option == "C" else 0,
            "cluster_bus": CLUSTER_BUS, "atlas_port": d.atlas_port}


def partial_bytes(d: Design, k: int, outputs: int) -> float:
    """fp32 partial-C bytes read (= written) over a k-step reduction: one
    read-modify-write per pass after the first."""
    return (max(1, k // KS[d.dtype]) - 1) * outputs * 4


def demands_gemm(d: Design, kind: str, epi: str | None = None, dst: str | None = None,
                 out_bytes: float | None = None) -> dict:
    """B/cycle on each port for a GEMM at full Atlas rate. `epi`, `dst` and
    `out_bytes` default to the module's epilogue ("" for none)."""
    epi = EPI if epi is None else epi or None
    dst = dst or EPI_DST
    m, n, k = GEMMS[kind]
    tm, tn = min(d.tm, m), min(d.tn, n)
    opr = (d.ba / ARRAY_N + d.bb / tm) * d.macs                 # A reused over 32 columns, B over tm rows
    spill = partial_bytes(d, k, m * n) / (m * n * k) * d.macs
    dem = {"smem_rd": opr, "smem_wr": (d.ba / tn + d.bb / tm) * d.macs}   # Atlas reads; DMA writes the chunks
    if epi:
        # The tile stays fp32; Muon (C) or the DMA (B, over the cluster bus)
        # reads it; Muon writes its output to HBM or smem.
        o, st = d.macs / k, epi_stage(d)
        ob = epi_out_bytes(d) if out_bytes is None else out_bytes
        dem["tmem_rd"] = spill + 4 * o
        dem["tmem_wr"] = spill + 4 * o
        dem["smem_wr"] += (0 if dst == "hbm" else ob * o) + (4 * o if st else 0)
        dem["smem_rd"] += 4 * o if st else 0
        dem["muon_smem"] = (ob * o + (4 * o if st else 0)) / MUON_CORES
        if st:
            dem["cluster_bus"] = 4 * o
        else:
            dem["muon_tmem"] = 4 * o / MUON_CORES
    else:
        out = 2 / k * d.macs                                    # the bf16 tile drains over the cluster bus
        dem["tmem_rd"] = spill + out
        dem["tmem_wr"] = spill + out
        dem["cluster_bus"] = out
    dem["atlas_port"] = opr
    return dem


def bound(d: Design) -> float:
    """Analytic utilization bound of the square GEMM: min over ports of cap / demand."""
    c = caps(d)
    return min([1.0] + [c[k] / v for k, v in demands_gemm(d, "square").items() if v > 0])


def valid(d: Design) -> str | None:
    """Why the design cannot be built (None: it can)."""
    if d.atlas_port > d.subbanks * d.width / 8:
        return "atlas port wider than a bank row"
    if d.banks * d.subbanks * d.width / 8 > SMEM_BW_MAX:
        return f"smem over {SMEM_BW_MAX} B/cycle"
    if d.option == "C" and d.tmem_cols % d.partitions:
        return "tmem columns not a multiple of partitions"
    if 2 * d.tm * d.tn * 4 > d.n_acc * 4096:
        return "accumulator smaller than two tiles"
    if d.kc < KS[d.dtype]:
        return "a DMA chunk must hold the array's k depth"
    return None


# ------------------------------------------------------------- enumeration
BANKS = [1, 2, 4, 8, 16]
SUBBANKS = [4, 8, 16, 32]
WIDTHS = [32, 64, 128, 256]
KCS = [64, 128, 256]
ATLAS_PORTS = [64, 128, 192, 256]
LAYOUTS = ["flat", "banked"]
TMEM_WIDTHS = [256, 512, 1024]
TMEM_BANKS = [1, 2, 4, 8, 16]


def enumerate_designs(option: str, dtype: str):
    """Every design of an option and format: smem banking, kc, Atlas port,
    accumulator banking (and its tile count in proj + QK^T)."""
    swizzles = [False, True] if EPI or PROJQK else [False]   # the swizzle only matters to Muon
    slots = ACC_SLOTS if PROJQK else [2]
    for banks, sub, w, kc, wa, sw in itertools.product(BANKS, SUBBANKS, WIDTHS, KCS, ATLAS_PORTS, swizzles):
        for lay in LAYOUTS if banks > 1 else ["flat"]:
            for tw, nb, ns in itertools.product(TMEM_WIDTHS, TMEM_BANKS, slots):
                if nb * tw // 8 <= TMEM_BW_MAX:
                    yield Design(option, MACS[dtype], dtype, banks, sub, w, kc, wa, n_acc=ns * TILE * TILE * 4 // 4096,
                                 partitions=min(2, nb), tmem_cols=nb, tmem_w=tw, swizzle=sw, layout=lay)


def evaluate(d: Design) -> dict:
    """Validity, area and the analytic bound of one design."""
    why = valid(d)
    if why:
        return {"design": d, "pruned": why}
    a = area(d)
    if a is None:
        return {"design": d, "pruned": "illegal macro shape"}
    if a["macro_count"] >= MAX_MACROS:
        return {"design": d, "pruned": f"{a['macro_count']} macros"}
    return {"design": d, "area": a, "bound": bound(d)}


# ------------------------------------------------------------- simulator
def macro_maps(d: Design) -> tuple[dict, dict]:
    """The r2sim `macros` keys of smem and the accumulator. smem: R banks of S
    macros of W bytes; "flat" interleaves the banks line by line, "banked"
    makes each bank a contiguous range. The swizzle covers Muon's buffers.
    Accumulator: its banks side by side."""
    w = d.width // 8
    bank_bytes = d.subbanks * w if d.layout == "flat" else SMEM_RANGE // d.banks
    smem = dict(banks=d.banks, subbanks=d.subbanks, width_bytes=w, bank_bytes=bank_bytes,
                swizzle=[(EPI_AT, SMEM_RANGE)] if d.swizzle else [])
    return smem, dict(banks=1, subbanks=d.tmem_cols, width_bytes=d.tmem_w // 8)


def sim_point(d: Design) -> simconfig.SimPoint:
    """The simulator configuration of a design: the macros are the memories'
    ports (the flow ports do not limit); Muon's links carry its lanes."""
    c = caps(d)
    smem, tmem = macro_maps(d)
    big = 1 << 20
    return simconfig.SimPoint(
        macs=d.macs, atlas_port=d.atlas_port, smem_rd=big, smem_wr=big, tmem_rd=big, tmem_wr=big,
        muons=MUON_CORES, muon_ops=MUON_OPS, muon_smem={w: c["muon_smem"] for w in range(MUON_CORES)},
        muon_tmem={w: max(c["muon_tmem"], 1) for w in range(MUON_CORES)}, cluster_bus=CLUSTER_BUS,
        cluster_hop=CLUSTER_HOP, smem_macros=smem, tmem_macros=tmem, muon_lanes=LANES)


def kernel_point(d: Design, workload: str) -> dict:
    """The kernel parameters (kernels/gemm/host/run.py Point) of a workload on a design."""
    a_t, b_t = operand_types(d.dtype)
    if workload == "projqk":
        m, dd, k = PROJQK_SHAPE
        ob = ELEM[b_t]
        return dict(mode="projqk", dtype=a_t, bdtype=b_t, m=m, n=dd, k=k, tm=dd, tn=dd, kc=min(d.kc, k),
                    ks=min(KS[d.dtype], d.kc, k), m2=PROJQK_M2, epi_stage=int(epi_stage(d)),
                    nslots=d.n_acc * 4096 // (dd * dd * 4), epi_ops=dd * dd * PROJQK_OPS // MUON_CORES,
                    epi_out=math.ceil(dd * dd * ob), epi_at=EPI_AT, wr_pitch=round(dd * ob),
                    wr_word=int(TBLK * ob) if TBLK else 0)
    m, n, k = GEMMS[workload]
    tm, tn = min(d.tm, m), min(d.tn, n)
    kp = dict(mode="gemm", dtype=a_t, bdtype=b_t, m=m, n=n, k=k, tm=tm, tn=tn, kc=min(d.kc, k),
              ks=min(KS[d.dtype], d.kc, k))
    if EPI:
        rd, wr = epi_patterns()
        kp.update(epi_ops=tm * tn * EPI_OPS[EPI] // MUON_CORES, epi_out=math.ceil(tm * tn * epi_out_bytes(d)),
                  epi_stage=int(epi_stage(d)), epi_dst=EPI_DSTS[EPI_DST], epi_at=EPI_AT,
                  rd_pitch=lane_pitch(rd), wr_pitch=lane_pitch(wr))
        if EPI == "transpose" and TBLK:
            kp["wr_word"] = int(TBLK * epi_out_bytes(d))
    return kp


def macs_of(kp: dict) -> int:
    if kp["mode"] == "projqk":   # proj, then S = Q K^T contracting over d = n
        return kp["m"] * kp["n"] * kp["k"] + kp["m2"] * kp["m"] * kp["n"]
    return kp["m"] * kp["n"] * kp["k"]
