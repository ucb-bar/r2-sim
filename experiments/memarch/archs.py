"""Design points of the three SM memory architectures: capacity, macros,
area, analytic bandwidth bound, and the simulator rates.

Options:
  A  TMEM-fed Atlas: operands and accumulators in TMEM (wide macros, fixed
     lane wiring); a small smem with subbanks and a crossbar serves Muon.
  B  Unified smem: one R x S smem feeds Atlas (row port of W_a B/cycle) and
     Muon (crossbar); Atlas keeps 2 x 32x32 accumulators (1 in the array, 1
     drain buffer) and spills partials / drains C to smem.
  C  Blackwell-like: A/B in an R x S smem (row port W_a); accumulators in a
     TMEM of N_acc 32x32 fp32 tiles; Muon reaches TMEM by lane partition.

Assumptions (see ASSUMPTIONS for the list printed with results) are module
constants so they are easy to swap.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import area as A
import muonxbar
import simconfig
import smemconf

# ---------------------------------------------------------------- assumptions
LANES = 16                # lanes per Muon core
MUON_CORES = 2
MUON_OPS = 128            # lane-ops per cycle per core (256 per SM, as configs/sm.yaml)
WORD = 4                  # bytes per lane access
ACC_ARRAY = 8192          # outer: bytes of accumulator in/at the array (2 x 32x32 fp32); inner: 0
MUON_SCRATCH = 32 << 10   # Muon private data in smem
TMEM_W = 256              # TMEM macro width (bits): "large, wide macros"
OPBUF_W = 256             # Atlas-local operand buffer macro width
D = 128                   # attention head dim
KV = 128                  # attention key block
SM_OPS = 8                # softmax lane-ops per element of S
MAX_MACROS = 128          # hard limit: total macros < 128
# dtype "a" (A and B the same) or "axb" (activations A x weights B, e.g. fp8xfp4).
MACS = {"bf16": 2048, "fp8": 4096, "fp4": 8192,   # Atlas: 32x32 PEs, 2 bf16, 4 fp8 or 8 fp4 MACs per PE per cycle
        "fp8xfp4": 4096, "bf16xfp4": 2048}        # mixed: the slower operand's rate (as r2sim)
ELEM = {"bf16": 2, "fp8": 1, "fp4": 17 / 32}      # bytes per element (fp4: mxfp4, 4 bits + 1 scale byte per 32, as r2sim)


def operand_types(dtype: str) -> tuple[str, str]:
    """(A type, B type) of a dtype name."""
    a, _, b = dtype.partition("x")
    return a, b or a


B_ACC = True              # B keeps a 2-tile accumulator memory beside Atlas (Atlas-only, no Muon port): the baseline
GEMM_ONLY = True          # GEMM study: capacity = the GEMM working set; no attention, no Muon workloads
# Atlas dataflow. "inner": B stationary in the PEs (32 rows x MACs-per-PE
# k-steps x 32 columns), A rows stream through, each column reduces KS
# k-steps per cycle and writes a partial C row out (no accumulator in the
# array). "outer": output stationary 32x32 block, A and B broadcast.
FLOW = "inner"
ARRAY_N = 32                         # array columns (outputs per A row per pass)
KS = {"bf16": 64, "fp8": 128, "fp4": 256, "fp8xfp4": 128, "bf16xfp4": 64}   # inner: k-steps reduced per pass (32 rows x MACs per PE)
MUON_LOAD = 0.5           # background Muon work: this fraction of its ideal smem port over the GEMM
BG_TASK = 16 << 10        # bytes in (and out) of one background Muon task
ASSUMPTIONS = [
    f"Muon: {MUON_CORES} cores x {LANES} lanes, {WORD} B per lane access, {MUON_OPS} lane-ops/cycle per core",
    f"Atlas dataflow {FLOW}: " + ("B stationary in the PEs (64 bf16 / 128 fp8 / 256 fp4 k x 32 columns, "
    "double-buffered, not counted in area); A rows stream; every pass writes a 32-wide partial C row (fp32) to the "
    "accumulator memory (TMEM in A and C, a 2-tile accumulator in B with B_ACC, else smem)" if FLOW == "inner" else
    f"output stationary 32x32 block; in-array accumulator {ACC_ARRAY} B, not counted in area"),
    "MAC rate: 2048 bf16, 4096 fp8, 8192 fp4 (mxfp4, 17/32 B per element); a mixed A x B (fp8xfp4, "
    "bf16xfp4) runs at the slower operand's rate",
    f"TMEM macros {TMEM_W} b wide; Atlas-local operand buffers {OPBUF_W} b wide",
    f"Muon scratch {MUON_SCRATCH // 1024} KiB in smem; attention head dim {D}, key block {KV}, softmax {SM_OPS} lane-ops/element",
    "smem bandwidth = R x S macros x width/8 per cycle, read and write separate (1R1W)",
    "Atlas row port reads one bank row: W_a <= S x width/8; W_a in 64-256 B/cycle (operand demand: inner "
    "160 / 192 / 256 B at 128 / 64 / 32 tile rows; outer 256)",
    "Muon TMEM access: one partition per core per cycle: min(lanes x 4, TMEM/partitions)",
    "Atlas operand reuse over a block > 32x32 needs an Atlas-local double-buffered operand buffer 2 (bm+bn) kc b",
    "HBM ideal (no latency, unlimited); DMA writes still charge the on-SM write ports",
    "Finished tiles stay in the accumulator; the DMA drains them to HBM over the cluster bus "
    "(tmem <-> DMA, 64 B/cycle; DMA <-> smem ideal). No output tiles in smem",
    "Arbitration: first-come per task chunk in r2-sim; in the smem conflict model (B, C) Atlas first, others rotating",
    f"Atlas 32x32 PEs: {MACS['bf16']} bf16 or {MACS['fp8']} fp8 MACs per cycle; "
    + ("operand reuse: A over 32 columns, B over the tile's rows" if FLOW == "inner" else "operand-reuse block 32x32"),
    f"Background Muon workloads (transpose, gather): a 512x512x1024 GEMM with Muon moving {MUON_LOAD} of its "
    f"ideal smem bandwidth (2 x 64 B/cycle) over the GEMM's ideal time, {BG_TASK // 1024} KiB in + out per task",
    "Muon pattern efficiency of a read+write workload: harmonic mean of the read and write patterns (equal bytes)",
    "Scatter = gather in this model (1R1W macros, same conflicts for reads and writes)",
    "B and C: Atlas port and Muon smem link scaled by smemconf (every requester placed on macros at once: "
    "Atlas ping buffers, DMA pong buffers, spills, Muon through its crossbar)",
]


@dataclass(frozen=True)
class Design:
    option: str
    macs: int = 1024          # P
    dtype: str = "bf16"
    banks: int = 2            # R
    subbanks: int = 16        # S
    width: int = 32           # smem macro width (bits)
    radix: int | None = None  # Muon crossbar radix; None = full
    kc: int = 64
    block: int = 32           # Atlas operand-reuse block bm = bn
    atlas_port: int = 128     # W_a (B, C)
    n_acc: int = 0            # TMEM accumulator tiles (A, C)
    partitions: int = 2       # TMEM lane partitions (A, C)
    tmem_cols: int = 0        # TMEM macros side by side (A, C)
    qr: int = 64              # attention query rows per block
    swizzle: bool = False     # smem XOR address swizzle (Muon accesses)
    layout: str = "flat"      # smem address map (B, C): "flat" low-order banks, "banked" high-order banks (smemconf)
    tm: int = 0               # GEMM output tile rows (0: the option's rule)
    tn: int = 0               # GEMM output tile columns

    @property
    def b(self) -> float:
        """Bytes per element when A and B match (attention, Muon paths)."""
        a, b = operand_types(self.dtype)
        assert a == b, f"{self.dtype}: use ba / bb"
        return ELEM[a]

    @property
    def ba(self) -> float:
        return ELEM[operand_types(self.dtype)[0]]

    @property
    def bb(self) -> float:
        return ELEM[operand_types(self.dtype)[1]]

    def label(self) -> str:
        r = "full" if self.radix is None else f"r{self.radix}"
        s = f"{self.option} P{self.macs} {self.dtype} {self.banks}x{self.subbanks}x{self.width}b {r}{' xor' if self.swizzle else ''} kc{self.kc} blk{self.block} q{self.qr}"
        if self.option in "BC":
            s += f" Wa{self.atlas_port}" + (" hibank" if self.layout == "banked" else "")
        if self.option in "AC" or (self.option == "B" and B_ACC):
            s += f" acc{self.n_acc} p{self.partitions} tc{self.tmem_cols}"
        if self.tm:
            s += f" t{self.tm}x{self.tn}"
        return s


def has_acc(d: "Design") -> bool:
    """Partial sums in an accumulator memory beside Atlas ("tmem"): C, A, and B with B_ACC."""
    return d.option in "AC" or (d.option == "B" and B_ACC)


# ------------------------------------------------------------ workload shapes
def attn_rows(d: Design) -> int | None:
    """Query rows per block (the knob qr): S (x2) and O must fit the
    accumulator memory (TMEM for A and C; B's smem is sized for it)."""
    if d.qr < d.block:
        return None
    if d.option in "AC" and d.qr * (2 * KV + D) * 4 > d.n_acc * 4096:
        return None
    return d.qr


def gemm_tile(d: Design) -> int | None:
    """Square-ish output tile (rows = cols) of the GEMM: A and C hold two
    tiles' partials in TMEM; B: 32 (block-major, no spills) or 128."""
    if d.option == "B":
        return None  # chosen per workload (gemm_tiles_b)
    for t in (128, 64, 32):
        if 2 * t * t * 4 <= d.n_acc * 4096 and t >= d.block:
            return t
    return None


# ----------------------------------------------------------------- capacities
def capacities(d: Design) -> dict:
    """Bytes each memory must hold (max over the attention and GEMM working sets)."""
    b, kc = d.ba, d.kc
    qr = d.qr
    if d.tm:
        tm, tn = d.tm, d.tn
    else:
        tm = tn = (gemm_tile(d) or 128) if d.option in "AC" else gemm_plan_b(d, "square")
    att_ops = qr * D * b + 4 * KV * D * b + 2 * qr * KV * b       # Q, K^T x2, V x2, P x2
    att_acc = (2 * qr * KV + qr * D) * 4                         # S x2, O (fp32)
    if GEMM_ONLY:
        att_ops = att_acc = 0
    gemm_ops = 2 * (tm * d.ba + tn * d.bb) * kc                  # two stages of A and B chunks
    gemm_acc = 2 * tm * tn * 4                                   # two tiles of fp32 partials
    # Finished tiles stay in the accumulator and the DMA drains them to HBM
    # over the cluster bus: no smem copy. Without an accumulator, two in smem.
    gemm_out = 0 if has_acc(d) else 2 * tm * tn * 2
    opbuf = 2 * (2 * d.block) * kc * b if d.block > 32 else 0
    if d.option == "A":
        return {"tmem": max(att_ops, gemm_ops) + d.n_acc * 4096, "smem": MUON_SCRATCH + gemm_out, "opbuf": opbuf}
    if has_acc(d):   # B and C: operands in smem, partial tiles in the accumulator / TMEM
        return {"smem": max(att_ops, gemm_ops) + gemm_out + MUON_SCRATCH, "tmem": d.n_acc * 4096, "opbuf": opbuf}
    # B: everything in smem; the GEMM tile of its plan.
    out = {"smem": max(att_ops + att_acc, gemm_ops + gemm_acc + gemm_out) + MUON_SCRATCH, "opbuf": opbuf}
    if FLOW == "outer":
        out["drain"] = 4096
    return out


def columns(bytes_: int, cols: int, width: int) -> tuple[int, A.Array] | None:
    """Macros for `bytes_` over `cols` macro columns of `width` bits: (cols,
    the array of one column) or None if the compiler has no shape for it.
    A column is a bank `width` wide and bytes_ * 8 / cols / width words deep,
    built from the cheapest macro shape (depth a power of two, stacked past
    the compiler's deepest macro)."""
    words = max(1, math.ceil(bytes_ * 8 / cols / width))
    arr = A.bank(width, words)
    return None if arr is None else (cols, arr)


def macros(d: Design) -> dict | None:
    """Macro inventory: name -> (columns, array per column)."""
    cap = capacities(d)
    out = {}
    out["smem"] = columns(cap["smem"], d.banks * d.subbanks, d.width)
    if "tmem" in cap:
        out["tmem"] = columns(cap["tmem"], d.tmem_cols, TMEM_W)
    if cap.get("opbuf"):
        cols = max(1, math.ceil(atlas_operand_rate(d, d.block) / (OPBUF_W // 8)))
        out["opbuf"] = columns(cap["opbuf"], cols, OPBUF_W)
    if "drain" in cap:
        out["drain"] = columns(cap["drain"], max(1, math.ceil(4096 * 8 / 2048 / OPBUF_W)), OPBUF_W)
    if any(v is None for v in out.values()):
        return None
    return out


def atlas_operand_rate(d: Design, block: int) -> float:
    """B/cycle of A and B the array reads at full rate with a block x block reuse block."""
    return 2 * block * d.b * d.macs / (block * block)


def mm_block(d: Design, rows: int, bl: int) -> tuple[int, int]:
    """(bm, bn) of one Atlas matmul: inner, all `rows` of the tile against a
    32-column B slice; outer, the bl x bl reuse block."""
    return (rows, ARRAY_N) if FLOW == "inner" else (bl, bl)


def ks_of(d: Design) -> int:
    """k-steps per Atlas pass (one partial C write per output per pass)."""
    return KS[d.dtype] if FLOW == "inner" else d.kc


def operand_bpm(d: Design, rows: int, bl: int) -> float:
    """Bytes of A and B per MAC: each A element feeds bn MACs, each B element bm."""
    bm, bn = mm_block(d, rows, bl)
    return d.ba / bn + d.bb / bm


def partial_bytes(d: Design, k: int, outputs: int, held: bool = False) -> float:
    """fp32 partial-C bytes read (= written) for `outputs` outputs of a k-step
    reduction: one read-modify-write per pass after the first; outer: none
    when the block stays in the array (`held`)."""
    if FLOW == "outer" and held:
        return 0
    passes = max(1, k // ks_of(d))
    return (passes - 1) * outputs * 4


# ------------------------------------------------------------------- area
_LOGIC = None


def logic() -> dict:
    global _LOGIC
    if _LOGIC is None:
        _LOGIC = A.load_logic()
    return _LOGIC


def ports(d: Design) -> dict:
    """Every port of a design (area.Xbar), by name. Two directions of smem
    wiring: Muon reaches every macro through a full (or radix-r) crossbar,
    sliced per 32-bit lane word; Atlas and DMA reach smem through fixed
    column wiring: slot j of the W_a-byte port is wired to every M-th macro
    column (M = slots) and selects one of the R x S / M macros there
    (with a full-row port: one of the R banks), sliced per macro column.
    TMEM columns are wired to Atlas directly; each Muon core selects among
    its partition's columns, sliced per 32-bit lane word."""
    ncols = d.banks * d.subbanks
    out = {"muon_smem": A.Xbar("muon_smem", LANES * MUON_CORES, ncols, 32, 2, d.radix, slice=32)}
    if d.option in "BC":
        slots = max(1, min(ncols, d.atlas_port * 8 // d.width))
        per = max(1, ncols // slots)
        out["atlas_smem"] = A.Xbar("atlas_smem", per, 1, d.width, 1 if has_acc(d) else 2, copies=slots,
                                   slice=d.width)
        # DMA <-> smem, both directions: operands in, smem results out to HBM.
        out["dma_smem"] = A.Xbar("dma_smem", 1, per, d.width, 2, copies=slots, slice=d.width)
    tc = d.tmem_cols
    if has_acc(d):
        out["atlas_tmem"] = A.Xbar("atlas_tmem", 1, 1, TMEM_W, 2, copies=tc, slice=TMEM_W)
    if has_acc(d) and d.option in "BC":
        # The accumulator's port onto the cluster bus (DMA, SimPoint.cluster_bus
        # B/cycle): finished tiles to HBM and, in B, Atlas outputs to smem.
        out["dma_tmem"] = A.Xbar("dma_tmem", 1, 1, TMEM_W, 1, copies=tc, slice=TMEM_W)
    if d.option in "AC":
        out["muon_tmem"] = A.Xbar("muon_tmem", tc // d.partitions, max(1, LANES * 32 // TMEM_W), TMEM_W, 2,
                                  copies=MUON_CORES, slice=32)
    if d.option == "A":
        out["dma_tmem"] = A.Xbar("dma_tmem", 1, 1, TMEM_W, 1, copies=d.tmem_cols, slice=TMEM_W)
    return out


def area(d: Design) -> dict | None:
    lg = logic()
    inv = macros(d)
    if inv is None:
        return None
    mac = {k: cols * arr.area for k, (cols, arr) in inv.items()}
    count = sum(cols * arr.macros for cols, arr in inv.values())
    ncols = d.banks * d.subbanks
    lanes = LANES * MUON_CORES
    xb = {k: x.area(lg) for k, x in ports(d).items()}
    other = {"arbiters": A.arbiter_area(3, ncols, lg)}
    if d.swizzle:
        # per lane: XOR log2(macros) address bits (a MUX2-sized gate each, both read and write)
        other["addr_xor"] = lg["k_xp"] * lanes * 2 * max(1, math.ceil(math.log2(ncols)))
    if has_acc(d):
        other["tmem_arbiters"] = A.arbiter_area(3, d.tmem_cols, lg)
    xbar = sum(xb.values())
    total = sum(mac.values()) + xbar + sum(other.values())
    # inventory: [macros, words, io bits] per memory, as before, plus the array's shape
    return {"total": total, "macros": mac, "macro_count": count, "xbar": xbar, "xbars": xb, "other": other,
            "inventory": {k: [cols * arr.macros, arr.macro.words, arr.macro.io, f"{cols} cols of {arr.describe()}"]
                          for k, (cols, arr) in inv.items()}}


# ------------------------------------------------------------ bandwidth caps
@lru_cache(maxsize=None)
def muon_eff(pattern: str, banks: int, subbanks: int, width: int, radix: int | None,
             swizzle: bool = False) -> float:
    return muonxbar.efficiency(pattern, banks, subbanks, width, radix, lanes=LANES, cores=MUON_CORES,
                               accesses=128, swizzle=swizzle)


# Muon smem access patterns (read, write) of each workload.
PATTERN_OF = {"transpose": ("row", "col"), "gather": ("gather", "row"), "gather32": ("gather32", "row")}
BG_WORKLOADS = list(PATTERN_OF)


def workload_eff(d: Design, workload: str) -> float:
    """Muon smem port efficiency of a workload: harmonic mean of its read and
    write patterns (equal bytes); softmax and the rest: row."""
    pats = PATTERN_OF.get(workload, ("row", "row"))
    effs = [muon_eff(p, d.banks, d.subbanks, d.width, d.radix, d.swizzle) for p in pats]
    return len(effs) / sum(1 / e for e in effs)


def caps(d: Design, workload: str = "attn") -> dict:
    smem = d.banks * d.subbanks * d.width / 8
    tmem = d.tmem_cols * TMEM_W / 8 if has_acc(d) else 0
    c = {"smem_rd": smem, "smem_wr": smem, "tmem_rd": tmem, "tmem_wr": tmem,
         "muon_smem": LANES * WORD * workload_eff(d, workload),
         "muon_tmem": min(LANES * WORD, tmem / d.partitions) if tmem and d.option in "AC" else 0}
    if d.option in "BC":
        c["atlas_port"] = d.atlas_port
    return c


def valid(d: Design) -> str | None:
    """Why the design cannot be built (None: it can)."""
    if d.option in "BC" and d.atlas_port > d.subbanks * d.width / 8:
        return "atlas port wider than a bank row"
    if d.option in "AC" and d.tmem_cols % d.partitions:
        return "tmem columns not a multiple of partitions"
    if d.option == "B" and d.block != 32:
        return "B keeps 2 tiles: block 32"
    if not GEMM_ONLY and attn_rows(d) is None:
        return "attention block does not fit (TMEM) or is below the reuse block"
    if has_acc(d) and (2 * d.tm * d.tn * 4 > d.n_acc * 4096 if d.tm else gemm_tile(d) is None):
        return "TMEM too small for the GEMM working set"
    if not GEMM_ONLY and (D % d.kc or KV % d.kc):
        return "kc must divide 128 for attention"
    if FLOW == "inner" and d.kc < KS[d.dtype]:
        return "inner product: a DMA chunk must hold the array's k depth (kc >= 64 bf16, 128 fp8)"
    return None


# ------------------------------------------------------------ analytic bound
def demands_attn(d: Design) -> tuple[dict, float, float]:
    """Bytes per Atlas-cycle on each resource for one attention step at full
    Atlas rate; (demand per cycle, Atlas cycles per step, Muon cycles per step)."""
    qr, b, bl = attn_rows(d), d.b, d.block
    macs = 2 * qr * KV * D
    t = macs / d.macs
    opr = macs * operand_bpm(d, qr, bl)            # operand reads
    # Partials: S over d (outer: in kc chunks, kept in the array when <= 2
    # blocks fit; inner: one RMW per pass after the first); O over every
    # pass of every step (it accumulates over the key blocks).
    s_blocks = (qr // bl) * (KV // bl)
    s_part = partial_bytes(d, D, qr * KV, held=s_blocks <= 2 and bl * bl * 4 * s_blocks <= ACC_ARRAY)
    o_part = (KV // ks_of(d)) * qr * D * 4
    s_out, s_in_muon = qr * KV * 4, qr * KV * 4
    p_out, dma = qr * KV * b, 2 * KV * D * b
    opm = "tmem" if d.option == "A" else "smem"
    acm = "tmem" if has_acc(d) else "smem"
    dem = {f"{opm}_rd": opr, f"{opm}_wr": p_out + dma}
    dem[f"{acm}_rd"] = dem.get(f"{acm}_rd", 0) + s_part + o_part + s_in_muon
    dem[f"{acm}_wr"] = dem.get(f"{acm}_wr", 0) + s_part + o_part + s_out
    if d.option in "BC":
        dem["atlas_port"] = opr
    # Muon per core: half of S read, half of P written.
    link_r = caps(d)["muon_tmem" if acm == "tmem" else "muon_smem"]
    link_w = caps(d)["muon_tmem" if opm == "tmem" else "muon_smem"]
    t_muon = 50 + max(SM_OPS * qr * KV / 2 / MUON_OPS, s_in_muon / 2 / max(link_r, 1e-9),
                      p_out / 2 / max(link_w, 1e-9))
    return {k: v / t for k, v in dem.items()}, t, t_muon


def gemm_plan_b(d: Design, kind: str) -> int:
    """B's GEMM tile: the one with the lower peak demand (32: block-major,
    DMA traffic = Atlas traffic; 128: chunk-major, partial spills)."""
    best = None
    for t in (32, 64, 128):
        dem = demands_gemm(d, kind, tile=t)
        peak = max(dem[k] / caps(d)[k] for k in dem if caps(d).get(k))
        if peak <= 1 / 0.95:
            return t  # the smallest tile that keeps Atlas fed: least capacity
        if best is None or peak < best[0]:
            best = (peak, t)
    return best[1]


GEMMS = {"square": (1024, 1024, 1024), "skinny": (64, 4096, 4096), "kheavy": (256, 256, 8192),
         "mid": (512, 512, 1024)}   # mid: the GEMM beside the background Muon workloads


def gemm_shape(d: Design, kind: str, tile: int | None = None) -> tuple[int, int, int]:
    """(tm, tn, bm) of a GEMM workload."""
    m, n, k = GEMMS[kind]
    if d.tm and not tile:
        return min(d.tm, m), min(d.tn, n), min(d.block, d.tm, d.tn, m)
    t = tile or (gemm_tile(d) if d.option in "AC" else gemm_plan_b(d, kind))
    tm = min(t, m)
    tn = min(t * t // tm, n, 128)
    bl = min(d.block, tm, tn)
    return tm, tn, bl


def demands_gemm(d: Design, kind: str, tile: int | None = None) -> dict:
    m, n, k = GEMMS[kind]
    tm, tn, bl = gemm_shape(d, kind, tile)
    per_mac = 1 / d.macs                            # cycles per MAC
    opr = operand_bpm(d, tm, bl) / per_mac           # bytes per cycle
    blocks = (tm // bl) * (tn // bl)
    spill = partial_bytes(d, k, m * n, held=blocks <= 2 and blocks * bl * bl * 4 <= ACC_ARRAY) / (m * n * k) / per_mac
    dma = (d.ba / tn + d.bb / tm) / per_mac
    out = 2 / k / per_mac
    opm = "tmem" if d.option == "A" else "smem"
    acm = "tmem" if has_acc(d) else "smem"
    dem = {f"{opm}_rd": opr, f"{opm}_wr": dma}
    dem[f"{acm}_rd"] = dem.get(f"{acm}_rd", 0) + spill + (out if has_acc(d) else 0)   # + DMA drain
    dem[f"{acm}_wr"] = dem.get(f"{acm}_wr", 0) + spill + out
    if d.option in "BC":
        dem["atlas_port"] = opr
    return dem


def bound(d: Design) -> dict:
    """Analytic utilization bound: min over resources of cap / demand, and
    Atlas / Muon overlap, for attention and the square GEMM."""
    c = caps(d)
    if GEMM_ONLY:
        att, t, tm = 1.0, 0, 0
    else:
        dem, t, tm = demands_attn(d)
        att = min([1.0] + [c[k] / v for k, v in dem.items() if v > 0] + [t / tm])
    sq = demands_gemm(d, "square")
    gem = min([1.0] + [c[k] / v for k, v in sq.items() if v > 0])
    return {"attn": att, "gemm": gem, "muon_cycles": tm, "atlas_cycles": t}


# ------------------------------------------------------------- enumeration
KNOBS = {
    "A": dict(banks=[1, 2, 4], subbanks=[4, 8, 16, 32], n_acc=[4, 8, 16, 32], partitions=[2, 4],
              tmem_mult=[1, 2, 4, 8]),
    "B": dict(banks=[1, 2, 4, 8, 16], subbanks=[4, 8, 16, 32], atlas_port=[64, 128, 192, 256]),
    "C": dict(banks=[1, 2, 4, 8, 16], subbanks=[4, 8, 16, 32], atlas_port=[64, 128, 192, 256],
              n_acc=[2, 4, 8, 16], partitions=[2, 4], tmem_mult=[1, 2, 4, 8]),
}
WIDTHS = [32, 64, 128, 256]
RADIX = [2, 4, 8, None]
SWIZZLE = [False, True]
LAYOUTS = ["flat", "banked"]   # smem address map of B and C
KCS = [64, 128]           # kc must divide 128 (attention)
BLOCKS = [32]             # Atlas computes 32x32 output blocks (fixed)
QRS = [32, 64, 128]       # attention query rows per block
TILE_SIDES = [32, 64, 128]   # GEMM-only: output tile rows tm and columns tn (knobs)
if GEMM_ONLY:
    # No Muon workload runs: its crossbar is fixed (full, no swizzle) and
    # still charged; kc up to 256 (fp4's array depth); qr unused.
    RADIX, SWIZZLE, QRS, KCS = [None], [False], [64], [64, 128, 256]


def enumerate_designs(option: str, macs: int, dtype: str):
    if GEMM_ONLY:
        yield from enumerate_gemm(option, macs, dtype)
        return
    k = KNOBS[option]
    for banks, sub, w, radix, sw, kc, blk, qr in itertools.product(
            k["banks"], k["subbanks"], WIDTHS, RADIX, SWIZZLE, KCS, BLOCKS, QRS):
        if option == "B":
            for wa, lay in itertools.product(k["atlas_port"], LAYOUTS if banks > 1 else ["flat"]):
                yield Design("B", macs, dtype, banks, sub, w, radix, kc, blk, atlas_port=wa, qr=qr, swizzle=sw,
                             layout=lay)
        else:
            for nacc, part, mult in itertools.product(k["n_acc"], k["partitions"], k["tmem_mult"]):
                ports = k.get("atlas_port", [0])
                lays = LAYOUTS if option == "C" and banks > 1 else ["flat"]
                for wa, lay in itertools.product(ports, lays):
                    yield Design(option, macs, dtype, banks, sub, w, radix, kc, blk, atlas_port=wa or 0,
                                 n_acc=nacc, partitions=part, tmem_cols=part * mult, qr=qr, swizzle=sw,
                                 layout=lay)


def enumerate_gemm(option: str, macs: int, dtype: str):
    """GEMM study: B and C with the output tile (tm, tn) as knobs. C's TMEM
    holds exactly two tiles of fp32 partials (n_acc = 2 tm tn 4 / 4 KiB)."""
    k = KNOBS[option]
    for banks, sub, w, kc, tm, tn, wa in itertools.product(
            k["banks"], k["subbanks"], WIDTHS, KCS, TILE_SIDES, TILE_SIDES, k["atlas_port"]):
        for lay in LAYOUTS if banks > 1 else ["flat"]:
            base = dict(banks=banks, subbanks=sub, width=w, kc=kc, atlas_port=wa, layout=lay, tm=tm, tn=tn)
            if option == "B" and not B_ACC:
                yield Design("B", macs, dtype, **base)
            else:
                for mult in (1, 2, 4, 8):
                    yield Design(option, macs, dtype, n_acc=2 * tm * tn * 4 // 4096, partitions=2,
                                 tmem_cols=2 * mult, **base)


def evaluate(d: Design) -> dict:
    """Validity, area and the analytic bound of one design."""
    why = valid(d)
    if why:
        return {"design": d, "pruned": why}
    a = area(d)
    if a is None:
        return {"design": d, "pruned": "illegal macro shape"}
    if a["macro_count"] >= MAX_MACROS:
        return {"design": d, "pruned": f"{a['macro_count']} macros", "area": a}
    bd = bound(d)
    out = {"design": d, "area": a, "bound": bd}
    if min(bd["attn"], bd["gemm"]) < 0.95:
        out["pruned"] = f"bandwidth bound attn {bd['attn']:.2f} gemm {bd['gemm']:.2f}"
    return out


# ------------------------------------------------------- smem conflict model
SMEM_PRIO = "atlas"        # smem arbitration in smemconf: "atlas" first, or "fair" (rotating)
SMEM_PORTS = "1r1w"        # macro ports of smem in the conflict model (smemconf)
SMEM_CONFLICTS = True      # apply smemconf's efficiencies to B and C in the simulator
SMEM_EFF: dict = {}        # key -> {"atlas", "muon"}; filled by sweep.py (computed on demand otherwise)


def smem_streams(d: Design, workload: str) -> dict:
    """Every smem requester of B and C at full Atlas rate (B/cycle) and the
    buffer sizes (bytes), for smemconf."""
    b = d.ba
    if workload == "attn":
        qr, bl = attn_rows(d), d.block
        macs = 2 * qr * KV * D
        t = macs / d.macs
        s_blocks = (qr // bl) * (KV // bl)
        s_part = partial_bytes(d, D, qr * KV, held=s_blocks <= 2 and bl * bl * 4 * s_blocks <= ACC_ARRAY)
        o_part = (KV // ks_of(d)) * qr * D * 4
        s_out = s_in = qr * KV * 4
        p_out = qr * KV * b
        bm, bn = mm_block(d, qr, bl)
        st = {"atlas": macs * operand_bpm(d, qr, bl) / t, "dma": 2 * KV * D * b / t, "a_share": bm / bn,
              "a_buf": math.ceil(qr * d.kc * b), "b_buf": math.ceil(KV * d.kc * b), "acc_buf": qr * (KV + D) * 4}
        if d.option == "B":   # partials and S in smem; Muon reads S, writes P
            st.update(acc_rd=(s_part + o_part) / t, acc_wr=(s_part + o_part + s_out) / t,
                      muon=(s_in + p_out) / t / MUON_CORES, muon_rpat="row", muon_wpat="row")
        else:                 # C: S in TMEM; Muon writes P to smem
            st.update(acc_rd=0, acc_wr=0, muon=p_out / t / MUON_CORES, muon_rpat=None, muon_wpat="row")
        return st
    kind = "mid" if workload in BG_WORKLOADS else workload
    m, n, k = GEMMS[kind]
    tm, tn, bl = gemm_shape(d, kind)
    blocks = (tm // bl) * (tn // bl)
    spill = partial_bytes(d, k, m * n, held=blocks <= 2 and blocks * bl * bl * 4 <= ACC_ARRAY) / (m * n * k) * d.macs
    out = 2 / k * d.macs
    bm, bn = mm_block(d, tm, bl)
    st = {"atlas": operand_bpm(d, tm, bl) * d.macs, "a_share": (d.ba / bn) / (d.bb / bm),
          "dma": (d.ba / tn + d.bb / tm) * d.macs,   # drain goes accumulator -> HBM, not through smem
          "a_buf": math.ceil(tm * d.kc * d.ba), "b_buf": math.ceil(tn * d.kc * d.bb), "acc_buf": tm * tn * 4,
          "acc_rd": 0 if has_acc(d) else spill, "acc_wr": 0 if has_acc(d) else spill + out,
          "muon": 0, "muon_rpat": None, "muon_wpat": None}
    if workload in BG_WORKLOADS:
        r, w = PATTERN_OF[workload]
        st.update(muon=MUON_LOAD * LANES * WORD, muon_rpat=r, muon_wpat=w)
    return st


def smem_key(d: Design, workload: str) -> tuple:
    st = smem_streams(d, workload)
    return (d.banks, d.subbanks, d.width, d.radix, d.swizzle, d.atlas_port, SMEM_PORTS, d.layout, SMEM_PRIO,
            tuple(sorted((k, round(v, 3) if isinstance(v, float) else v) for k, v in st.items())))


def smem_eff(d: Design, workload: str) -> dict:
    k = smem_key(d, workload)
    if k not in SMEM_EFF:
        SMEM_EFF[k] = smemconf.efficiencies(d, smem_streams(d, workload), SMEM_PORTS, d.layout, SMEM_PRIO)
    return SMEM_EFF[k]


# ------------------------------------------------------------- sim mapping
def sim_point(d: Design, workload: str = "attn", ideal: bool = False) -> simconfig.SimPoint:
    c = caps(d, workload)
    if ideal:
        big = 1 << 20
        return simconfig.SimPoint(macs=sim_macs(d), atlas_port=None, smem_rd=big, smem_wr=big, tmem_rd=big,
                                  tmem_wr=big, muons=MUON_CORES, muon_ops=MUON_OPS,
                                  muon_smem={w: big for w in range(MUON_CORES)},
                                  muon_tmem={w: big for w in range(MUON_CORES)})
    if SMEM_CONFLICTS and d.option in "BC":
        e = smem_eff(d, workload)
        c["atlas_port"] = d.atlas_port * e["atlas"]
        c["muon_smem"] = LANES * WORD * e["muon"]
    return simconfig.SimPoint(
        macs=sim_macs(d), atlas_port=c.get("atlas_port"), acc_buffer=ACC_ARRAY if FLOW == "outer" else 0,
        smem_rd=c["smem_rd"], smem_wr=c["smem_wr"], tmem_rd=c["tmem_rd"], tmem_wr=c["tmem_wr"],
        muons=MUON_CORES, muon_ops=MUON_OPS,
        muon_smem={w: c["muon_smem"] for w in range(MUON_CORES)},
        muon_tmem={w: max(c["muon_tmem"], 1) for w in range(MUON_CORES)})


def kernel_point(d: Design, workload: str, scale: float = 1.0) -> dict:
    """The kernel fields of a workload on a design."""
    opm = "tmem" if d.option == "A" else "smem"
    acm = "tmem" if has_acc(d) else "smem"
    if workload == "attn":
        qr = attn_rows(d)
        bm, bn = mm_block(d, qr, min(d.block, qr))
        return dict(mode="attn", dtype=d.dtype, tm=qr, bm=bm, bn=bn, kc=d.kc, ks=min(ks_of(d), d.kc),
                    opmem=opm, accmem=acm, qblocks=2, kvblocks=max(2, int(16 * scale)), d=D, sm_ops=SM_OPS)
    if workload == "muon_alone":
        qr = attn_rows(d)
        src = acm
        return dict(mode="muon", tasks=max(2, int(16 * scale)) * 2, ops=SM_OPS * qr * KV // 2,
                    bytes_in=qr * KV * 4 // 2, bytes_out=qr * KV * d.b // 2, mmem=src, cores=2)
    if workload in BG_WORKLOADS:
        m, n, k = GEMMS["mid"]
        tm, tn, bl = gemm_shape(d, "mid")
        t_ideal = m * n * k / d.macs
        per_core = MUON_LOAD * LANES * WORD * t_ideal / (2 * BG_TASK)   # tasks per core
        bm, bn = mm_block(d, tm, bl)
        return dict(mode="gemm", dtype=d.dtype, m=m, n=n, k=k, tm=tm, tn=tn, bm=bm, bn=bn,
                    kc=min(d.kc, k), ks=min(ks_of(d), d.kc, k), opmem=opm, accmem=acm, bg=max(1, round(per_core)),
                    ops=BG_TASK // WORD, bytes_in=BG_TASK, bytes_out=BG_TASK, cores=MUON_CORES)
    m, n, k = GEMMS[workload]
    tm, tn, bl = gemm_shape(d, workload)
    bm, bn = mm_block(d, tm, bl)
    a_t, b_t = operand_types(d.dtype)
    kp = dict(mode="gemm", dtype=a_t, bdtype=b_t, m=m, n=n, k=k, tm=tm, tn=tn, bm=bm, bn=bn,
              kc=min(d.kc, k), ks=min(ks_of(d), d.kc, k), opmem=opm, accmem=acm)
    return kp


def sim_macs(d: Design) -> int:
    """Atlas MAC rate given to the simulator (fp4 is r2sim's mxfp4)."""
    return d.macs


def macs_of(kp: dict) -> int:
    if kp["mode"] == "gemm":
        return kp["m"] * kp["n"] * kp["k"]
    if kp["mode"] == "attn":
        return kp["qblocks"] * kp["kvblocks"] * 2 * kp["tm"] * KV * kp["d"]
    return 0


def to_json(d: Design) -> dict:
    return asdict(d)
