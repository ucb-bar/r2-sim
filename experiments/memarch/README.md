# memarch: the cheapest SM memory that keeps Atlas fed

Question: what is the smallest SRAM area (macros + crossbars + logic) that keeps Atlas
at >= 95% on attention and GEMMs while 2 Muon cores run softmax at the same time?

## The three options

- **A.** Everything Atlas touches is in TMEM. A small smem behind a crossbar serves Muon.
- **B.** One smem holds everything. Atlas keeps only 2 accumulator tiles (32x32 fp32), so partial sums spill to smem.
- **C.** Operands are in smem. Accumulators are in a TMEM of N_acc tiles, and Muon reads that TMEM by lane partition.

## How a design becomes a number

```
knobs ──> capacity ──> macros (count x depth x width) ──> area     (area.py)
  │
  └────> port bandwidths (B/cycle) ──> r2sim runs the RISC-V kernel ──> utilization
          smemconf.py (B, C): every smem requester on its macro at once
          -> scales Atlas's port and Muon's link
```

- **Bandwidth sets the macro count:** banks x subbanks macros, each `width` bits per cycle (1R1W).
- **Capacity sets the macro depth:** the working set / columns, each column built from the cheapest compiler
  macro shape (depth a power of two, stacked past the deepest macro the compiler offers; `area.py`).
- **Atlas** is 32x32 PEs: 2048 bf16, 4096 fp8 or 8192 fp4 (mxfp4) MACs per cycle.
- **Atlas dataflow** (`archs.FLOW`): `inner` keeps a B tile in the PEs (64 bf16, 128 fp8 or 256 fp4 k x 32 columns),
  streams A rows, and writes a 32-wide fp32 partial C row to the accumulator memory every pass (TMEM in C, smem in B);
  operand bytes fall with the output tile's rows. `outer` keeps a 32x32 C block in the PEs.
- **Utilization** = useful MACs / (MACs per cycle x simulated cycles).
- **smem conflicts (B, C):** a cycle model places Atlas (ping buffers), DMA (pong buffers), spills and Muon
  (through its crossbar) on macros at once. Its efficiencies scale Atlas's port and Muon's link in r2sim.
  Layout knob: `flat` (banks interleave low-order, like subbanks) or `hibank` (a bank is a high-order field;
  buffers spread over banks, staggered over subbanks).
- **Pass rule:** >= 95% on all 7 workloads.

## Workloads

| Workload | What runs |
|---|---|
| Attention | QK^T (Atlas) -> softmax (Muon) -> PV (Atlas), pipelined |
| 3 GEMMs | 1024³, 64x4096x4096, 256x256x8192 |
| Transpose | 512x512x1024 GEMM, while Muon transposes in smem (row read, column write) |
| Gather 4 B | same GEMM, while Muon gathers random words (scatter is identical in this model) |
| Gather 32 B | same GEMM, while Muon gathers random 32 B segments |

In the last three, Muon moves 50% of its ideal port bandwidth (`MUON_LOAD`).

## GEMM-only study

`archs.GEMM_ONLY`: B and C on the three GEMMs only, bf16, fp8 and fp4, with the output tile (tm, tn) and kc as knobs.
Capacity is that tile's working set (double-buffered A and B chunks, two partial tiles, output tiles, Muon scratch);
C's TMEM holds exactly two partial tiles. `gemm_study.py` prints the cheapest passing design per option, dtype and
tile, and the utilization of one memory design across element widths.

```shell
python3 sweep.py --options BC --dtypes bf16 fp8 fp4 --workloads square skinny kheavy --out out/sweep6_gemm.jsonl
python3 gemm_study.py out/sweep6_gemm.jsonl
```

## Results

Outer-product Atlas (`FLOW = "outer"`), all 7 workloads (`out/sweep5.jsonl`).

Cheapest design >= 95% on all 7 workloads:

| | A | B | C |
|---|---|---|---|
| bf16 | 428k µm² | **422k µm²** | 436k µm² |
| fp8 | none (best 93%) | 616k µm² | none (best 94.8%) |

- **Atlas port capped at 256 B/cycle (its operand demand), Atlas first in smem arbitration.**
- **bf16:** the three options are within 3%. B: 1x32x256b smem (32 macros), full crossbar, XOR swizzle, kc 128.
  C: 1x32x128b smem + 8 TMEM columns; it needs 32 columns for Muon's 4 B gathers (one macro access per word).
- **Ports (wire grids, `area.Xbar`):** area = N·M·W·s·p² per direction for a port of N inputs x M outputs x W bits,
  bit-sliced in s-bit slices (p = 0.1 µm); energy = a wire (N+M)·s·p long per bit (0.1 pJ/bit/mm).
  Muon: a full crossbar to every macro, sliced per 32-bit lane. Atlas and DMA: fixed column wiring, each slot
  selects one of the macros wired to it, sliced per macro. Crossbars: 30-50k µm² at bf16, 180k at fp8 B.
- **smem conflicts:** Atlas served first holds 97-100% on a 256 B/cycle port; Muon gets the leftover macro
  accesses. 4 B gathers cost one full macro access per word, so Muon's background work sets the column count.
- **fp8:** attention is limited by Muon. Softmax on 2 cores with 64 B/cycle ports can't keep up with 4096 MAC/cycle, so SRAM can't fix it.
- **Knob effects:**
  - No swizzle drops the transpose to 23-46%.
  - Radix 2 instead of a full crossbar drops attention to 71% and gather to 65% (B).
  - kc 64 drops attention to 85%.
- **Energy** (`energy.py`, SRAM accesses + port wires + leakage): bf16 winners 0.11-0.13 pJ/MAC (wires ~0.01);
  0.085-0.093 with twice as many shallower macros. Gathers cost ~1.6x a GEMM per MAC (a full-width access per 4 B word).
- Plots are written to `figs/` (not tracked): `pareto_min`, `pareto_workloads`, `pareto_workloads_util`, `energy_area`,
  `gemm_pareto`. All tables: `out/analysis5.txt`, `out/energy5.txt`.

## Caveats

- Crossbar and logic constants are rule-of-thumb placeholders (`params/logic.yaml`); Omega inter-stage wiring is not counted.
- Arbitration is first-come only (rotating in smemconf). HBM is ideal.
- TMEM uses the same 1R1W register-file macros as smem (no denser single-port SRAM yet).
- Pending: Muon slowdown vs alone, and an iso-capacity comparison.

## Files

| File | What it is |
|---|---|
| `params/` | logic constants (placeholders) |
| `area.py` | Area and energy model: the fitted memory-compiler catalogue (two-port register files: area, energy per access, leakage; coefficients only, the table is NDA), crossbars, logic |
| `fit_catalogue.py` | Fits the catalogue to the compiler's quick-reference PDF; prints coefficients, writes nothing |
| `muonxbar.py` | Muon crossbar conflict model |
| `smemconf.py` | smem conflict model of every requester at once (B, C) |
| `energy.py` | SRAM energy per MAC |
| `archs.py` | Design knobs, capacities, assumptions |
| `simconfig.py` | Writes the r2sim config |
| `runner.py` | Runs the kernel (`MEMARCH_KERNEL`, default `memarch-ws/r2-toolchain/examples/memarch`, a build of `kernels/memarch`) |
| `sweep.py` | The sweep; writes `out/sweep5_BC.jsonl` (A: `out/sweep2.jsonl`; merged: `out/sweep5.jsonl`) |
| `analyze.py` | Tables and Pareto plots |
| `gemm_study.py` | GEMM-only study: winners per tile, element-width comparison, `figs/gemm_pareto` |
| `kernels/memarch/` | The RISC-V kernel (`src/main.rs`: gemm, attn, muon modes) and its host runner (`host/run.py`); build it as an r2-toolchain example |

Commands: `python3 sweep.py --options BC --out out/sweep5_BC.jsonl --jobs 64`, merge with A, then
`python3 analyze.py out/sweep5.jsonl` and `python3 energy.py out/sweep5.jsonl`
