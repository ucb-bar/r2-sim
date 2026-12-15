memarch
====================================

memarch finds the cheapest SM memory (SRAM macros, ports and wiring) that keeps Atlas at >= 95% utilization on ML kernels while Muon works beside it, simulating every macro cycle by cycle in r2sim.

**Designs.** Atlas is an inner-product 32x32 PE array with 128 x 128 output tiles; operands live in smem, partial sums in an accumulator beside Atlas. B: Muon cannot reach the accumulator (an epilogue first copies the fp32 tile to smem). C: the accumulator is a TMEM Muon reads directly. Formats: `bf16`, `fp8`, `fp4` (mxfp4), `fp8xfp4`, `bf16xfp4` (A x B).

| Kernel | Atlas | Muon | `sweep.py` |
|---|---|---|---|
| GEMM | 1024³, 64x4096x4096, 256x256x8192 | none | (default) |
| GELU, requant | the GEMMs | elementwise / row-wise mx per tile, output to HBM | `--epi gelu`, `--epi requant` |
| transpose | the GEMMs | C^T into smem, 8x8 blocks transposed in its lanes | `--epi transpose --epi-dst smem --tblk 8` |
| proj + QK^T | K = X W, then S = Q K^T | requantizes and transposes K into smem | `--workloads projqk --tblk 8 --cluster-bus 128` |
| MoE gather | none | row gathers and scatters in smem | `results.py gather` |

*Each design point passes when Atlas reaches >= 95% on every workload of the kernel.*

**Features**
- Per-macro SRAM timing: a memory's `macros` key in r2sim (`crates/sim-core/src/sim/macros.rs`) splits it into banks x subbanks of 1R1W macros with an optional XOR swizzle; Atlas has priority, Muon lanes conflict.
- Muon lane patterns: the `opaque_lanes` task (`crates/sim-core/kernels.yaml`) sets the lane pitch, the lane word and random gathers / scatters of words or rows.
- Compiler macros: area, energy and leakage per macro from the fitted memory-compiler catalogue (`area.py`, `fit_catalogue.py`); capacity sets the depth, bandwidth the column count.
- Energy: SRAM and port-wire pJ per MAC from each kernel's traffic and the simulated utilization (`energy.py`).
- One kernel image: `kernels/gemm` runs every kernel above by mode, with double-buffered DMA, accumulator slots and Muon tasks.

**Files**

| File | What it does |
|---|---|
| `archs.py` | Design knobs, capacities, macros, area, traffic, the simulator config and kernel parameters of a design |
| `sweep.py` | Enumerates B and C, prunes by buildability and analytic bound, simulates the rest: `out/*.jsonl` |
| `results.py` | Tables of a sweep, the utilization and energy frontiers, the final chips, the gather study: `results/*.json` |
| `kernels/gemm/` | The kernel (`src/main.rs`) and its runner (`host/run.py`) |
| `simconfig.py`, `runner.py` | r2sim configuration of a design point, and one run |

```shell
cargo build --release -p r2sim                     # from the repository root
cd experiments/memarch/kernels/gemm && r2-build --config ../../configs/base/device.yaml && cd ../..
python3 sweep.py --options C --epi gelu --out out/hbm128_gelu_C.jsonl
python3 results.py table out/hbm128_gelu_C.jsonl
python3 results.py final
```
