memarch
====================================

memarch finds the cheapest SM memory (SRAM macros, ports and logic) that keeps Atlas at >= 95% utilization while Muon runs beside it.

**Options.** B: one smem holds operands and partial sums. C: operands in smem, partial sums in a TMEM beside Atlas. A (TMEM-fed) is in the code but no longer swept.

| Workload \ dtype | bf16 (2048 MAC/cycle) | fp8 (4096) | fp4, mxfp4 (8192) |
|---|---|---|---|
| GEMMs: 1024³, 64x4096x4096, 256x256x8192 | yes | yes | yes |
| Attention + softmax, GEMM + Muon transpose / gathers | yes | yes | no |

*Workloads each sweep can run; a design passes at >= 95% on all of them.*

**Features**
- Compiler macros: area, energy and leakage from the fitted memory-compiler catalogue (`area.py`), depth from capacity, column count from bandwidth.
- Inner-product Atlas: B tile held in the PEs, A rows stream, a partial C row leaves every pass (`archs.FLOW`).
- smem conflicts: every requester (Atlas, DMA, partial sums, Muon through its crossbar) placed on macros each cycle (`smemconf.py`).
- Ports: bit-sliced wire grids for the Muon crossbar and the Atlas, DMA and TMEM wiring (`area.Xbar`).
- Utilization from r2sim running the RISC-V kernel (`kernels/memarch`); energy per MAC from SRAM accesses, wires and leakage (`energy.py`).

**Files**

| File | What it does |
|---|---|
| `archs.py` | Design knobs, capacities, bandwidth demands, the simulator config of a design (`GEMM_ONLY` picks the GEMM study) |
| `sweep.py` | Enumerates, prunes and simulates designs; writes `out/*.jsonl` |
| `analyze.py`, `energy.py`, `gemm_study.py` | Tables and Pareto plots (`figs/`, not tracked) |
| `kernels/memarch/` | The kernel (`src/main.rs`) and its host runner; build it as an r2-toolchain example, point `MEMARCH_KERNEL` at the build |

```shell
cd experiments/memarch
python3 sweep.py --options BC --dtypes bf16 fp8 fp4 --workloads square skinny kheavy --out out/sweep6_gemm.jsonl
python3 gemm_study.py out/sweep6_gemm.jsonl
```
