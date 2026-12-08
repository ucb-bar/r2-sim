memarch
====================================

memarch finds the cheapest SM memory (SRAM macros, ports and logic) that keeps Atlas at >= 95% utilization while Muon runs beside it.

**Options.** B: operands in smem, partial sums in a 2-tile accumulator beside Atlas (`archs.B_ACC`). C: the same with the accumulator as a TMEM that Muon can also read. A (TMEM-fed) is in the code but no longer swept.

| B: accumulator beside Atlas | C: accumulator in TMEM |
|---|---|
| ![B](docs/memarch_B.svg) | ![C](docs/memarch_C.svg) |

*GEMM baseline (bf16 shown; fp8, fp4 and fp8/bf16 x fp4 fit the same macros): port widths in B/cycle.*

| Workload \ A x B | bf16 | fp8 | fp4 (mxfp4) | fp8 x fp4, bf16 x fp4 |
|---|---|---|---|---|
| GEMMs: 1024³, 64x4096x4096, 256x256x8192 | yes | yes | yes | yes |
| Attention + softmax, GEMM + Muon transpose / gathers | yes | yes | no | no |

*Workloads each sweep can run; a design passes at >= 95% on all of them.*

**Features**
- Compiler macros: area, energy and leakage from the fitted memory-compiler catalogue (`area.py`), depth from capacity, column count from bandwidth.
- Inner-product Atlas: B tile held in the PEs, A rows stream, a partial C row leaves every pass (`archs.FLOW`).
- Mixed element widths: A and B types set separately (`archs.operand_types`); a mixed matmul runs at the slower operand's rate.
- Output path: finished tiles stay in the accumulator and drain to HBM over a finite cluster bus (`SimPoint.cluster_bus`); DMA to smem and HBM is ideal.
- smem conflicts and ports: every requester placed on macros each cycle (`smemconf.py`); bit-sliced wire grids for every port (`area.Xbar`).

**Files**

| File | What it does |
|---|---|
| `archs.py` | Design knobs, capacities, bandwidth demands, the simulator config of a design (`GEMM_ONLY` picks the GEMM study) |
| `sweep.py` | Enumerates, prunes and simulates designs; writes `out/*.jsonl` |
| `analyze.py`, `energy.py`, `gemm_study.py` | Tables and Pareto plots (`figs/`, not tracked) |
| `kernels/gemm/` | The GEMM alone (`src/main.rs`): DMA ping-pong, inner-product passes, accumulator drain; same cycles as the full kernel |
| `kernels/memarch/` | The kernel the sweep runs (GEMM, attention, Muon modes) and its host runner; build it as an r2-toolchain example, point `MEMARCH_KERNEL` at the build |

```shell
cd experiments/memarch
python3 sweep.py --options BC --dtypes bf16 fp8 fp4 fp8xfp4 bf16xfp4 --workloads square skinny kheavy --out out/gemm.jsonl
python3 gemm_study.py out/gemm.jsonl
```
