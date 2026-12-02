# Five end-to-end examples

These self-contained kernels exercise the current S1-S7 frontend, NCU capture
and joint prediction. Installing TileOps is not required. Fixed input shapes,
compiler options and capture settings are centralized in `cases.json`.

| Name | Source | Fixed workload |
| --- | --- | --- |
| `gemm` | [Explicit WS GEMM](kernels/gemm.py) | FP16, M=N=K=8192, tile 128x128x64, 3 stages, 256 threads |
| `gemm_pipelined` | [Compiler WS GEMM](kernels/gemm_pipelined.py) | FP16, M=N=K=8192, tile 128x128x64, 3 stages; compiler-generated warp specialization |
| `gqa` | [GQA](kernels/gqa.py) | FP16, B=1, S=8192, 16 Q heads, 4 KV heads, D=64, noncausal, 384 threads |
| `gelu` | [GELU](kernels/gelu.py) | 67,108,864 BF16 elements, 128 threads, 16 elements/thread |
| `sum` | [Sum](kernels/sum.py) | 8192x8192 FP16 row reduction, block_m=2, 128 threads |

## Setup

Install the [project](../README.md#install) and prepare the pinned
[event backend](../integrations/tilesight/README.md). Set
`TILESIGHT_EVENT_SOURCE_ROOT` to that clean backend checkout. Model analysis
requires TileLang/TVM; GPU measurement additionally requires PyTorch, a compatible
CUDA toolkit, NCU and GPU performance-counter access.

Run commands below from the repository root, using a new output directory each
time. Explicitly select `--model-route frontend`: the runner's default remains
`legacy`. The frontend enables NVCC cost inference by default; see
[compiler cost inference](../docs/compiler-cost-inference.md) for its API controls
and assumptions.

## Model only

```bash
python examples/run.py all --mode model --model-route frontend \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --output-dir reports/examples-model
```

Replace `all` with one name from the table for a directed run. Model mode does
not execute a GPU kernel. The event backend uses the same detached Program and
cost model as joint analysis.

## NCU and joint prediction

```bash
python examples/run.py all --mode all --model-route frontend \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --device-uuid GPU-REPLACE-ME --ncu /path/to/ncu --ncu-chip gh100 \
  --timeout 300 --output-dir reports/examples-three-path
```

The runner processes the five examples sequentially. For each example it captures
NCU, produces a pure-model report, then reuses the model's closed Program for
joint prediction. `--timeout` bounds NCU collection; the separate S4 deadline
controls frontend fallback. Neither option is a whole-process timeout.

Capture settings in `cases.json` specify five warmups, application replay, no
NCU clock control and no cache control. The default `joint` metric profile
collects the measurements consumed by joint analysis and latency comparison.
The tool does not change GPU clocks or permissions. Unspecified input values
follow the driver's zero initialization; these are performance fixtures, not
numerical-correctness tests.

To reuse a compatible observation for one example without a new GPU capture:

```bash
python examples/run.py gemm --mode joint --model-route frontend \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --observation reports/examples-three-path/gemm/capture/ncu/observation.json \
  --output-dir reports/examples-replay
```

`--mode capture` collects NCU only. `--mode joint` requires an existing observation
and one named example. Input and launch association checks still apply.

## Results and artifacts

See the [current example results](../README.md#examples) for measured and predicted
latencies, source revision and measurement environment. Do not substitute a
similarly named TileOps catalog entry: shapes and tile configurations can differ.

| Per-example location | Contents |
| --- | --- |
| `capture/ncu/observation.json` | Measured metrics, provenance, replay count and capture status |
| `capture/` | Prepared execution request, generated source and raw NCU artifacts |
| `model/report.json`, `model/report.html` | Pure-model estimate, pass results and cost assumptions |
| `joint/report.json`, `joint/report.html` | Joint estimate, association and adopted measured facts |
| `joint/joint-comparison.csv` | Baseline, measured and joint quantities |
| `model/operations.csv`, `joint/operations.csv` | Detached operation cost records |
| `model/event-timelines.json`, `joint/event-timelines.json` | Event schedules when produced by the backend |

The runner prints one status record per completed stage. Inspect report status
and joint association before using an estimate. Measured duration is used for
comparison, not fitted into the prediction.
