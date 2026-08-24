# tilesight-for-tilelang

`tilesight-for-tilelang` converts a specialized TileLang TIRX `PrimFunc` into a
versioned, readable `KernelPlan`, then invokes the matching TileSight analytical
model. The first supported vertical slice is a single GEMM with TileLang
copy/fill prologue and epilogue operations.

The architecture and data contracts are documented in
[`docs/adapter-design-cn.md`](docs/adapter-design-cn.md).
The audit of the paper's FA3 Table 4 and the archived public FA wrapper is in
[`docs/table4-fa3-audit-cn.md`](docs/table4-fa3-audit-cn.md).
The current TileSight GEMM input contract and the H100 inference mismatch are
summarized in
[`docs/tilesight-gemm-inference-gap-cn.md`](docs/tilesight-gemm-inference-gap-cn.md).

## Current support

- TileLang v0.1.12 semantic TIRX produced by `kernel.get_tir(...)`;
- full-tree IR census;
- registry-driven launch, buffer, loop, annotation, fill, copy and GEMM
  decoding;
- global `(M, N, K)`, thread-block tile, software-pipeline stage and warp tile
  recovery;
- target-aware TileLang GEMM instruction selection (`wmma`, `wgmma`, or
  `utcmma_cta1`) behind a version-sensitive compatibility boundary;
- automatic TileSight GEMM model selection;
- JSON-serializable `KernelPlan`, coverage, diagnostics and `ProfileOutcome`;
- optional real-GPU benchmarking in the example runner.

Unknown top-level TileLang operations are preserved as opaque operations. In
strict mode they prevent a `complete` profiling result.

## Dependencies

TileLang and TileSight are source/runtime dependencies and are intentionally
not vendored into this repository. The validated baselines are:

- TileLang v0.1.12;
- DeepStack branch `ae`, TileSight snapshot under `src/tilesight`.

Make both packages importable, along with this repository's `src` directory.
For example on PowerShell:

```powershell
$env:PYTHONPATH = "C:\tlprobe;C:\path\to\DeepStack\src\tilesight;C:\path\to\tilesight-for-tilelang\src"
python -m unittest discover -s tests -v
```

On Linux:

```bash
export PYTHONPATH=/path/to/tilelang/python/site:/path/to/DeepStack/src/tilesight:$PWD/src
python -m unittest discover -s tests -v
```

TileSight's published snapshot imports the wider DeepStack analysis dependency
set from its package `__init__`; use the dependency versions in DeepStack's
`requirements.txt` when setting up a fresh environment.

## Run the official-style GEMM

The runner performs `get_tir → census → decode → KernelPlan → TileSight GEMM
model → ProfileOutcome`:

```bash
python examples/profile_official_gemm.py \
  --tilesight-arch h200 \
  --target-arch sm_90a \
  --output artifacts/gemm-h200.json
```

Add `--benchmark` on a CUDA host to compile the same TileLang kernel, check its
result against PyTorch and record CUPTI kernel-activity latency:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
PATH=/path/to/conda/env/bin:$PATH \
python examples/profile_official_gemm.py \
  --tilesight-arch h200 \
  --target-arch sm_90a \
  --benchmark \
  --benchmark-backend cupti \
  --output artifacts/gemm-h200.json
```

The current `h200` name selects TileSight's `H200_SXM` profile because the
published snapshot has no separate H200 NVL class. The outcome records that
profile name, so an NVL/SXM calibration mismatch cannot be hidden.

## Validated GEMM result

The 1024×1024×1024 FP16 GEMM vertical slice was validated on an NVIDIA H200
NVL and then cross-checked on an NVIDIA H100 PCIe with TileLang 0.1.12:

| Field | Result |
| --- | --- |
| Decode coverage | 6/6 components, semantic complete |
| Lowering family | `wgmma` |
| TileSight warp shape | `32×128×32` |
| PyTorch correctness | pass |
| TileSight prediction | 6.871 µs |
| CUPTI kernel activity | 14.155 µs mean, 0.021 µs stddev (5 trials) |
| CUDA event cross-check | 17.146 µs |
| Relative error against CUPTI mean | -51.46% |

The matching `H100_PCIE` microbenchmark profile was additionally scanned over
five GEMM shapes. TileSight predicted 7.298–74.434 µs while CUPTI measured
14.675–118.965 µs (43.47% MAPE). NCU reports a physical 256-thread block and a
register-limited one CTA/SM, whereas semantic TIR records 128 logical threads
and the current TileSight resource model returns `tiles_per_sm=3`. This shows
that the adapter needs a post-lowering physical-execution enrichment in
addition to its semantic `KernelPlan`; it is not sufficient to change the H200
architecture profile.

For this small kernel, the CUDA event interval is 20.83% higher than CUPTI.
Events can include a device-timeline gap while the host prepares TMA descriptors
and enqueues the kernel; CUPTI activity measures the kernel itself and is the
primary comparison against TileSight. The remaining latency gap is recorded
rather than calibrated away. The available
TileSight profile is H200 SXM while the measured device is H200 NVL, and the
remaining difference may include TileLang warp-specialized producer overhead.
See [`docs/gemm-validation-cn.md`](docs/gemm-validation-cn.md) for the exact
environment, command and interpretation.

## Known upstream boundaries

- H200 code generation requires `sm_90a`; `sm_90` rejects TileLang's WGMMA
  register-allocation instructions.
- `CUDA_VISIBLE_DEVICES` follows CUDA runtime ordering unless
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set. Always verify the selected GPU before
  comparing a hardware profile.
- The DeepStack snapshot's `A100` class lacks the newer
  `get_tensor_core_minimum_ptx` method required by the pipeline-wave model, so
  A100 profiling currently returns an explicit unsupported outcome.
- TileLang 0.1.12 can crash while destroying an FFI object after a standalone
  WGMMA semantic query. The example runner flushes its completed report and
  uses a narrowly scoped safe-exit workaround; the adapter library does not
  alter process shutdown.
