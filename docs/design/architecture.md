# Architecture

The profiler analyzes a selected kernel with fixed construction parameters,
specialization, and necessary input values. It does not treat an entire
`Op.forward` call as one kernel. TileOps operator names organize validation;
they do not select a model formula.

```text
Python builder and explicit inputs
                |
        IR path selection
        /                \
   middle TIR          high-level TIR
   + optional device   source-level evidence
        \                /
      semantic operations and execution structure
                |
      workload, accesses, dependencies, context
                |
      official TileSight costs and cache analysis
                |
      Timing + explicit DAG + finite/periodic regions
                |
      official scheduling and kernel latency
                |
        JSON / CSV / HTML / Perfetto
```

## Component ownership

| Component | Owns | Does not own |
|---|---|---|
| `contracts/` | Shared records, identity, encoding, pure validation | Compiler objects or GPU execution |
| `model/frontend/` | Builder preparation and structured IR capture | Report presentation |
| `model/semantics/`, `model/values/`, `model/work/` | Meaning, value relations, and counted workload | NCU collection |
| `model/graph/`, `model/queries/` | Dependency/region construction and fact queries | Kernel-name cost selection |
| `model/backends/tilesight/` | Official cost/cache/scheduling integration | A separate self-calibrated cost model |
| `report/` | Diagnoses and presentation of recorded results | Rebuilding the execution graph |
| Top-level `runtime/` | NCU collection, independent reports, and joint orchestration | Substituting measured duration for Phase cost |
| `tools/` | Fixed test inputs and reproducible execution | Product semantic rules |

The root package is `tilesight-for-tilelang`; `runtime/` publishes
`tilesight-tilelang-runtime` and requires the matching root version. The root
package does not depend on runtime. Offline reporting does not load TileLang,
TileSight, or GPU libraries through a model entry point.

## Model boundaries

The [two IR paths](analysis-paths.md) supply distinct evidence. Middle TIR is
captured before `LowerTileOp`, after relevant scheduling transformations.
Reliably associated device-IR fields can supplement execution context. High TIR
preserves source intent without claiming final device allocation or instruction
behavior. Both use structured nodes, not printed-TIR text parsing.

The adapter constructs explicit dependency graphs when needed to preserve
resolved buffer versions, asynchronous completion, and cross-iteration
relations. It calls official DAG and `model_native` interfaces; it does not use
the newer `Program -> analyze()` entry point. TileSight supplies cost, cache,
pipeline, and kernel-level analyses.

CTA residency is an estimate from available execution information and hardware
limits. In the supported H200 WGMMA path, a documented one-CTA-per-SM assumption
may apply; it is not a WGMMA hardware requirement. Exact register allocation and
compiler spill are not recovered by source analysis.

## Runtime and joint paths

NCU can produce an independent report. Joint analysis checks observation
identity and measurement scope, adopts eligible execution or memory facts, and
reruns the selected model path. Baseline prediction, original observations,
adoption decisions, and joint prediction remain separate. It never borrows the
other IR path's graph to claim success for the requested one.

See [runtime feedback](runtime-feedback.md). Reports consume resulting records
without calling the model again.
