# Semantic interpretation

The profiler traverses structured TIR statements and expressions. Printed TIR
is a debugging artifact, not reparsed source. Normalization removes syntactic
differences while preserving workload and dependency relationships.

| Category | Examples | Used for |
|---|---|---|
| Structure | Blocks, loops, branches, thread domains, annotations | Regions and participating instances |
| Operations | Tensor/pointwise arithmetic, reduction, copy, atomic, synchronization | Semantic effects and work |
| Values | Constants, parameters, definitions, updates, expressions | Shapes, bounds, counts, masks |
| Accesses | Buffers, scope, indices, offsets, ranges, read/write effects | Memory demand and dependencies |
| Context | Grid, threads, shared allocation, target | Residency and launch composition |

Rules describe supported call semantics, not kernel families. New operators
reuse existing rules when their operations and structures fit the contracts.
Unknown calls are not treated as zero work.

## Values and workload

Address expressions are distinguished from values that affect work quantity.
Known shape/configuration expressions are evaluated directly. Values controlling
loop counts or relevant branches must resolve from static facts or explicit
`input_values`. The case suite stores deterministic input recipes. Variable
names are not evidence of role.

Loops preserve execution context and iteration relationships. Thread-role
partitions differ from mutually exclusive data-dependent branches. A thread
partition must not be serialized as two ordinary branches, nor may mutually
exclusive workloads simply be added together.

## Dependencies and Phases

Dependency analysis uses read/write relationships, buffer versions, loop-carried
state, synchronization, asynchronous submission/completion, and finite buffer
capacity. Edges can cross iterations. Source statement order is not automatically
completion order for asynchronous operations.

Phase construction groups or splits work according to supported operation and
structural rules, execution scope, and synchronization boundaries. Tile operations
and Phases need not be one-to-one. Operation/region provenance allows attribution
back to the analyzed program.

The adapter supplies explicit DAG constraints when its resolved relationships
need more detail than upstream frontend inference. It does not infer scheduling
from kernel names.

## Extension discipline

Add rules with positive examples, unsupported-signature checks, quantity checks,
and dependency tests. Preserve representative GEMM, GQA, GELU, and Sum results
when changing common logic. An unsupported configuration is not a reason to
erase its work or synchronization.
