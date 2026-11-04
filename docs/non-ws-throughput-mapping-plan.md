# Non-WS CUDA scalar throughput mapping

Status: implemented and validated, 2026-11-04.

## Scope

This change addresses only operations which already reached the detached
`ProgramTable` and failed in TileSight `analyze` with
`cuda throughput unsupported`.  It does not alter structure, workload counts,
P1, P2, dependencies, actors or region composition.

The frozen non-WS scan contains 37 such cases.  Auditing their ProgramTable
rows yields the following previously unmapped CUDA scalar compute dtypes:

| Compute dtype | Operation families observed | Rule |
| --- | --- | --- |
| `int8` | conditional/select, bool conversion | use int32 CUDA instruction throughput |
| `uint8` | bitwise, shift, comparison, conversion | use int32 CUDA instruction throughput |
| `int64` | conversion | use int32 CUDA throughput with two issue units per logical operation |

CUDA scalar integer values narrower than 32 bits live in registers and are
issued through the integer CUDA core instruction path.  They therefore use the
int32 capacity with one issue unit.  A 64-bit integer logical operation is
represented by two 32-bit issue units.  The same width rule also covers
`bool` and `int16` if they appear later; it is based on dtype width rather than
case or operation names.

BF16 remains covered by TileSight's existing public `bf16 -> fp16` fallback.
SFU and tensor throughput policies are unchanged.

## Contracts

1. Program binding preserves the original semantic operation and storage
   dtype, but records a public assumption whenever CUDA integer work uses the
   int32 capacity.
2. `ScalarWorkSpec.dtype` is normalized to `int32` only for throughput lookup.
3. `issue_equivalent_flops_per_op` is `ceil(integer_bits / 32)`; semantic FLOPs
   and operation counts are not rewritten.
4. The analysis options contain explicit dtype aliases for `bool`, `int8`,
   `uint8`, `int16` and `int64` to `int32`.  No arbitrary fallback is enabled.
5. Tests must cover narrow integer and int64 work, assumptions, and a complete
   `analyze_table` call.  The 37 affected catalog cases are rerun before the
   full non-WS failure ledger is regenerated.

## Review result

The rule is accepted because it is derived from CUDA integer issue width and
the actual detached rows, not from kernel names.  The int64 multiplier is
required before enabling the int64 alias; aliasing int64 at unit cost would be
an optimistic and unjustified shortcut.  Backend resource-ordering and
modeling-validation errors remain separate and are not hidden by this change.

## Validation result

The targeted rerun at
`/data/home/ang.gao/development/nonws-throughput-mapping-20261104-r1`
contains all 44 cases which previously raised `UnsupportedError`: 37 now
produce complete latency, while the remaining seven consistently report
`no feasible periodic resource ordering found`.  No case retains a CUDA
throughput-mapping failure.  Of the seven resource-ordering failures, three are
non-WS and four are WS.

For the 216 classified non-WS cases this raises complete latency coverage from
114 to 151.  The remaining 65 are 56 explicit pre-analyze requirements and nine
post-analyze backend failures; see `non-ws-gap-ledger.md`.
