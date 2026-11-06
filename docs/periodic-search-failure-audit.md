# Periodic resource-order failure audit

2026-11-06. This is read-only diagnosis of all 12 remaining periodic analyze
failures, including a fresh BatchNorm replay. Production options, dependencies,
resource costs, actors and window offsets are unchanged. The original analyze
call is allowed to fail; a separate candidate check is never returned to it as
a substitute result.

Inputs: frozen Program tables from
`/data/home/ang.gao/tmp/logical-priority-r2-full-scan`.
Backend: `75428c41b7a1127497151a3db4316a1223d342cf`.
Outputs: `/data/home/ang.gao/tmp/periodic-search-r2-audit`.
[Replay script](validation/audit_periodic_search.py),
[12-case evidence](validation/periodic-search-r2-audit.json),
[Shared Expert candidate isolation](validation/shared-expert-resource-candidates.json).

## Results

Every case reproduces the default analyze error and has a separately validated
feasible resource ordering for the failed region. Complete signed dependencies,
token constraints, costs and resource exclusion are retained in that check.
This establishes search incompleteness for these inputs, not globally optimal
scheduling, full-kernel latency recovery, or correctness of every frontend
semantic approximation.

| Case | Failed region | Phases | Resource stage exhausted | Failed candidates / combinations |
| --- | --- | ---: | --- | ---: |
| BatchNorm train | P3 single-execution segment, Loop(1) | 27 | CUDA | 52 |
| DeltaNet decode raw | P3 single-execution segment, Loop(1) | 91 | CUDA | 120 |
| Gated DeltaNet decode raw | P3 single-execution segment, Loop(1) | 91 | CUDA | 120 |
| MoE align count | P3 single-execution segment, Loop(1) | 32 | CUDA | 47 |
| DeltaNet decode native | WS main loop, 8 iterations | 227 | CUDA | 120 |
| GLA decode native | WS main loop, 8 iterations | 179 | CUDA | 120 |
| W4A16 decode | WS main loop, 16 iterations | 119 | CUDA | 120 |
| W4A16 dense | WS main loop, 128 iterations | 518 | CUDA | 120 |
| Attention backward KV4 | WS main loop, 128 iterations | 42 | Tensor Core | 29 |
| Attention backward KV16 | WS main loop, 128 iterations | 42 | Tensor Core | 29 |
| Shared Expert dense down | P3 single-execution segment after WS, Loop(1) | 148 | SMEM | 6,336 combinations |
| Shared Expert dense gate-up | P3 single-execution segment after WS, Loop(1) | 148 | SMEM | 6,336 combinations |

All rejected candidates at the exhausted stage report a positive zero-distance
cycle. Increasing II cannot resolve such a same-iteration cycle.

## Three concrete manifestations

### Actor grouping exposes a non-topological phase order

BatchNorm, raw DeltaNet/Gated DeltaNet, MoE and Attention backward contain
dependencies between actors. The public Program represents operations grouped
by actor; the adapter emits that structure and the backend flattens actors into
a phase list. A resource candidate based on that list can reverse a dependency:

| Case | Existing dependency path | First candidate adds |
| --- | --- | --- |
| BatchNorm | `op28 -> op30 -> op31 -> op32` | CUDA `op32 -> op28` |
| DeltaNet raw | `op27 -> op28 -> op29 -> op30 -> op106 -> op109` | CUDA `op109 -> op27` |
| Gated DeltaNet raw | `op32 -> op33 -> op34 -> op35 -> op111 -> op114` | CUDA `op114 -> op32` |
| MoE align count | `op214 -> op215 -> op226 -> op227` | CUDA `op227 -> op214` |
| Attention backward (both) | `op8 -> op18 -> op19 -> op29 -> op31 -> op33` | Tensor `op33 -> op8` |

Attention backward passes CUDA and successive memory resource stages, leaving
one feasible partial state before Tensor Core ordering. All 29 Tensor candidates
then fail. These are explicit graph constraints, not absent actor-subdomain
information. Removing actors or the dependency edges is not the remedy.

### Non-topological enumeration also occurs inside one actor

Native DeltaNet/GLA and both W4A16 cases have a conflicting path entirely inside
the same `[128,256)` thread actor. Example W4A16 decode: the existing path runs
`op23 -> ... -> op113 -> op10 -> op14`, while the first resource candidate adds
`op14 -> op23`. The operation inventory orders `op14` before `op23` even before
backend actor flattening. The interface supplies explicit dependencies and no
actor sequence; that inventory order is not a semantic execution-order promise.

Thus actor-subdomain support alone would not fix all cases. The backend's limited
templates (inventory order, reverse, duration/service sorting, rotations and
adjacent swaps) omit a legal topology even for one actor. A candidate built from
the actual dependencies passes complete feasibility validation in all four.

### Shared Expert exhausts SMEM candidates in its serial tail

Both Shared Expert cases preserve 64 partial states before the SMEM stage.
The 99 SMEM candidates generate 64 x 99 = 6,336 combinations, all rejected.
The first candidate inserts `op446 -> op439`, opposite to the explicit
`op439 -> op446` dependency between two transfer events in thread subdomains
`[129,160)` and `[128,129)`.

A second isolated check evaluates each of those 99 SMEM orders against just
the base dependencies and its SMEM constraints: all 99 fail. The feasible
topology-derived SMEM order is absent from the default candidate list. Therefore
the failure is not attributable to earlier beam pruning. The complete alternative
multi-resource ordering also passes. This failed region is the P3 tail with
one execution, not the WS main loop.

## Disposition

All 12 are retained under TS-01 in
[TileSight backend open questions](tilesight-backend-open-questions.md), for
discussion with the authors. Distinguish lack of a feasible candidate from a
proof that the graph is infeasible. No production search tuning or model changes
were made, and these 12 cases remain without production latency.

The independent question of source-to-Program dependency correctness is recorded
as [frontend FE-01](frontend-open-questions.md#fe-01-semantic-correctness-of-dependencies-submitted-to-analyze).
It is deferred for later validation. Feasibility of the submitted graph does not
prove completeness or accuracy of its kernel dependencies.
