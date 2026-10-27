# P3 serial region composition

## Scope

P3 replaces the outer-program portion of the former dependency pass. It consumes
the P1 execution structure and its associated P2 analysis through one
`PipelineAnalysis` input. It does not reparse TIR, rerun branch selection, expand
external serial loops, or rediscover Pipeline dependencies. The governing
backend contract is documented in `pipeline-composition-design.md`.

The first checkpoint produces a detached composition report. Program emission
and timing remain a subsequent integration checkpoint: a semantic endpoint is
not necessarily one backend tile operation, and workload scaling must not be
inferred from endpoint count.

## Files and interfaces

Keep the implementation in `semantics/scheduling_plan/composition/`:

| File | Responsibility |
| --- | --- |
| `contracts.py` | Immutable composition nodes, Pipeline references, source ownership and local findings |
| `compose.py` | `compose_regions(pipeline_analysis)`; one recursive traversal of P1 target nodes |
| `reporting.py` | Detached structure, ownership, deferred regions and assumption reporting |

The output retains the input identity and the exact input analysis object.
Pipeline references resolve to P2 scopes, not copied or reconstructed relations.
Each active operation instance has one structural owner; inactive and deferred
instances remain explicitly accounted for. Operation groups preserve expression
structure and conditional-value facts without inventing a serial order between
operands.

Every node carries its own local instance group independently of its children.
This applies to sequence, selected-group and loop nodes as well as operation
leaves. Retain the owning construct and P1 occurrence; do not drop local groups
or infer evaluation order from the instance tuple. A later emitter must respect
that ownership when assigning evaluation position and repetition.

## Mapping rules

| P1 product | P3 representation | Later backend projection |
| --- | --- | --- |
| Ordered sequence or Pipeline segments | Ordered child regions | `Sequence` |
| External temporal serial loop | Loop with preserved minimum, extent and context | Ordinary `Loop` |
| Identified Pipeline loop | Reference to its P2 scope and effective domain | `Loop(body=Pipeline(...))` |
| Operation / binding / expression group | Instance group with source and condition references | Bound tile operations; no implicit operand schedule |
| Element domain | Retained operation-domain metadata | Operation work domain, not an additional temporal loop |
| Selected group | Selected active child structure | No new branch decision |
| Resolved non-WS participant group outside a Pipeline | Participation domains and parallel alternatives retained together | Explicit projection pending; never flatten into serial Sequence |
| Unresolved participant or guarded group outside a Pipeline | Local deferred composition with original alternatives | No arbitrary serialization or second default-arm choice |
| Deferred WS or unknown structure | Explicit deferred node | Not silently emitted as complete execution |
| Excluded or zero-trip region | Empty execution with source accounting | No executed operations |

Stop structural recursion at a Pipeline reference. P2 already owns its internal
instances, relative iteration constraints and approximations. Multiple Pipelines
remain separate ordered regions. External loops retain symbolic headers until
an explicitly shared context supplies a concrete backend count. Missing context
is a local finding; P3 does not enumerate CTAs or run the source kernel.

`participant_group` alone does not imply failed participation analysis. Preserve
its resolved domain when available and distinguish pending backend projection
from missing source interpretation. Recognized WS remains a deferred P1 node;
P3 does not attempt another WS detector.

No edges are inferred between serial regions. Source setup and cleanup remain
ordinary Sequence children, with Pipeline-loop `prologue=None` and
`epilogue=None`. TileSight handles Pipeline fill/drain. P3 does not use operation
names or dependency reachability to relocate surrounding statements.

## Workload and assumptions

Preserve source operation IDs, exact instance bindings, aggregation references
and rational cost weights for the later cost binder. P1's representative count
must not be multiplied into work again. External temporal repetition belongs to
Loop; element repetition belongs to operation work. Allocations, buffer shapes
and access geometry never scale with representative cost weights.

Propagate P1 conditional decisions and P2 distance assumptions. Read-source union
does not mean both alternatives necessarily execute with full arithmetic cost.
The cost binder must make and report its own branch-cost policy before emission.
This checkpoint does not silently choose one or double-count both.

## Review and acceptance

1. Finish and audit the frozen P1/P2 scan; record remaining findings without
   further parser repairs.
2. Independently review this plan before P3 implementation.
3. Implement composition contracts, traversal, report and public stop-after
   wiring without switching the default model route.
4. Test ordered multiple Pipelines, nested external serial loops, zero/one
   trips, element-domain accounting, inactive alternatives, deferred WS,
   symbolic headers, local operations on non-leaf nodes, resolved parallel
   participants and exact P1/P2 object/identity preservation. Assert that
   no source parser or dependency analysis is invoked again.
5. Run the four primary examples as stage-report checks, an ordinary Pipeline
   example, and then the fixed catalog. Independently review code and report
   consistency. Keep source diagnostics, composition findings and unexecuted
   downstream stages separate.
6. Use the resulting composition/workload interface for the next Program and
   `analyze()` integration checkpoint. Do not equate composition completion with
   end-to-end latency acceptance.
