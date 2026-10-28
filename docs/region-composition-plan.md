# P3 region partitioning and composition

Status: P3-A implemented, independently reviewed and scanned, 2026-10-28.
P3-B is not implemented. This is the
current P3 plan, replacing the earlier combined boundary-composition plan and
its prohibition on new Pipeline regions. The
[separate-solvers decision](pipeline-dependency-solvers-design.md) remains:
reuse upstream products and pure utilities, not P2 dependency inference.

## Baseline and ownership

The reviewed product `8300704` completed a frozen 273-case P2 scan: 237 scopes,
zero registered P2 unresolved diagnostic cases, 21 unchanged entrance/build
failures and 36 cases with deferred WS. See
[acceptance results](protocol-participation-normalization-plan.md).
This is not complete semantic coverage or P3/Program integration.

P2 selects explicit Pipelined loops first and innermost temporal Serial loops
outside them second. P3 preserves those results and processes the enclosing tree.

```text
structure / branch selection -> workload product (separate binding input)
                            -> P1 -> P2
                                      |
                                      v
                     P3-A: identify and partition regions
                                      |
                                      v
                     P3-B: analyze segments and compose regions
                                      |
                                      v
                      work/event binding -> Program -> analyze
```

Workload analysis precedes P1 in the staged workflow. Dependency inference uses
operation/access facts, not workload totals. Binding later joins existing work
by source/instance identity and applies each weight once. Reports are detached
views, not parser inputs.

## Part A: identify and partition regions

Input: `PipelineAnalysis`, including its exact P1 execution tree, P2 scope
bindings, outside instances and inactive/deferred ownership. Do not invoke a
raw IR visitor, old dependency parser, new branch selection or dependency search.

Perform structural organization before segment partitioning:

- First organize the containment hierarchy bottom-up from P2-owned loops through
  every enclosing temporal loop to the outermost loop/root. A nested P2 loop is
  not a root-chain item merely because its internal analysis is complete.
- Then partition the root sequence using its immediate outermost-loop items as
  boundaries, and apply the same structural partitioning within each retained
  loop body. This is a hierarchy pass followed by a partition pass, not early
  segment construction during discovery of P2 scopes. Neither step solves
  dependencies or flattens repeated execution.

The resulting rules are:

1. Replace each complete P2-selected loop with an atomic `AnalyzedLoopRef`.
   The reference includes its original loop/domain and P2 body result; never
   wrap it in a second LoopRegion for the same axis. Header instances retain
   their original entry placement, once relative to the parent invocation.
   Only the reference owns the body instances; do not enter that body again.
2. Keep remaining temporal loops as outer serial `LoopRegion` nodes and
   recursively partition their bodies. Do not expand or cap16 these loops.
3. In each ordered sequence, group maximal eligible loop-free operations into
   `SegmentRegion` candidates. An analyzed loop, outer loop, deferred WS or
   unsupported structural boundary ends a segment. Flatten transparent sequence
   wrappers only when scope/evaluation placement remains intact. Never join
   operations across a loop or across its iterations.
4. Preserve statement groups, expression operands, predicates and participant
   groups inside segments. Loop-free does not mean totally ordered: unordered
   operands and parallel thread groups must not be sequenced by visitation.
   Upstream-selected branches keep their choices; retained alternatives keep
   their existing semantics rather than undergoing another default choice.
   A participant/guard/element/scope container that contains a loop is retained
   as a `group` RegionNode with its upstream kind, child roles and local
   evaluation placement. Partition within each child separately. Never turn
   alternative or participant arms containing loops into a sequential list.
5. Assign each input instance one execution owner or inactive/deferred status.
   P2 bodies must not get a second execution owner. Keep header/local operations
   at their upstream evaluation site, outside the every-round body where
   appropriate. Missing placement is a local producer gap, not permission to
   move or drop an operation.

A segment is a candidate for a single-execution backend Pipeline and has no
iteration axis. Partitioning does not establish inter-region independence or
asynchronous completion.

A loop-free region with no registered operation instances stays an `empty`
structural node and produces no SegmentInput. Its source, roles and context are
retained; inherited findings still apply. This is not a proof that unresolved
source semantics have no effect. Empty children inside a nonempty segment remain
in its grouped body. Predicate evaluations and explicit synchronization with
registered instances remain eligible regardless of memory-access count. Loops,
deferred regions and inactive boundaries are never collapsed by this rule.

```text
source / P1                         P3-A layout
prepare                            Segment S0
for j in Serial(M):                Loop(j, M)
    a; b                               Segment S1 [a, b]
    for k in Pipelined(N): ...          AnalyzedLoopRef L0 -> P2
    c; d                               Segment S2 [c, d]
finish                             Segment S3
```

Keep this repetition tree: S1/S2 execute M times, S0/S3 once. Multiple sibling
analyzed loops remain separate ordered items. No-P2-loop kernels still receive
segments. WS stays marked/deferred; no internal conversion occurs in this part.

In this example the root chain is `S0 -> Loop(j, M) -> S3`. Only the body of
`Loop(j, M)` has the chain `S1 -> AnalyzedLoopRef L0 -> S2`. L0 must not replace
its enclosing Loop in the root chain. All enclosing loops are retained when
there are multiple nesting levels; each body's segment ownership remains local
to that level. Part B processes these structured items recursively.

Part A report: tree, segment membership, P2 references, loop domains, ownership,
outer parameters, participant/expression groups, split reasons and local gaps.
Dependency solving, work binding, Program emission and latency remain `not_run`.

## Part B: segment analysis and recursive composition

Input: immutable Part A layout and its referenced upstream facts. Do not
repartition, call P2 inference, or re-extract source structure.

1. Use an independent forward segment solver for expression values, RAW/WAR/WAW,
   issuer launch order and explicit synchronization. Track the entire segment,
   including nonadjacent dependencies. Index state by storage/view and issuer
   rather than an unconditional all-pairs matrix. Segment edges have distance
   zero; outer coordinates remain parameters, not synthetic loop axes.
2. Export local relations and boundary effects: incoming reads, modeled overwrite
   coverage, visible writes, outstanding reads, issuer frontiers and pending
   protocol effects. A boundary is not merely the first and last operation.
3. Compose children bottom-up. Resolve enclosing-chain requirements using child
   summaries without reopening their solvers. Outer Loops preserve serial
   repetition and their domains; no new periodic II or inter-iteration overlap
   search is performed for them.
4. Report source constraints separately from backend serial projection. Loop
   exit or Sequence order is not proof that a source wait occurred.

P2's single-round frontiers are not whole-loop boundaries. P3 may reduce produced
effects over their finite loop domain; it must not redo P2 recurrence analysis.
When an exact external requirement/region is unavailable, keep domain-qualified
possible effects with an assumption. Do not subtract all writes from all reads
or substitute a representative iteration for whole-loop effects. Zero-trip
bodies have no executed effects; headers retain their own placement. A count
that may be zero cannot unconditionally kill prior state.

Conservative handling follows the reviewed rule: supply an applicable, explicitly
scoped modeling assumption, then use the normal interpretation path. Supported
operations do not lose support merely because membership is approximate.
Decisions retain purpose, endpoints/direction and evidence; no assumption changes
actual arrival counts, allocation or workload. Handled assumptions and unresolved
obligations remain separate; no global admission gate.

The [async inventory](p3-async-pattern-inventory.md) specifies protocol patterns.
P3 interprets its own segment protocols. Across an atomic P2 loop, consume an
explicit produced transfer/requirement; missing transfers remain local gaps,
not grounds for re-parsing the loop. Queue mechanism, issuer, barrier element/
generation and read-only/full waits stay distinct. A data edge, loop exit or
Sequence cannot discharge pending source effects without the matching protocol.
Probe observed patterns incrementally; broad async/WS support does not block A.

Part B report: segment events/relations, compound boundaries, inter-item
requirements, modeled serialization, assumptions, pending protocols and gaps.
Preserve all Part A ownership and source references.

## Contracts, files and public stages

Proposed local signatures, not TileSight APIs:

```python
partition_regions(pipeline_analysis: PipelineAnalysis) -> RegionLayout
analyze_segment(segment: SegmentInput) -> SegmentResult
compose_regions(layout: RegionLayout) -> CompositionResult
```

| Product | Main fields |
| --- | --- |
| RegionLayout | input identity, root tree, segments, P2 references, ownership, diagnostics |
| RegionNode | identity, sequence/group/outer_loop/analyzed_loop/segment/empty/deferred/inactive kind, upstream kind, child roles, domain/reference, local evaluation placement |
| SegmentInput | identity, loop-free grouped body, instance/semantic facts, outer coordinate environment |
| SegmentResult | local event relations, boundary effects, assumptions, unresolved requirements |
| CompositionResult | layout reference, segment results, recursive summaries, inter-item relations, diagnostics |

```text
semantics/scheduling_plan/composition/
    contracts.py          # immutable layout and analysis products
    layout.py             # A: partitioning and ownership
    segment_analysis.py   # B: independent single-execution inference
    segment_state.py      # B: local memory/issuer/protocol state
    boundaries.py         # reduction of produced facts
    compose.py            # B: bottom-up composition
    policy.py             # P3-specific approximation decisions
    reporting.py          # both stage reports
    __init__.py
```

Introduce Part B files only when implementing B. No shared P2/P3 semantic engine
or parallel legacy route. Pure expression/geometry utilities, immutable facts,
mechanical deduplication and rendering may be reused.

Part A exposes `stop_after="region-layout"` in the API, CLI, example runner and
catalog workers. `region-composition` remains a proposed Part B selector.
JSON and Markdown/HTML reports preserve containment, domains, grouping, unique
instance ownership and inherited findings. Catalog CSV and ledger summaries
separate completed layouts, deferred regions and entry/capture failures.
Neither stage claims backend latency. A stage-only run does not invoke workload
binding, the legacy dependency parser or the backend model path.

```sh
python examples/run.py all --stop-after region-layout --output-dir reports/layout
python -m tools.tileops_cases.run model --case abs-regcopy-bf16-67108864 \
  --stop-after region-layout --output reports/layout-abs
python -m tools.tileops_cases.background start --stop-after region-layout \
  --pipeline-inner-loop-mode cap16 --jobs 4 --output reports/layout-scan
```

Use a fresh output directory for each background scan. The scan records source
hashes and pinned catalog/backend revisions; `status --output <directory>`
reports progress. A completed layout does not clear upstream interpretation
findings or convert deferred WS into supported Pipeline analysis.

## Backend binding boundary

P2 loops retain their real domains and Pipeline results. A P3 segment may emit
`Loop(trip_count=1, body=Pipeline(...))`, subject to a native pinned-backend
contract test. Its solver has no synthetic loop axis. Outer loops remain serial
Loops, with Sequence preserving child order. Since Pipeline cannot contain a
nested Loop, analyzed children remain outside segment-local Pipelines. Preserve
inter-item requirements and their serial projection rather than inventing
unsupported cross-Pipeline dependency endpoints.

Setup/cleanup remain in their original external Sequence positions. Emitted
Pipeline loops use `prologue=None`, `epilogue=None`; no name-based or reachability
based relocation. Work/event/resource binding and Program/analyze/model/joint
wiring are separately reviewed after A/B. Do not multiply work twice or resize
buffers when binding existing expansion weights.

## Implementation checkpoints

1. Discuss and independently review this two-part plan.
2. Implement A contracts, layout, ownership and public report wiring. Review code.
   Test sibling loops, nested outer loops, no-loop kernels, headers, zero-trip
   bodies, participant/operand groups and explicit WS retention.
3. Run the four primary examples plus pipelined GEMM, then elementwise smoke and
   a frozen full catalog scan at `region-layout`. Check complete/disjoint
   ownership and unchanged P2 identities. Summarize gaps before B; no scan-time
   hotfixes. Deferred WS reports are not new WS support.
4. Refine/review B from those reports; implement independent segment inference,
   boundary reduction and composition. Review code; repeat examples, smoke and
   frozen catalog at `region-composition`.
5. Separately review pinned backend single-trip behavior and implement work,
   event/resource binding and Program/analyze integration. Occupancy refinement,
   full WS integration and TopK optimization remain separate milestones.

## P3-A validation checkpoint

The frozen validation used base `3d38b6f` with the reviewed P3-A overlay. The
342 Python files in the local workspace and remote validation checkout had the
same aggregate SHA-256 manifest digest:
`a8b8b966fdda802fae01e6c74e18ef5a08f0546cd32903d1016350140aad4395`.
Pinned TileOps and TileSight revisions were unchanged from the P2 baseline.

| Check | Result |
| --- | --- |
| Native structural, workload, participant, P2 and P3-A regressions | 633 passed; pytest 88.86 s |
| GEMM, GQA, GELU, Sum and pipelined GEMM | Model estimates and source coverage unchanged; five layout reports generated and audited |
| AbsFwdOp catalog smoke | Completed with layout report |
| Fixed catalog scan | 273 cases; 858.15 s scan time, 867.53 s worker wall time |
| Layout completed without deferred regions | 216 cases |
| Layout completed with deferred regions | 36 cases; deferred semantics remain explicit |
| Entrance/capture failures | 6 build and 15 capture failures; exact case set and failure stages unchanged |
| Report failures / new P3-A diagnostics | 0 / 0 |
| Produced layout inventory | 484 segments, 237 P2 loop references, 31 retained outer loops |
| Instance ownership | All 13,191 instances assigned exactly once |
| P2 scope/endpoint identity and scan projection differences | 0 |

Independent reviews covered the plan, implementation, public report wiring and
acceptance checks. The read-only audit checked every completed layout, source
containment (including absence of loop hoisting), segment parents, headers,
ownership, upstream P2 identities, JSON/Markdown/HTML outputs, fixed inputs and
source immutability. No product code was changed during the frozen scan.

The layout reports retain 167 inherited P1 finding records; layout completion
does not resolve those findings. The 36 deferred cases and the 21 entrance
failures are not claims of full semantic coverage. P3-B segment relations,
Program emission and latency remain `not_run` in these stage-only reports.

Full artifacts remain at
`/data/home/ang.gao/development/region-layout-20261028-r2` on `tileops-jp`:
`audit.json`, `frozen-source-hashes.json`, `acceptance-state.json`,
`examples-check/`, `elementwise/`, and `scan/coverage.{json,csv,md}` with per-case
reports. The next checkpoint is review of P3-B using this layout inventory.

### Empty-region refinement

A subsequent spot check found 42 zero-instance segments in 16 catalog cases:
35 empty participant `else` arms and seven empty guarded `else` arms. They are
now retained as `empty` structure nodes rather than Pipeline candidates.
Nonempty predicate and synchronization segments are unchanged.

The refinement passed independent plan/code review and 26 native targeted tests.
All 16 affected cases were rerun (60.61 s), producing 94 nonempty segments and
42 empty regions. Their 1,946 instance owners, 85 P2 loop references, nonempty
segment contents, source placement and P2 summaries matched the prior run.
The four primary examples and pipelined GEMM also reproduced their stage layouts.
No new layout diagnostics or report failures occurred. The full 273-case scan
above was not repeated for this local refinement; the affected-case comparison
accounts for all 42 removed candidates from that scan.

Comparison ignores only the serialization order of the set-valued
`protected_variables` field, retaining every member. Segment identities may be
renumbered; contents and execution placement are compared instead of numeric
labels. Full results and frozen source hashes are retained at
`/data/home/ang.gao/development/region-empty-20261028-r1` on `tileops-jp`.
