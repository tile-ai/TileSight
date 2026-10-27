# Dependency analysis aligned with Program consumption

Current P3 ownership and implementation checkpoints are defined in
[P3 recursive boundary composition](region-composition-plan.md). The status and
earlier design/checkpoint records below are historical; P2 no longer exports a
public whole-loop boundary product. P3 builds summaries from existing products.

Status: P1 scope identification and internal serial-instance planning implemented;
plan and code independently reviewed, native tests and catalog validation completed.
P2/P3 remain planned.
Date: 2026-10-26.
Implementation baseline: `d983938`. This design supersedes further expansion of
the monolithic staged dependency pass and the unimplemented branch/WAW plan.
The initial P1 slice retains unsupported transformations explicitly. It does not
yet emit Program or replace the existing full-model path.

The post-scan decisions below supersede the initial leaf-loop selection and
internal-loop deferral rules. They are a design update, not a claim that the
production converter has been implemented.

## Post-scan decisions: Pipeline scope and inner serial loops

P1/P2/P3 replace the dependency pass only. The existing structure/selection
result remains the input to both workload analysis and this dependency path;
workload does not acquire a new dependency on P1. Select explicit Pipelined
scopes rather than mechanically selecting the deepest syntax loop. Element
domains and internal serial loops do not by themselves invalidate such a scope.
WS remains identified and deferred in the current milestone.

Use one recursive serial-region interpretation and result contract. P3 emits
ordinary serial loops outside Pipeline as Program Loop regions. Inside Pipeline,
the same result requires a representation conversion, because the pinned
TileSight Pipeline accepts operations but not nested Loop regions.

The converter will expose one option:

```text
CLI:    --pipeline-inner-loop-mode {full,cap16}
Python: pipeline_inner_loop_mode="cap16"
Default: cap16
```

| Mode | Internal serial loop with N iterations |
| --- | --- |
| full | Preserve all N iterations as explicit operation instances, with no compression |
| cap16 | For N <= 16, identical to full; otherwise retain 16 representative units with cost scale N/16 |

The cap is on repeated body units, not operation nodes. A body with M operations
requires up to 16*M operation instances in cap16 mode. For homogeneous per-round
costs, scale latency, resource service duration and intra-round time offsets
together; preserve serial total cost and accumulated resource service. Prologue
and epilogue are excluded from the multiplier. Keep the outer Pipeline coordinate
symbolic. Representative indices are not actual source iteration coordinates:
addresses, barrier generations and dependencies must be interpreted from the
original region before projection, not from a fictitious 16-trip source loop.
Workload is bound once from the existing workload result, without multiplying
an already aggregated total again.

Temporal cost scaling must not enlarge physical storage. Preserve buffer
allocation identity, shape, dtype, strides, slot count, alias/ring groups and
launch residency across both modes. Expanded operation identities do not imply
new physical allocations; logical data versions are not new buffers. Likewise,
do not enlarge TileAccess shape/footprint or GEMM dimensions to manufacture the
scaling factor: that could change cache behavior, capacity or operation semantics.
Resolve the original per-round costs/traffic first, then scale the temporal
costs and cumulative activity under the homogeneous-repeat assumption. Actual
source-level simultaneous allocations remain part of the original storage model.

The pinned Program path checks declared SMEM/TMEM bytes against per-SM capacity
divided by residency. capacity_policy=error rejects over-capacity declarations;
report returns an unsupported diagnostic. Neither mode models spill latency or
new spill traffic. Register/fragment allocation capacity is not covered by this
check; unsized declarations cannot be checked. An isolated Program probe confirms
that multiplying traffic and explicit timing by four while retaining a 64 KiB
shared buffer leaves declared storage unchanged; enlarging that declaration to
256 KiB triggers the H100 profile's 228 KiB limit. This is a model-contract test,
not a hardware execution or a guarantee about register spilling in real kernels.

Record requested mode, original trip count, representative count, scale,
whether approximation was applied, source-region identity and any projection
limitations in reports and analysis identity. Do not silently change full to
cap16 if full is expensive. Zero-trip bodies emit no body operations; unresolved
trip counts, nonuniform per-round costs, nested serial-loop budgeting and
iteration-specific synchronization require explicit conversion rules before
claiming support. No uniform latency error bound is asserted.

The option is available at the execution-structure stop in the product API,
CLI, examples and catalog runner. It controls P1 instance planning only. Explicit
use at another stop or at the default full-model entry is rejected until P2/P3
conversion is integrated. The default full-model behavior has not changed.
An isolated timing probe, `serial-cap16-probe-20261026/probe.py`, remains outside
the product repository. The probe uses synthetic explicit timing and fixed
resource orders; it validates cost compression and Program consumption, not
automatic semantic or barrier projection for real kernels.

## Objective

### P1 follow-up implementation plan (independently reviewed)

1. Keep the immutable selected source operation inventory. Add a separate target
   operation-instance table and Pipeline-scope table. Repeated target instances
   reference the same source operation, context, issuer and physical buffers.
   Source-to-target mappings become one-to-many; excluded or zero-trip sources
   remain recorded even when there is no executed target instance.
2. Identify explicit tl_pipelined_num_stages loops before normalizing their body,
   including stage zero (pipeline intent without positive buffering depth).
   Keep the outer coordinate symbolic. Mark genuine nested Pipeline scopes as
   a local unsupported conversion; do not reinterpret them as serial silently.
   Record all identified scopes, including deferred WS contents, with distinct
   eligible/deferred status. No dependency analysis or Program emission runs.
3. Carry Parallel/vectorized and existing serial_element loops as element-domain
   wrappers over their operations; do not expand them or compute workload. Keep
   thread partitions as participation groups, not sequential alternative arms.
   Preserve conditional alternatives as guarded groups with explicit pending
   projection diagnostics; this slice does not choose slot branches again.
4. For serial loops inside an ordinary Pipeline, resolve min/extent using already
   captured expressions and exact enclosing serial bindings only. Full creates N
   ordered body instances. Cap16 creates min(N,16), recording an exact rational
   N/min(N,16) cost weight. In full or N<=16, store actual iteration bindings. In
   compressed loops, store representative identity and original symbolic domain,
   never a fake concrete iteration binding. Actual expression/access projection
   is a later consumer of these explicit bindings, not string substitution.
5. Nested serial conversions recurse. The cap is per serial loop, not a global
   operation-count cap. Weights multiply; only exact bindings may resolve a child
   header. If a child count depends on a compressed ancestor, retain that region
   and report the missing nonuniform conversion. Preserve serial loops outside
   Pipeline unchanged. A zero-trip loop has no executed body instances; all
   selected source facts remain in the inventory; sources already excluded by
   selection remain in its exclusion records. No unknown value becomes zero or one.
6. Keep source-operation records and target instances distinct in JSON/Markdown.
   Report mode, source loop, original min/extent, actual versus representative
   coordinates, scaling weights, Pipeline owner, element/participant domains,
   effective deferred state and any missing conversion. P1 scales no Timing,
   FLOPs, traffic, buffer shape, slots, allocation or residency itself.
7. Expose the mode consistently for the execution-structure stop only: API,
   installed CLI, examples, catalog worker and background scan. Include the mode
   in report and scan identity. Reject an explicitly supplied mode for other
   stops/default model until their converter is integrated (no silently ignored
   option). Unspecified P1 mode defaults to cap16; existing default model behavior
   and structure/workload/dependency stops are unchanged.
8. Review and test: real nested-serial GEMV; FP8 GEMM with element domains; exact
   nonzero starts, N=0/1/16/17/32, fractional weights, source conservation,
   unchanged selected inputs and buffers; nested exact-bound child counts;
   compressed-dependent child counts diagnosed; original symbolic addresses and
   outer loop coordinate preserved; thread groups not serialized; WS deferred;
   option propagation to isolated workers. Run primary examples and full model
   comparison, Abs, then the frozen full P1 scan. Independently review code and
   reports. Record scan findings without further fixes until design discussion.

Build the structure and constraints consumed by the pinned TileSight Program API.
Each pass produces an immutable result and an independently readable diagnostic
report. Implement and debug one pass at a time. Do not use the old number of
unprojected candidate edges as a completion target.

The existing structure, selected scenarios, scoped expression queries, issuer
facts and operation/access inventory remain authoritative inputs. Workload is a
separate consumer; dependency inference never consumes workload totals.

## Backend boundary

Pinned TileSight: `75428c41b7a1127497151a3db4316a1223d342cf`.
`analyze(program, arch, options=..., context=...)` recursively lowers regions.
Sequence children complete serially; a serial Loop repeats its body. Only a
Loop whose direct body is Pipeline creates a periodic scheduling problem.
Pipeline actors contain operations, not nested loops. Explicit Pipeline
dependencies must reference operations of that Pipeline.

Consequently, ordinary region sequencing already supplies completion order.
Do not construct operation-pair constraints across serial regions just to
reproduce that order. Conversely, serial order is a model choice, not evidence
that the compiler emitted a CTA barrier. Preserve this distinction in reports.

## Three passes

```text
SelectedStructureResult + existing operation/access/issuer facts
    |
    v
P1 normalize_execution_structure
    ExecutionStructure + structure-plan report
    |
    v
P2 analyze_pipeline_scopes
    PipelineAnalysis + pipeline-analysis report
    |
    v
P3 compose_program_regions
    ProgramPlan + region-composition report
    |
    v
Official Program emission + existing cost/runtime binding -> analyze
```

Reports are projections of results, not intermediate inputs. Every result holds
its input identity so later stages cannot combine artifacts from different runs.
New dependency passes receive only their declared predecessor products; they do
not restart traversal of original TIR or invoke the old dependency visitor.

### P1: execution structure normalization

Input: selected structure and its operation/access/issuer identities.
Output: a target-oriented recursive tree, with operation references rather than
copies of operation semantics. Executable node kinds are Sequence, SerialLoop,
PipelineLoop and Operation. Incomplete regions have an explicit DeferredRegion
record containing their original structure reference and reason.

Responsibilities:

- Preserve sequence, loop coordinates, trip expressions, operation ownership,
  participants, explicit synchronization sites and source-to-target mappings.
- Preserve loop prologue/body/epilogue ownership: prologue and epilogue execute
  once per invocation of that loop, while body repeats. An inner loop's invocation
  itself repeats with its serial parent. Do not move initialization outside its
  owning outer iteration while normalizing the tree.
- Consume existing branch decisions. Do not make another contradictory choice.
- Remove remaining structural branch nodes only by a documented transformation:
  resolved selection, an already selected scenario, or an equivalent periodic
  operation representation/explicit bounded expansion. A slot choice depending
  on a loop coordinate must retain its iteration-dependent meaning. Never select
  its first arm for every iteration or concatenate mutually exclusive arms.
- Thread partitions become operation issuer/participation facts; they do not
  become a false serial order between independent roles. If they cannot be
  represented in the chosen target scope, retain a local deferred region.
- Distinguish element loops aggregated into an existing tile operation from
  temporal loops. Do not multiply work or aggregate operations anew in this pass.
- Identify leaf temporal loops eligible for Pipeline analysis. Existing pipeline
  intent and source structure determine the choice; not every innermost loop is
  pipelined. Outer loops remain serial. Unsupported nested pipeline intent is
  recorded explicitly, never silently converted to a different schedule.
- Preserve numerical expression selections and conditional operand effects as
  operation facts. They are not structural branches to discard.

WS conversion is a later P1 milestone. Until implemented, retain a WS deferred
region with all roles, source operations and barrier facts. Do not pass its
branches through ordinary serial normalization. The later conversion produces
one PipelineLoop with actors and shared loop coordinates, subject to the agreed
one-loop-per-role and matching-trip boundary.

P1 performs no dependency inference, cost calculation or scheduling.

### P2: analysis within each PipelineLoop

The current implementation checkpoints and the reviewed forward-state algorithm
are specified in [Pipeline analysis implementation plan](pipeline-analysis-implementation-plan.md).

Input: ExecutionStructure and the referenced immutable operation/access facts.
Output: one PipelinePlan and one boundary summary per selected PipelineLoop.

Analyze the direct operations of that scope, with their loop coordinate symbolic:

- operand data relations and applicable actor issue order;
- explicit synchronization and completion events;
- same-round and relative-round dependencies;
- carried state, buffer-slot lifetime and reuse constraints;
- operation/actor/buffer bindings required by the public Pipeline contract.

Loop-internal address and phase expressions are not replaced by one concrete
iteration. Reuse scoped expression and address services; do not recreate a
global search over every historical writer. Relationships must name operation
occurrences and loop identities, not printed variable names.

Resource requirements remain operation semantics at this point. Physical service
times, bandwidths and hardware timing are bound by the existing cost path. This
pass does not invent hardware resources or derive occupancy.

The boundary summary exposes incoming data/state, possible reads and writes,
outgoing updates and preserved entry values, plus completion/open-async state.
An optional or partial write is not a full overwrite. Summaries are not simply
the first and last operation in the list. No global inter-region pair matching
is performed here. WS handoff inference is added only after P1 WS conversion;
existing validated algorithms may be reused behind this contract.

### P3: recursive region composition

Input: ExecutionStructure plus the PipelineAnalysis for exactly that structure.
Output: ProgramPlan preserving the region tree, Pipeline bindings and region
input/output bindings, with local diagnostics.

Treat each analyzed PipelineLoop as a region with its boundary summary. Ordinary
operations and serial regions receive small summaries using the same access
facts; P3 must not reopen a Pipeline body.

- Sequence: compose boundary state in order. Record the region order once, not
  a Cartesian product of operation edges.
- SerialLoop: propagate entry/exit state and repeat semantics. Do not solve a
  second periodic scheduling problem for its outer iterations. Unknown trip
  counts or context-dependent effects remain explicit rather than guessed.
- Data bindings: preserve incoming versions, partial updates and may-writes.
  A relationship already satisfied by serial region completion needs no extra
  Pipeline dependency.
- Synchronization: associate source waits/completion requirements with the
  relevant region boundaries. Do not label structural completion as an observed
  barrier, nor discard an unresolved async lifetime.
- Execution environment: carry launch, actor, storage and operation bindings to
  emission. Do not globally schedule shared resources across serial regions.

The boundary state may remain symbolic. A serial loop's state transfer still
exists even though its iterations do not require periodic dependency search.
No edge crossing two independent Pipelines is injected into either Pipeline.

## Core contracts and functions

Use one package, `semantics/scheduling_plan/`, with `contracts.py`,
`execution_structure.py`, `pipeline_analysis.py`, `region_composition.py` and
`reporting.py`. These names describe ownership; they are not compatibility layers
around the old visitor.

| Contract | Core contents |
| --- | --- |
| ExecutionNode | Stable node ID, kind, ordered children/loop sections, source occurrences, operation references, loop/issuer facts, normalization decisions |
| ExecutionStructure | Root, operation inventory reference, source mapping, deferred regions, diagnostics, input identity |
| PipelinePlan | Scope and axis ID, operation/actor/buffer bindings, same/relative-round events, carries, slot constraints, boundary summary |
| RegionBoundary | Incoming requirements, reads/writes, outgoing/preserved state, activation/iteration qualifiers, completion facts |
| PipelineAnalysis | ExecutionStructure identity, per-scope plans, diagnostics |
| ProgramPlan | Region tree, bound Pipeline plans, region data bindings, execution environment references, diagnostics |
| PassDiagnostic | Stage, code, affected source/node/operation, explanation, missing fact or deliberate assumption, downstream impact |

Public functions:

```python
normalize_execution_structure(selected_structure) -> ExecutionStructure
analyze_pipeline_scopes(execution_structure) -> PipelineAnalysis
compose_program_regions(execution_structure, pipeline_analysis) -> ProgramPlan
```

Boundary details and concrete fields receive milestone-specific review before
implementation. Do not prebuild a generalized graph engine for anticipated cases.

## Reports and staged entry points

Each pass must emit JSON and readable Markdown/HTML through the existing report
bundle before the next pass is implemented. Proposed stops are
`execution-structure`, `pipeline-analysis`, and `region-composition`, exposed
consistently by the API, examples runner and catalog runner.

Every report includes execution status, input/version identity, elapsed time,
the stage's resulting structure/facts, transformation assumptions, inherited
diagnostics kept separate from new diagnostics, and explicit downstream-not-run
status. An implementation exception is not a semantic limitation. Missing local
semantics remain visible without erasing successfully interpreted siblings.

Specific report content:

1. P1: original-to-target tree mapping; selected/retained/deferred choices; every
   operation's scope and issuer; serial versus Pipeline loop decisions; WS status.
2. P2: each analyzed loop's operations, actor order, same/relative-round relations,
   synchronization, slots, entry/exit summary and unresolved facts. No schedule
   or latency is claimed before TileSight runs.
3. P3: final region tree, region-level boundary bindings, structural completion
   order, remaining async requirements and Program-emission readiness.

Do not recreate the old "every candidate must become an edge" metric. Reports
must explain concrete results and limitations. Catalog runs validate that the
stage executes and its reports preserve those results; complete numerical
coverage is not a prerequisite for completing every implementation milestone.

## Implementation and retirement order

1. Review this architecture; then review the concrete P1 normalization rules.
2. Implement P1 contracts, entry wiring and report. Run focused native tests,
   four primary examples, an elementwise case and the frozen full catalog at P1.
   Review code and findings, commit. Discuss scan findings before extra fixes.
3. Implement P2 ordinary-loop analysis and report using P1 only; repeat the same
   review/test/scan/commit discipline. WS remains explicitly deferred.
4. Implement P3 serial composition and report; validate that sequence completion
   replaces redundant cross-region edges. Repeat independent review and scans.
5. Add P1 WS normalization and P2 barrier handoff behind the same contracts,
   with GEMM/GQA native regressions and independent review.
6. Connect Program emission and existing model/runtime/joint/report paths. Check
   actual emitted region trees, Pipeline membership, operation attribution and
   four-example latency/timelines. Do not equate a stage report with end-to-end
   success.
7. Retire the old staged dependency entry/visitor and report schema, and replace
   the old default translator's dependency decisions as the new Program path
   takes ownership. Keep one authoritative production path. Reuse tested pure
   expression/geometry utilities where justified; remove obsolete candidate
   gates and tests that only preserve their behavior. Preserve real semantic
   regression tests by moving them to the appropriate new pass.

During staged development the unchanged default latency path remains available;
it is not an automatic fallback or a second oracle defining the new semantics.
No old/new inference result merging is allowed. Existing snapshots remain
historical evidence, not requirements to reproduce old diagnostic counts.

## Independent architecture review

The three-pass architecture passed review on 2026-10-26. The reviewer checked
the pinned Program lowering boundary against upstream source. This approval is
for responsibilities and contracts, not for an unimplemented normalization.

Before coding P1, its bounded rule specification must resolve four items:

1. Element loops: retain their execution domains with the operation reference.
   If no valid tile aggregation exists yet, preserve the affected region as
   deferred; never silently erase the loop or substitute SerialLoop and change
   workload accounting.
2. Pipeline selection: enumerate the actual middle-IR annotations/structural
   facts used for classification and preserve prologue/body/epilogue ownership.
3. Coordinate-dependent branches: specify the first supported equivalent
   transformation and any explicit expansion bound. Unsupported transforms
   remain local deferred regions; no generalized branch solver is required.
4. Operation mapping: specify identity and multiplicity for retained, rewritten
   or expanded operations so subsequent workload/timing binding counts each
   declared execution exactly once.

These are P1 implementation review items; they do not reopen P2/P3 design or
authorize continuing the superseded WAW candidate expansion.

## P1 initial implementation rules

The first slice establishes a lossless, diagnosable structural boundary, not a
new branch/aggregation solver. It consumes SelectedStructureResult exclusively.

- Assign target node IDs from normalized occurrence paths. Operation IDs use
  source path, occurrence and expression path. Each selected operation appears
  exactly once in the ownership table, including inactive and deferred regions.
  Several expression sites in one statement are a single operation node's
  inventory, not a fabricated serial order between expression operands.
- Structural wrappers preserve source mappings and flatten to Sequence without
  inventing operation order between branch arms. Inactive subtrees are excluded
  from execution and remain in the ownership table with an explicit reason.
- Already selected branches are consumed as selected; retained condition groups
  become local DeferredRegion records. This slice performs no period expansion
  (expansion budget is zero), so loop/slot branches are never flattened or picked
  again. Their original subtree and all coordinate/issuer facts remain readable.
- Thread partitions outside known WS regions are also deferred until a supported
  target role representation is specified; never concatenate their arms.
- Compiler-marked WS regions are recognized first, before descending into their
  role branches. Preserve roles, participants, operations and explicit sync
  inventory. Partition-plus-role-barrier structures without a compiler marker
  are identified as WS candidates and deferred with a distinct reason. No WS
  conversion or dependency analysis runs.
- A temporal loop with a positive constant `tl_pipelined_num_stages` annotation
  is a PipelineLoop only if its normalized body has no nested temporal loop or
  deferred region. A temporal loop without that annotation is SerialLoop.
  Stage zero is serial. Negative/unresolved stage metadata and nested pipeline bodies are deferred.
  Preserve loop minimum, extent and identity; do not assume a zero start or a
  known trip count. Header gaps remain local diagnostics, not guessed values.
- Element loops already represented by one tile intrinsic remain part of that
  operation's declared semantics. An explicit element-loop subtree requiring
  aggregation is initially deferred as `element_aggregation_pending`; preserve
  its execution domains and full operation inventory. Do not misclassify it as
  temporal repetition. Full aggregation is a subsequent reviewed P1 rule, if
  needed by the scan; it is not implemented by multiplying workload here.
- Original temporal structure is preserved. No new prologue/epilogue extraction
  is attempted: operations preceding/following an inner loop stay in their
  owning Sequence, so initialization still repeats with its original parent.
- Unknown-context/unsupported structures are deferred locally. Unknown operation
  semantics remain operation records with a diagnostic; P1 does not run the
  workload or dependency classifier to decide whether structural capture worked.

P1 result identity is run-local and retains the exact selected input object;
reports include the input selection artifact and the existing capture identity.
Later pass products must bind to that identity. Reports contain the executable
tree, retained deferred subtrees, all operation owners/issuers/domains, source
mapping and local versus inherited issues. Execution completion and availability
for Program emission are distinct. A WS-only example may complete this pass with
an explicit deferred WS result; it is not a new latency success or regression.

Acceptance tests cover source/operation conservation, unchanged selected input,
simple serial and annotated loops, nested-loop rejection localized to its region,
retained coordinate/thread branches, empty/inactive scopes, compiler WS detection,
element-domain retention and report detachment. Native examples precede an Abs
smoke and the catalog scan. Full model outputs are compared separately because
the default translator is unchanged. Scan findings are recorded, not patched
without discussing the next normalization rule.

## P1 implementation checkpoint

The initial rules and code passed independent review. P1 is exposed as
`--stop-after execution-structure`; the default latency path remains unchanged.
The implementation creates only contracts, execution_structure, reporting and
the package entry. P2/P3 placeholder modules have not been created.

Review corrected one ownership issue: children of a deferred Pipeline remain
inspectable but their effective operation/source disposition is also deferred.
Operation conservation covers selected.operation_sites; sources excluded by the
selection pass are reported separately, not reconstructed as executed operations.
Physical thread/CTA axes remain context wrappers. Existing loop classification
is consumed as-is; this milestone does not newly classify all scalar serial loops.

See [P1 validation](execution-structure-validation.md) for native tests, example
checks, the frozen scan location and remaining transformation boundaries.


## P1 internal-loop validation ? 2026-10-26

This milestone implements structure and instance planning, not dependency
projection, cost compression in the backend, or Program emission. The existing
full-model path is unchanged. The code snapshot is frozen under
`/data/home/ang.gao/development/p1-inner-20261026-r2/repo`; scan artifacts are in
`full-p1` and the source/instance audit is in `audit.json` beside that checkout.
The scan records hashes for 144 code/catalog files and the pinned dependencies.

| Catalog result | Previous P1 | Revised P1 |
| --- | ---: | ---: |
| Completed P1, no diagnostics | 4 | 185 |
| Completed P1, with diagnostics | 248 | 67 |
| Entry/capture did not complete | 21 | 21 |
| Report generation failures | 0 | 0 |

All 252 previously completed case IDs remain completed; no new entry failures
were introduced. Scan elapsed time was 839.96 seconds (847.83 seconds including
the background wrapper). These counts concern P1 only, not end-to-end latency.

Validation comprised:

- 50 native tests across P1, public CLI, examples, background scans and structure
  entry; the final P1/background subset passed 25 tests.
- All five example entries produced P1 reports, including the four primary
  examples. Abs completed the catalog smoke test.
- GEMM, pipelined GEMM, GQA, GELU and Sum retained exactly the previous model
  estimates and source-coverage results, compared as JSON values.
- All 252 P1 reports were checked for source identity, selected-inventory
  conservation, target identity, owner membership, exact/representative
  coordinates, rational weight products, downstream stage stops and artifacts.
  Source fact comparison normalized only the ordering of protected-variable sets.
- 11,685 source operation records were preserved; 12,703 target instances were
  emitted. The source facts and frozen code hashes remained unchanged.
- GEMV M=1 and M=2 produced seven exact internal-loop expansion plans. The NSA
  top-k case produced a genuine cap16 plan: 64 serial rounds represented by 16
  units. The source expressions and physical buffer descriptions were retained.
  Synthetic native tests additionally cover full mode, N=0/16/17, nonzero starts,
  nested weights and child headers dependent on exact/compressed ancestors.

Remaining diagnostic classes (case counts overlap):

| Diagnostic | Cases | Current boundary |
| --- | ---: | --- |
| guarded_projection_pending | 31 | Coordinate-dependent alternatives remain visible for P2 projection |
| ws_conversion_deferred | 27 | Compiler-marked WS is identified, not converted |
| ws_candidate_conversion_deferred | 9 | Barrier-bearing participant structures are retained for WS work |
| symbolic_loop_header | 8 | Original symbolic outer-loop bounds are retained; concrete Program binding is pending |

No `element_aggregation_pending`, `pipeline_body_not_normalized` or internal
serial-header conversion failures occurred in this scan. The 33 annotated
Pipeline scopes comprise 31 identified ordinary scopes and two deferred scopes.
The remaining diagnostics were recorded without extending the implementation
scope or applying post-scan fixes. Workload and dependency passes still consume
the selected source structure independently; P1 does not replace workload input.


## P1 follow-up: contiguous Pipeline iteration segments (plan)

Scope: transform coordinate guards that select contiguous ranges of one explicit
ordinary Pipeline into sequential Pipeline segments. Do not add a loop-state
resolver. Structure/selection remain the source of expression and range facts;
WS conversion, runtime-state gaps, P2/P3 and the default latency path stay frozen.

### Current-stage ordering

The agreed semantic order is:

1. Group iterations into contiguous intervals using already-resolved conditions
   on the original Pipeline coordinate.
2. Within those groups, identify cyclic/multiversion buffer access structures
   from storage/view identity, access regions and their coordinate expressions.
   Reuse structure-owned expression attribution; do not introduce another
   loop-state resolver. A segmentation boundary is not a buffer-lifetime boundary.

Modulo/alternating branches remain available to the second step; they are not
reordered into consecutive runs of their individual arms. Buffer identification
does not itself establish data readiness, slot-release order or barrier handoff;
those remain dependency-analysis responsibilities. Original loop identity,
coordinates and physical buffers must survive both steps, including cross-segment
state. Existing full/cap16 inner-serial instance planning is separate from this
semantic grouping and does not determine a buffer's reuse period.

The least-common-multiple alternative is a research draft in
[Open questions](#open-questions), not part of the implementation commitment for
this stage. This paragraph defined the original implementation scope; implementation and
acceptance results are recorded in the milestone below.

### Planned implementation boundaries

1. Introduce `pipeline_segments.py` beside the existing serial-instance helper.
   Inspect captured ExecutionConditionFact values inside one ordinary Pipeline.
   Simplify using captured ranges; do not query definitions, simulate values or
   specialize the Pipeline coordinate. Initially support integer affine comparisons
   against constant thresholds and Boolean combinations (including singleton
   equality/complement ranges). Leave modulo/alternating, unresolved, mixed-thread
   or other-coordinate predicates outside interval grouping; retain their guarded
   structure and access facts for subsequent analysis.
2. Collect all supported cut points across the body, using a common partition
   rather than splitting each branch independently. Do not descend into WS or
   another Pipeline. Preserve source order and unconditional operations in every
   segment. A retained unsupported guard does not authorize selecting one arm.
3. Clip each consecutive interval to the original [minimum, minimum+extent).
   Keep symbolic endpoints (e.g. bx+1) as expressions; omit only intervals proved
   empty. Preserve the original Pipeline variable and coordinates. No coordinate
   renumbering, state reset, new allocation, or barrier reinitialization occurs.
   Record segment identity, symbolic domain, branch choices and parent Pipeline.
   Emit extent=Max(0,end-start); symbolic segments may be empty for some CTA
   bindings. Prove branch choices on the nonempty segment domain, never infer
   nonemptiness from failure to prove emptiness. Integer affine cuts use exact
   floor/ceiling division, including negative coefficients and strict comparisons.
4. Within each segment select only arms whose supported predicate is constant
   over that entire interval. Keep excluded source mappings. Then apply existing
   full/cap16 conversion to internal serial loops. Representative indices never
   enter guard/interval arithmetic. Conditions depending on expanded inner-loop
   coordinates remain pending in this milestone unless already simplified away
   by captured range facts.
5. Extend target/instance identity with segment identity, separately from exact
   or representative inner-serial bindings. Keep source operations unchanged and
   shared across segment instances. Pipeline iteration count is not an instance
   cost multiplier. Parametric segment loop bounds remain explicit output facts.
6. Emit a sequence of Pipeline segment nodes and an explicit boundary-policy
   record: `sequential_segments_no_cross_segment_overlap`. This is a timing
   approximation for future composition, not a compiler transformation or a
   proof of independent segment state. Cross-segment values, physical slots and
   barrier generations must be carried by later consumers; P1 does not infer
   those relations or advertise Program readiness.
7. Distinguish a resolved symbolic Pipeline/outer-loop header from an unresolved
   structure expression. A symbolic value is a valid parametric domain, reported
   as awaiting contextual binding rather than a P1 parsing failure. Preserve
   unresolved upstream diagnostics (e.g. TopK local-state trip counts). Genuine
   inability to bind an internal serial expansion stays a local P1 diagnostic.
8. Reports expose segment domains, decisions, source mappings and approximation
   policy in JSON/Markdown/HTML. Tests cover nonzero minima, empty/clipped segments,
   symbolic extents, several adjacent independent guards, nested Boolean guards,
   identical source operations in multiple segments, inner serial expansion and
   weights, retained modulo/runtime/thread guards and unchanged WS. Check the
   selected source artifact remains byte-for-byte unchanged.
9. Review this plan before implementation, review code after implementation.
   Validate native tests, four primary examples and their unchanged model outputs,
   targeted Paged Prefill/Varlen cases, then scan P1 on the frozen catalog. Audit
   complete source/instance/segment accounting. Record scan findings without
   follow-up fixes during acceptance; discuss new semantic cases separately.


Plan review: independently accepted after clarifying nonnegative symbolic segment
counts and exact integer cut arithmetic. The pinned Program builder accepts
`loop(trips: int | FromWorkGroup)`, not a TIR expression. P1 preserves symbolic
segment domains; later emission must bind concrete counts per work group before
calling analyze. Existing emit.py already supports WorkUnits/WorkGroup in the
legacy full-model path. This P1 milestone does not claim that wiring is complete.

## Open questions

### Draft: a common-period body for periodic control and buffer reuse

Status: exploratory; not approved for implementation in the current stage.

Instead of carrying periodic alternatives through dependency analysis, a future
normalization could form one repeated body containing P original iterations,
where P is the least common multiple of relevant structural periods. These are
periods of operation selection, slot selection and synchronization phase patterns,
not arbitrary loop trip counts and not periods of computed tensor values.

For example, slot selection `k % 2` and an operation choice based on `k % 3`
have a combined period of 6. The candidate representation has an outer coordinate
q and six positions with original coordinates `k = start + 6*q + r`, r=0..5.
Dependencies between original adjacent iterations become either within-body
relations or cross-q relations at the last position. State remains continuous;
the transformation does not initialize buffers or barriers again at each group.

Open requirements before this can become an implementation plan:

- Determine structural periods from resolved expressions and access/synchronization
  facts. Include phase periods: `(k // 2) % 2` has period 4, even if slot selection
  itself has period 2. A repeated slot does not prove a complete protocol period.
- Preserve original offsets, address expressions, data versions, outstanding
  synchronization state and cross-group dependency distances. Tensor contents
  need not repeat for the structural pattern to repeat.
- Handle the original minimum, complete periods, and residual iterations without
  dropping or duplicating operations. Account for initialization and finalization
  exactly once at their original scope.
- Bound representation growth when periods have a large least common multiple.
  Do not silently truncate a true period to 16. The existing full/cap16 policy
  for inner serial cost representation is not a substitute for periodic semantics.
- Keep nonperiodic threshold changes separate. A condition such as `k < 128`
  defines contiguous intervals, not a period of 128. One possible future design
  is interval grouping followed by common-period normalization within each group;
  its backend consumption and timing behavior still require validation.

Current decision: perform contiguous-coordinate grouping first, then identify
cyclic buffer structures. Record this common-period alternative for later study;
do not implement LCM expansion, change the current slot model, or claim improved
latency accuracy on the basis of this draft.


### Open question: periodic operation selection without buffer-slot selection

Retain periodic branches that select different operations rather than buffer
slots as an explicit open question. Do not choose one arm or serialize all arms.
The common-period draft above remains a candidate, not an implementation decision.

### Discussion update: slot regions and nonuniform inner-loop work

For cyclic-buffer identification, first select accesses attributed to the target
loop. For a candidate period, compare the accessed regions for different residues
using storage/view identity and symbolic coordinates. Disjoint regions distinguish
slots; identify periodic reuse separately from a moving address range. Preserve
the original address relation for P2. Slot identification alone adds no readiness
or release dependency.

The agreed workload approximation averages each operation separately over the
applicable Pipeline segment; original ordered domains remain available for later
work-valued sums. P1 implements aggregation plans, not workload/timing binding.
cap16 can plan an inner count k+1 using finite-domain maximum representatives and
joint mean occurrence weights; full mode does not silently average that domain.
The report distinguishes occurrence-count nonuniformity from uncomputed FLOPs or
bytes. Original addresses and synchronization state remain symbolic and unscaled.


## P1 implementation milestone: segments, slot facts and averaged multiplicity

Status: plan and implementation independently reviewed; catalog acceptance completed, findings recorded.
This section supersedes the earlier statement that variable iteration costs have
no selected policy. The agreed policy is per-operation average work, never one
aggregate cost for a whole Pipeline. P2/P3 and default model emission stay frozen.

### Products and ownership

- Keep the source SelectedStructureResult, operation inventory, workload facts,
  buffer identities and access expressions immutable.
- Add immutable PipelineSegment records: source loop identity, original variable,
  clipped symbolic domain, branch decisions, target scope identity and sequential
  boundary approximation. Multiple sibling Pipelines remain distinct in their
  original Sequence; nested Pipelines remain explicitly deferred.
- Add parameter-domain records for resolved symbolic bounds, distinct from actual
  unresolved input/state. Contextual binding remains a later consumer obligation.
- Add buffer-slot facts keyed by storage/view and source access, with the original
  coordinate expression, period, residue-to-region map and disjointness/reuse
  outcome. Do not invent readiness, release, barriers or allocation changes.
- Add per-operation multiplicity plans and nonuniformity records: original loop
  domains, exact or averaged multiplicity, representative weights, applicable
  coordinate bindings, and approximation notes. Do not apply these weights to
  source workload or physical storage. No Pipeline trip count is multiplied into
  its single-iteration cost. Downstream workload/timing consumers remain unchanged.

### Implementation sequence

1. Implement contiguous segmentation and parameter-domain reporting using the
   preceding reviewed affine-cut plan. Simplify only captured expressions/ranges.
   Preserve source provenance and carry segment identity through every target ID.
   Non-buffer periodic branches stay open; no new arm-selection policy is added.
2. Identify cyclic slot accesses using existing access descriptions. Support
   resolved periodic slot coordinates and verify same-storage disjoint residue
   regions and return to the same regions after the candidate period. Moving
   regions such as S[k] are not rings. Unknown region separation remains a local
   finding, not a kernel-wide gate. Preserve aliases/strides in comparisons.
3. Extend internal serial planning with per-operation averaged multiplicities.
   Exact full expansion remains exact where finite headers bind. For compressed
   ancestors and Pipeline-dependent inner counts, retain symbolic per-operation
   counts and recursively sum over inner domains, averaging over the applicable
   Pipeline segment. Operations outside an inner loop do not receive its factor.
   Record zero domains separately (no division by zero). Use exact rational
   weights for numeric results; symbolic weights retain explicit binding needs.
   cap16 representatives express operation costs, never fabricated address values.
   Each source operation's sum of target weights must equal its planned average
   occurrence count. Do not collapse different resource/operation kinds.
4. Extend JSON/Markdown/HTML reports through the existing detached projection.
   Show source facts, normalization decisions, per-operation mean work factors,
   nonuniform iteration metadata and deferred downstream binding separately.
   A workload average does not assert an error bound or average measured latency.

### File layout

Keep contracts.py and execution_structure.py as products/orchestration;
add pipeline_segments.py (interval arithmetic), slot_regions.py (slot facts),
and multiplicities.py (symbolic repetition/averages) alongside loop_instances.py.
Reporting remains in reporting.py. Helpers consume structure-owned expressions;
no second definition resolver and no imports from the old dependency engine.

### Acceptance and review

Review this plan before implementation and the combined code before catalog scan.
Native tests cover affine cuts, symbolic/empty domains, sibling Pipelines with
shared buffers and identical variable names, cross-segment source identity,
cap16/full, nested serial nonuniform counts, per-operation conservation, slot
reuse versus moving regions, and unchanged WS deferral. Existing four primary
examples must preserve default model results; test the new P1 reports separately.
Then run an Abs smoke test and the frozen 273-case P1 catalog on tileops-jp.
Compare against 185 complete / 67 limited / 21 entry failures and source inventory
conservation. P1 success is not end-to-end latency. Acceptance records remaining
findings without additional fixes; discuss further semantic changes with the user.


### Review refinement: representative counts and work-valued averages

For cap16 with nonuniform internal extent, choose R=min(16, maximum nonnegative
extent over the applicable finite averaging domain), with R=0 for an empty domain.
A representative is a cost-layout position, never an actual source coordinate.
If the maximum cannot yet be bound, retain a symbolic plan requiring contextual
binding rather than inventing a numeric count. Full mode remains exact: it must
not silently invoke averaged compression when a header cannot be specialized.

Average occurrence count alone suffices only for coordinate-invariant per-operation
work. Preserve, per source operation, its single-invocation workload reference and
the ordered sum/average domains. Future cost binding evaluates sum(work_at_coordinate)
before averaging; it must not use mean(count)*work_at_arbitrary_representative.
P1 reports numeric multiplicity when available and separately reports cost binding
as not_run. Tensor addresses, slots, dependency distances and barrier contributions
are not scaled by these work weights. Runtime/unresolved domains retain local gaps.

Slot residue maps merge equal physical regions before counting slots: S[(2*k)%4]
has two distinct regions, not four. Verify return after the registered period and
disjointness of distinct regions. Remaining runtime/periodic alternatives retain
guards in work-domain plans; their arms are not unconditionally summed as an exact
mean. Tests include A; inner B(j); C, checking only B receives the inner domain.
Reports call these execution-multiplicity/aggregation plans, not computed mean
FLOPs or bytes. P1 never claims downstream cost binding has run.

Independent plan review approved the refined milestone before implementation.
Joint nested sums use one Pipeline denominator; no product of independent means.


### Implemented products and pre-scan validation (2026-10-26)

The P1 follow-up is implemented in pipeline_segments.py, slot_regions.py and
multiplicities.py, orchestrated by execution_structure.py. Reports use the
`tilesight-execution-structure/v3` schema and expose segments, parameter domains,
slot facts and per-operation aggregation plans. The report separately counts slot
and aggregation statuses; no all-gaps-clear admission gate was introduced.

Native validation passed 53 tests for P1/helpers/integration and 29 tests for
public entry, examples and scan infrastructure. Four primary examples plus the
additional Pipelined GEMM generated both model and P1 reports. Model estimates and
source-coverage payloads matched the previous baseline exactly: GEMM and Pipelined
GEMM 1399.525954538329 us, GQA 448.3431869327951 us, GELU 67.9701942857143 us,
and Sum 36.0492 us. Abs completed the P1 catalog smoke test without diagnostics.

The frozen acceptance checkout is
`/data/home/ang.gao/development/p1-followup-20261026-r1/repo` and the 273-case scan
is recorded in `full-p1` beside it. TileSight remains 75428c41 and TileOps remains
ec7637d9. Acceptance inspects source inventory conservation, operation ownership,
unique occurrence identities, representative weights, slot records and frozen
code hashes. No product changes are made during the acceptance scan.


### Full-catalog acceptance and remaining findings

The 273-case CPU-only P1 scan completed in 920.88 seconds. Results:

| Result | Previous | Current |
| --- | ---: | ---: |
| P1 structural completion without diagnostics | 185 | 187 |
| P1 structural completion with diagnostics | 67 | 65 |
| Entry/capture not completed | 21 | 21 |
| Report generation failures | 0 | 0 |

The same 252 case IDs completed; no new entry/capture failures occurred. Independent
acceptance-script checks found zero errors: 11,685 immutable source operations,
12,747 unique target instances, target ownership, average weight conservation,
slot accounting, all five unchanged example model payloads and frozen file hashes.
These are P1 results, not complete dependency or latency coverage.

Two cases changed from limited to complete: attention-nsa-selected-s8192-h16-d128
and unmapped-gqa-general-prefill-8192. The catalog exercised eight segment records
across NSA Selected, three Paged Prefill variants and Varlen; eleven parameter-domain
records were retained. No slot facts or nonuniform occurrence plans were produced
by this catalog's current ordinary-Pipeline subset. Those features are verified by
native synthetic tests, not claimed demonstrated by this catalog. WS remains deferred.

Remaining structural diagnostic case counts overlap: 30 guarded projections,
27 marked WS deferrals, 9 candidate WS deferrals, and one unresolved symbolic header
(topk-selector). Seven previously reported symbolic-header cases now preserve valid
parameterized domains; contextual binding is still a downstream obligation.

The separate aggregation ledger contains 881 resolved and 497 unresolved plans:

| Reason | Plans | Cases | Follow-up ownership |
| --- | ---: | ---: | --- |
| contextual_binding_required | 487 | 6 | Bind CTA/outer context before consuming costs |
| structural_guard_unresolved | 3 | 1 | Retained condition in gdn-prefill-group-transition-summary-bthd-tl-s8192 |
| unresolved_domain_expression | 7 | 1 | Existing domain gap in grouped-gemm-nt-m8192-g8 |

The six contextual cases are NSA TopK, Paged Prefill FP8/Plain/Rope, Varlen and
General GQA Prefill. A complete P1 structure can still have explicitly pending
aggregation binding; consumers must inspect these plans, not assume a complete
structure means costs are ready. No product fixes were made after this scan.

Evidence stays beside the frozen remote checkout: full-p1/coverage.json,
full-p1/run.json, audit.json and findings.json. Detailed case reports remain scan
artifacts rather than duplicated repository documentation.


### Follow-up: numerical branch selection and representative CTA context

The selection pass distinguishes coordinates that determine a condition value
from coordinates used only to address unknown tensor data. For example,
`k % 3 == 0` retains its execution domain, whereas `scores[k] < scores[k+1]`
uses the documented first-arm scenario when the scores are unavailable.
Stored index values are data too. The comparison reads, selected updates and
unconditional synchronization remain represented; this is an assumption about
an execution path, not a simulation of the numerical algorithm or a worst-case
latency guarantee.

Expression queries retain their existing value, status, references and access
provenance. Additional value-provenance fields support selection without
removing address evidence required by other passes. Resolved scalar aliases and
supplied contents propagate their actual coordinate dependence. Unknown private
state, unknown calls, and unresolved address expressions retain their specific
limitations. Load predicates retain their own coordinate dependence.

P1 additionally chooses one representative CTA within the physical launch domain.
CTA-only path conditions are accumulated in structural order, preferring a
feasible first arm. A proven-infeasible arm is excluded; an unknown condition is
not interpreted as infeasible. All selected conditions share one CTA assignment,
with the smallest linear index in x-fastest order. The selection pass is rerun
once with that explicit context, and all subsequent P1 queries, loop headers,
access descriptions and workload references use the same binding. Temporal and
thread coordinates remain symbolic. The source IR and launch geometry remain
available unchanged.

The report records the selected CTA coordinates, linear index, path choices,
search limitations and possible inter-CTA path or workload variation. This
representative is neither the heaviest CTA nor a proven latency upper bound.
WS conversion and P2/P3 emission remain outside this change.

Validation order: independent design review; targeted native tests and code
review; four primary examples plus the plain pipelined GEMM; Abs smoke; a new
frozen full-catalog P1 scan. Preserve the preceding scan. Summarize full-scan
findings without applying unreviewed follow-up fixes.


#### Follow-up validation (2026-10-26)

Independent design and code reviews approved the change after correcting
representative-CTA range validation and preservation of caller-specified CTA
bindings. Unknown CTA conditions retain the original parameterized P1 structure
and local diagnostics; they do not block unrelated Pipeline scopes.

Native targeted validation passed 211 tests. The previous test assertion that
required an obsolete dependency diagnostic was replaced with semantic checks:
coordinate-guarded arms remain alternatives, no store-to-store edge serializes
opposite arms, and condition-to-arm issue order remains permitted. The old
assertion failure was separately reproduced on the preceding snapshot.

GEMM, plain pipelined GEMM, GQA, GELU and Sum all generated complete model report
bundles. Their estimate and source-coverage payloads exactly match the preceding
snapshot. P1 reports were also generated for all five; WS remains deferred by
the current scope. No GPU execution or NCU collection was performed.

The three-case smoke run completed in 32.51 seconds:

| Case | P1 result | Relevant observation |
| --- | --- | --- |
| Abs | Complete | Representative CTA 0; no P1 diagnostics |
| GDN group-transition summary | Complete | Both CTA-only guards consistently select CTA 0; 46 resolved multiplicity plans |
| NSA TopK | Completed with diagnostics | Eight numerical conditions choose the first arm; all 128 expanded Pipeline-internal guarded nodes are removed |

NSA TopK retains one **external** mixed CTA/data condition,
`(i_t + 1) // 32 == 0 or logsum[i] <= 0`. Its value remains unresolved, so the
representative CTA is not asserted and 147 multiplicity plans retain their
context-binding limitations. This is recorded separately from the repaired
compare-and-swap conditions; it has not been patched during acceptance.

A fresh 273-case scan was launched from the frozen checkout at
`/data/home/ang.gao/development/p1-selection-20261026-r3/repo`, writing to
`/data/home/ang.gao/development/p1-selection-20261026-r3/full-p1`.
The prior `p1-followup-20261026-r1/full-p1` results remain unchanged.


#### Full-catalog follow-up results

The 273-case P1 scan finished successfully. The worker wall time was 873.99 s
(the coverage runner recorded 864.45 s). This validates the execution-structure
stage only; it is not a kernel-latency coverage claim.

| Outcome | Previous snapshot | Current snapshot |
| --- | ---: | ---: |
| P1 completed without diagnostics | 187 | 192 |
| P1 completed with diagnostics | 65 | 60 |
| Entry/capture did not complete | 21 | 21 |
| Report generation failures | 0 | 0 |

All previous 252 P1 reports were retained. No case changed from an entry/capture
success to a failure. The five cases that became complete are:

- `attention-varlen-s8192`
- `avg_pool1d_kernel-explicit-f16`
- `gdn-prefill-group-transition-summary-bthd-tl-s8192`
- `gdn-prefill-grouped-replay-bthd-tl-s8192`
- `moe-contiguous-gather-aligned`

The ordinary Pipeline target trees now contain zero retained `guarded_group`
nodes inside Pipeline scopes. This does not claim complete P2 dependency or cost
coverage. There are still 120 external guarded nodes across 25 cases. Marked WS
and candidate WS remain deferred in 27 and 9 cases, respectively.

Representative CTA selection succeeded in 246 catalog cases. In particular,
`avg_pool1d_kernel-explicit-f16` selects CTA 1, demonstrating that the policy does
not always choose zero. The six cases with unresolved CTA path conditions keep
the original parameterized structure and a local diagnostic:

- `attention-nsa-compress-s8192-h16-d128`
- `attention-nsa-topk-s8192-h16-d128`
- `attention-paged-prefill-fp8-q8192-cache8192`
- `attention-paged-prefill-plain-q8192-cache8192`
- `attention-paged-prefill-rope_append-q8192-cache8192`
- `grouped-gemm-nt-m8192-g8`

The independent audit verified 148 frozen implementation fingerprints, 317
upstream source fingerprints, target-instance ownership, and representative CTA
consistency (246 catalog reports plus five example reports). The catalog text
has a recorded CRLF/LF-only difference between checkouts; normalized contents are
identical. All five default-model examples retain identical estimate and
source-coverage payloads.

The complete audit is **not yet accepted** because six generated CUDA source
hash differences remain unreviewed:

- `attention-bwd-f16-s8192-h16-kv16`
- `attention-bwd-f16-s8192-h16-kv4`
- `attention-dsa-basic-decode-q1-k8192`
- `gdn-bwd-parallel-tl-s8192`
- `gdn-dh-recurrence-bwd-tl-s8192`
- `gdn-prefill-dense-group-start-scan-bthd-tl-s8192`

These are tracked separately from P1 parsing outcomes. Original/planned IR
checks did not change. An additional GroupConv CUDA hash difference was reviewed:
both code versions reproduce both CUDA variants; the sole extra guard is
redundant within the recorded launch and iteration bounds. Its reproduction,
text diff and bounded check are stored in `source-hash-review.json`. The six
unreviewed cases are not covered by that case-specific finding. No product or
compiler fixes were made after the full scan started.

Full evidence remains under `p1-selection-20261026-r3`: `audit.json`, `audit.log`,
`full-p1/coverage.json`, `full-p1/run.json`, `final-tests.log`, example reports and
`source-hash-review.json`.
