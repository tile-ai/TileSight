# Dependency analysis aligned with Program consumption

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
