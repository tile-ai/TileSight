# Dependency analysis aligned with Program consumption

Status: architecture and initial P1 implementation independently reviewed;
P1 report entry implemented and catalog scan completed. P2/P3 remain planned.
Date: 2026-10-26.
Implementation baseline: `d983938`. This design supersedes further expansion of
the monolithic staged dependency pass and the unimplemented branch/WAW plan.
The initial P1 slice retains unsupported transformations explicitly. It does not
yet emit Program or replace the existing full-model path.

## Objective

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
