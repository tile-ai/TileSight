# Recursive Analysis: Temporary Capability Gaps

Date: 2026-10-21. Audited checkpoint: `ea43e70`.

## Selected-scenario checkpoint (2026-10-23)

The new branch-selection stage now sits between structure and both independent
consumers. Frozen scans completed for all 273 cases: 242 selection-complete and
10 selection-limited; workload remains 249 complete and 3 limited; ordinary
dependencies are 10 complete and 206 limited, with the same 36 WS skips. The 21
entry/capture failures are unchanged. There were no stage execution or report
generation failures. This is not default Program/latency migration.

Remaining selection cases involve protected thread-domain predicates or unresolved
state, not unselected ordinary branch nodes. Workload's three existing local
gaps and dependency projection/synchronization gaps remain. Findings, case IDs,
the frozen paths and a minor aggregate failure-classification limitation are
listed in [the validation report](branch-selection-pass-validation.md). No
post-scan hotfixes were applied.

## Current staged checkpoint (2026-10-22)

Dependency infrastructure now has an independent inventory/report entry at
`--stop-after dependency` (architecture §19.6). Native validation passed 192 stage
tests and 8 unchanged model regressions, followed by an isolated Abs smoke test.
This is not dependency inference: relation analysis is not_run and coverage is
not_assessed. Ordinary symbolic offset/modulo closure, regional/participant
ordering and the replacement WS handoff remain to implement. Compiler-marked WS
groups and hand-written thread partitions are reported separately; the latter
must not be silently promoted into a proved WS group. No new full-catalog
dependency result or closure of the historical gaps below is claimed.

The subsequent access-query slice is also reviewed and validated (architecture
section 20.6). It adds position-aware coordinate/extent/predicate queries with
active loop coordinates protected. Four primary dependency-stage entries and
Abs passed; the ordinary regional state core remains independently tested.
Neither checkpoint completes symbolic loop closure, ordinary execution-constraint
projection or WS migration. Reports distinguish access-query execution from the
still-unexecuted relation inference; no historical dependency gap is closed yet.

Relative address geometry is now separately reviewed and tested (architecture
section 21.1): affine-offset intervals and unit modular slots produce ordinal
distance families without iteration enumeration. Native recognition preserves
unknown layout/coordinates and requires an injective frame for disjointness.
The final native subset passed 89 tests, including the four primary stage entries.
This solves candidate address relations, not reaching versions: loop closure and
public relation/event projection remain pending, so the coverage status above
does not change.

Loop-boundary selection is now a reviewed independent helper (architecture
section 22.1). It combines residual body frontiers with relative geometry, selects
an unconditional full-cover predecessor only with the required ordering chain,
and retains partial/conditional/unordered candidates. Shared same-address
multi-thread accesses require all-participant ordering for version elimination;
same-thread order alone remains a qualified fact. The same policy applies to
ordinary regional subtraction. Native selected tests passed 70 cases; this is
not a full-catalog scan. Native tree/frontier construction, outer-loop transfer,
event projection and WS migration remain pending. Public relation analysis stays
`not_run`; the helper does not close the historical end-to-end gaps below.

The next native bridge checkpoint supersedes the inventory-only status for
ordinary cases (architecture section 23.1): recursive candidate discovery and
qualified issue/value constraints execute; WS cases remain explicitly skipped.
Native tests passed 84 cases on frozen `dependency-native-r4.HAeRC4`.
Local findings still include `data_event_projection_pending`,
`synchronization_projection_pending`, `scalar_definition_flow_pending`,
`loop_exit_footprint_retained` and `scope_exit_event_projection_pending`.
Traversal completion is not complete event/Program coverage. The ensuing scan
must report these findings and WS skips separately; no old solver fills them.

This update concerns the independent structure and single-operation workload
passes. Historical downstream entries below are not closed by this scan.
The default latency path and dependency consumers have not been migrated to the
new StructureResult/OperationSite interface. No whole-kernel workload totals,
effective/physical memory traffic or new latency coverage are claimed here.

Frozen evidence: `/data/home/ang.gao/development/workload-vocabulary-r1.SYnc4T/full-scan`
on tileops-jp; `coverage.json` contains exact case identities and separate local,
inherited and entry/capture outcomes. Archive SHA256:
`eff2bd51167058f8d6af75f5ec5edf1dc35a0b4b0e8f4d7376ffbea19006e540`.
Pinned TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.

Final workload results: 273 cases, 249 locally complete, 3 locally limited,
21 entry/capture failures; zero workload execution/report failures. Relative to
the preceding workload-entry scan, 79 cases changed limited -> complete,
170 remained complete, 3 remained limited, and 21 entry/capture outcomes were
unchanged. Independent plan/code review passed; native acceptance was 509 tests
passed plus one known xfail, 20 primary stage tests and 8 unchanged primary
model tests passed, followed by successful Abs and catalog execution.

### Remaining local workload gaps

| ID | Cases | Missing capability | Preserved result / next action |
| --- | --- | --- | --- |
| W01 | `attention-dense-fp8-s8192` | 24 external implementation calls have no internal work contract | Keep `external_implementation_unavailable`; do not infer work from CUDA helper names |
| W02 | `attention-nsa-compress-s8192-h16-d128`, `attention-nsa-topk-s8192-h16-d128` | Correlated symbolic-loop extent validation: restored work context has no inner loop-variable range | Keep symbolic formulas and local `copy_extent_unverified`; each case has two affected copy sites/four unresolved quantities. Design range propagation separately |

The copy unit-axis mismatch diagnostic and the observed address/control/sync,
atomic, cumsum, RNG and thread-allreduce classification gaps were addressed in
this workload slice. This does not assert complete execution semantics for a
recognized break/barrier, physical traffic for an atomic, or a lowered parallel
algorithm for scan/allreduce.

### Inherited structure/query findings (not new workload failures)

Counts are case counts and may overlap. Preserve them as separate diagnostics:

| Reason | Cases |
| --- | ---: |
| `branch_participation_unresolved` | 15 |
| `memory_version_unresolved` | 13 |
| `loop_state_rule_unavailable` | 6 |
| `computed_value_not_available:tl.shfl_xor_sync` | 2 |
| `supplied_input_index_unresolved` | 1 |
| `supplied_input_lookup:SCALAR_STATE_UNSUPPORTED` | 1 |
| `call_rule_unavailable:tl.access_ptr` | 1 |
| `definition_rule_unavailable:allocation` | 1 |
| `call_rule_unavailable:tl.atomic_add_ret_elem_op` | 1 |

Recognizing a call in the workload vocabulary does not resolve its value in a
structural query. Classify future fixes by the actual consumer; do not clear
these findings merely because local work is now available.

### Entry/capture and deliberate local boundaries

- Entry/capture: 14 multi-device-kernel cases (`KERNEL_COUNT_UNSUPPORTED`),
  4 RuntimeError, 2 InternalError, 1 LOWERING_FAILED. All remain outside this
  workload milestone; refer to the exact cases/errors in coverage.json.
- Tile regions with vector-valued coordinates remain locally unsupported by
  region-sized rules; ordinary scalar vector loads still count their lanes.
- Thread allreduce with an unknown group/reducer/output remains locally limited;
  a partial thread branch cannot be treated as the full declared group.
- Declared bytes are not verified clipping, alias mapping or physical traffic.
  Unknown address overlap is a dependency-pass concern, not a work admission rule.
- The next dependency pass must independently consume StructureResult. Neither
  a successful workload pass nor numerical work quantities are prerequisites.

No fixes were made after the candidate freeze. Remaining items are recorded for
subsequent design, not treated as permanent kernel eligibility restrictions.

## Historical downstream gap register

Design update: the [Middle-IR pass architecture](middle-ir-pass-architecture.md)
defines the proposed ownership and interfaces for addressing these gaps.
Independent access-expansion patches after A1 are paused pending that review.
No gap is closed merely by documenting the new architecture.

The first acceptance scope is now entry/capture plus recursive structure only.
Its full-catalog ledger must distinguish structural outcomes from downstream
stages deliberately not run. Existing latency and access-gap counts below are
historical comparison data, not criteria for passing the structure milestone.

Implementation update: the [new consumer gates](consumer-gate-replacement.md)
replace global admission checks. A constructible Program may be analyzed with
source-coverage limitations. This does not close the semantic gaps below or make
them prerequisites for replacing the entry logic.

Scope update: unknown-semantic recovery and atomic publication are deferred by
the user. Keep these as documented gaps, not prerequisites or new gates. The
current slice [exposes existing diagnostics in reports](interpretation-diagnostics-reporting.md)
without attempting to interpret unknown operations or repair their state.

This ledger implements the decisions in the
[replacement plan](recursive-capability-and-output-contract-plan.md) and
[capability audit](recursive-capability-stage-a.md). The user approved these
decisions on 2026-10-21. Entries describe missing implementations, not permanent
kernel eligibility rules. They are not a runtime registry.

## Operating policy

- Retire the old admission mechanism, rather than rename its rejection codes.
- Continue interpreting known operations and relationships. Attach unresolved
  semantics to their source occurrence, scope and affected outputs.
- There is no requirement that all gaps in a kernel be empty before analysis or
  reporting may proceed. A particular calculation still needs its actual inputs;
  an unavailable kernel total is not replaced by zero or a known subtotal.
- Remove each temporary restriction with its replacement consumer/state handling
  and tests. Do not leave a compatibility gate behind after the implementation
  exists. Conversely, deleting a restriction is not implementation of a missing
  relationship.
- Close an entry only after production-entry verification and independent code
  review. Mathematical/helper tests alone do not establish production support.
- Keep the deliberate WS composition boundary separate: at most one temporal
  loop per role and matching normalized trip counts. This boundary applies to
  the joint WS composition, not permission to retain other facts from the kernel.

All entries below are **open**. No production restriction has been removed by
creating this ledger. A future update records the implementing commit, tests,
review outcome and residual supported scope for each closed or narrowed entry.

## Temporary gaps and removal conditions

### Scan reconciliation: access workstream (2026-10-21)

The completed `gate-scan-20261021.a5Leq0/full-scan` is reconciled by first
blocking reason, not by presumed final recovery:

| Scan group | Cases | Ledger ownership | Implementation scope |
| --- | ---: | --- | --- |
| Partial on-chip access | 37 | G07; downstream G06/G05 may remain | Selected reads first; selected writes and partial transfers separately |
| Nonrectangular participation | 22 | G10; target composition in G03 | Predicate-aware participation, counts and actual target activation |
| Index expressions | 20 | G10 | Affine offsets/reversal, correlated div/mod, then separately data-dependent indexing |
| Captured value materialization | 19 | Separate B2.2b/cross-domain binding work; not all G06 | Pure on-chip captured versions and producer/use coordinate mapping |

The first three groups form the active [access representation plan](on-chip-selected-read-plan.md).
The fourth is already deferred explicitly in `recursive-data-binding-plan.md`,
but was not separately itemized here. It is not solved by selected-access export.
These counts sum first blockers; fixing one may reveal another. Each closure
must record exact case transitions and production-consumer evidence.

Access A1 update: selected shared/fragment element reads and unit-axis mapping
are implemented and independently reviewed. Final native verification: 66
focused tests and four primary public examples pass. In the fixed 37-case
access subset, 15 cross the original access blocker: one qualified latency and
14 next blockers (six GEMM layouts, five value captures, two target-construction
gaps, one dtype); 22 still have access-region gaps. See the linked plan for
frozen paths, counts, residual limitations and exact evidence. G07 remains open
for the other access forms; this is not a full-catalog coverage claim.

### G01. Invocation effects reach the recursive context too late

- **Current implementation:** `collect_source` interprets structure with an
  empty leaf callback, then `hydrate_source` invokes the vocabulary against saved
  contexts. Vocabulary failures stop collection. Unknown leaf effects cannot
  safely be handled by catching exceptions after later contexts are fixed.
- **Affected outputs:** later conditions, bounds, addresses, definitions and
  dependent work/relations; earlier independent facts remain meaningful.
- **Replacement:** one recursive semantic visit, with invocation extraction
  before successor state is computed; atomic publication and local outcomes.
  Vocabulary does not traverse children or make control-flow decisions.
- **Remove when:** tests demonstrate continuation without stale scalar values in
  subsequent conditions, loop headers and addresses; lexical declarations,
  source identities and four-example work/protocol facts remain correct.
- **Implementation stages:** B1 traversal lifecycle, B2 local publication/state.

### G02. Unresolved effects discard too much state and evidence

- **Current implementation:** scope/choice summaries can collapse on a local gap;
  `sequence.compose` carries a sticky unknown-effect flag. An operation may have
  known work while another property is unresolved.
- **Affected outputs:** relation collections and work/access breakdowns, plus
  totals depending on the unresolved effect.
- **Replacement:** retain known facts; track uncertain state in the existing
  transfer owners. A definite overwrite restores only the overwritten region.
  Unknown synchronization state is not repaired by an ordinary memory write.
- **Remove when:** unknown-call/alias/overwrite tests retain earlier facts and
  later syntax, do not reuse stale writers, and restore only justified regions.
  A failed invocation leaves no half-published definitions/events/products.
- **Implementation stages:** B2, followed by C/D consumers.

### G03. General resolved branches lack target consumption

- **Current implementation:** `domains.partition` handles supported interval
  conditions, but `_consumable_branch` accepts only whole-domain selection or
  supported physical-thread partitions. Official Program has no general `If`.
- **Affected outputs:** target composition, timing and timeline of the affected
  scope; parsed domains and known operation facts need not disappear.
- **Replacement:** consume the existing branch domains through supported target
  structures, preserving per-iteration interleaving and scope state. Distinguish
  serial segmentation from a pipelined boundary needing cross-segment relations.
- **Remove when:** real Program/analyze tests preserve `F,H,F,H,G,H,G,H` for a
  split loop, and nested/CTA/thread cases preserve their activation and exits.
  Do not flatten mutually exclusive arms or erase pipeline boundary relations.
- **Implementation stage:** C, separate reviewed slice.

### G04. Unequal branch control values are not retained

- **Current implementation:** `scalars.merge` retains equal exit values only.
  Known branch domains do not imply that a later use of unequal values is known.
- **Affected outputs:** subsequent address/condition/count expressions depending
  on that scalar, not every operation in either arm.
- **Replacement:** carry conditional value alternatives through the existing
  expression/context owner; resolve later uses in their corresponding domains.
- **Remove when:** unequal branch values used after the merge in an address,
  condition and loop bound have correct domains; equal merges and dead arms are
  unchanged. Unbound input-dependent values remain identified as missing inputs.
- **Implementation stages:** B/C, separate reviewed slice.

### G05. Varying-region loop closure is not integrated

- **Current implementation:** `loops.close_loop` supports invariant regions and
  reports varying-region gaps. `temporal.match_translated` is a helper with no
  production caller; it is not a reaching-writer selection algorithm.
- **Affected outputs:** loop entry/exit versions and cross-round RAW/WAR/WAW.
- **Replacement:** integrate relative-coordinate matching with structured region
  state and reaching-write selection. Keep the current loop variable symbolic;
  do not revive global candidate-writer enumeration or thread simulation.
- **Remove when:** production tests distinguish `S[k-1]`, `S[k-2]`, same-round
  reads before/after writes, overwrites and physical-slot reuse; verify actual
  emitted endpoints/distances, not merely mathematical address intersections.
- **Implementation stages:** B/C, separate reviewed slice.

### G06. Scope versions are re-decided by legacy target preparation

- **Current implementation:** `_mark_carried` and `_ssa` use flat/full-write
  decisions and can reject shared, cross-role, partial or nested scope exits.
  They also perform necessary carried/version transformations.
- **Affected outputs:** target operand/version bindings and timing, even when
  the recursive relationship is available.
- **Replacement:** make these transformations consume the authoritative state
  relations. Remove their competing writer decisions, not necessary versions.
- **Remove when:** nested entry/exit, selected writes, initialization and physical
  WAR/WAW tests reach real target bindings; renaming cannot erase storage reuse.
- **Implementation stage:** C.

### G07. Selected on-chip regions are blocked by whole-buffer conversion

- **Current implementation:** `_element_access` and `mapped_input_descriptor`
  impose full-coverage limits on selected on-chip accesses.
- **Affected outputs:** access representation and costs; a selected region must
  not be expanded to the entire allocation merely to produce timing.
- **Replacement:** exact selected-region conversion using existing access facts;
  distinguish executed access count, per-iteration footprint and cross-iteration
  union. See the subordinate `on-chip-selected-read-plan.md` investigation.
- **Remove when:** public selected-read examples preserve these three quantities,
  dtype/view identity and actual mapped operands. Varying-loop closure is tested
  separately rather than silently treated as solved.
- **Implementation stage:** C.

### G08. Known ordinary relations are lost with incomplete neighbors

- **Current implementation:** `project_ordinary` currently adds no dependencies;
  it records real completion order already supplied by serial target structure.
  Incomplete cells can lose otherwise known relation consumption.
- **Affected outputs:** dependency reporting and compositions requiring explicit
  edges. Pipeline actor issue order is not completion order.
- **Replacement:** consume individual resolved relations, using structural order
  where sufficient and actual explicit target relations where required. Preserve
  unresolved boundaries rather than treating them as independent operations.
- **Remove when:** real source-to-target tests verify identities, operands, cases,
  CTA scope and iteration distance, including known relations beside a gap.
- **Implementation stage:** C.

### G09. Synchronization consumers are not all under one local-result contract

- **Current implementation:** the newer WS projector handles explicit addressed
  arrival/flip handoffs. Implicit arrival, named barriers, queues and compiler
  pipeline plans have other real consumers; global protocol/effect checks can
  still stop later attribution.
- **Affected outputs:** synchronization relations and associated target timing,
  not automatically unrelated operation quantities.
- **Replacement:** retain each supported consumer under one relation/publication
  contract, then remove duplicate selection and global exception admission.
  Preserve barrier address, slot, generation, initialization and all contributors.
- **Remove when:** explicit/implicit arrival, multi-consumer handoff, queue waits,
  named barriers and compiler stage/order tests retain their actual target edges.
  Deduplication includes relative distance. The deliberate WS composition limit
  remains, without becoming a whole-file gate.
- **Implementation stage:** C, reviewed consumer-by-consumer slices.

### G10. Domain/access vocabulary has genuine expression gaps

- **Current implementation:** constant loop bounds in the active context,
  rectangular participation, supported index images and recognized operation
  semantics are required by several adapters. Unknown calls have unknown effects.
- **Affected outputs:** only the quantities depending on the unresolved expression
  or effect, with uncertainty propagated to subsequent dependent state.
- **Replacement:** retain symbolic syntax and known dimensions; extend the
  centralized operation/domain/access vocabulary when a concrete missing form is
  established. Do not guess unknown operand read/write directions or add an
  operator-name exception. Ordinary nesting itself is not unsupported semantics.
- **Remove when:** each extension has source examples, counterexamples and real
  production consumption tests. Report residual unknown dimensions locally.
- **Implementation stages:** B/C; narrower subentries accompany concrete patches.

### G11. API, joint mode and reports still depend on global admission state

- **Current implementation:** preparation, pending-effect emission, builder and
  joint orchestration retain global gaps/interruption/status checks.
- **Affected outputs:** available facts and runtime observations may be hidden
  because another model quantity cannot be calculated.
- **Replacement:** quantity/scope results and actual executable targets, shared
  by model, joint, JSON, HTML, CSV and Perfetto. Diagnostic subsets are not
  executable full kernels. Runtime data cannot supply missing source semantics.
- **Remove when:** unknown/incomplete examples retain facts and observations in
  all formats without invented totals/timelines; all four primary examples retain
  full analysis/report flows. Caller audit finds no retired global admission path.
- **Implementation stages:** C/D.

## Separate limits, not temporary ordinary-parser rejection rules

1. The agreed WS composition boundary remains explicit.
2. Multi-launch capture/association is outside this replacement's scope; do not
   choose a device function silently or classify it as an ordinary branch defect.
3. Missing user input values remain missing inputs, not an incorrect kernel.
4. Capture/environment/backend failures remain operational failures. Internal
   identity/inventory corruption remains an implementation error, not a local
   unknown semantic to swallow.
5. Optional hardware details outside the model do not automatically invalidate
   otherwise defined model quantities. Residency estimation is separate work.

## Baseline and closure evidence

The clean `ea43e70` catalog scan completed on 2026-10-21: 273 cases, 108 complete,
144 partial, 15 refused and 6 failed, in 930 seconds. The full checkpoint suite
is still running. Evidence and version identities are listed in the Stage A
audit. These are pre-change measurements, not effects of this plan.

Reason codes in a scan do not map one-to-one to this ledger. Trace each concrete
case through its fact producer and consumer before assigning it to an entry.
Compare exact case identities at acceptance; totals alone do not establish
which cases improved or regressed. Do not modify the fixed catalog or kernels.
