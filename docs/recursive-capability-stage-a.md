# Stage A: Capability Boundaries, Ownership and Output Eligibility

Date: 2026-10-21. Implementation checkpoint: `ea43e70`.
Parent: [replacement plan](recursive-capability-and-output-contract-plan.md).

Status: source audit and proposed contracts independently reviewed; user approved
the direction on 2026-10-21. The clean catalog scan is complete; the full suite
is still running. Stage A is not yet recorded as fully verified. No production
or test implementation is changed by this document. Concrete stage-B changes
require their own plan review. Track temporary limits and removal conditions in
[the capability gap ledger](recursive-capability-gaps.md).

## 1. What this audit establishes

The recursive structure is substantially implemented. It does not follow that
every address, state transfer or target projection is implemented. Three kinds
of work must remain distinguishable:

- **Supported**: facts reach a real consumer within a stated scope.
- **Wiring/representation gap**: useful facts exist, but the current target
  representation or a legacy decision prevents their use.
- **Interpretation gap**: the relevant expression, state or relationship is not
  yet derived. Removing a rejection cannot supply it.

These are audit labels, not a runtime capability registry or an operator whitelist.
Statements below refer to inspected source and tests at the checkpoint. Helper
tests are not evidence that the public production entry consumes that helper.

## 2. Actual public path and ownership

```text
capture(PipelinePlanning snapshot + device launch facts)
  -> translate.collect_source
       interpret(structure, empty leaf callback)
       hydrate_source(vocabulary against saved contexts)
  -> interpret_queues + interpret_ordinary
  -> aggregate_element_work -> lower_program
  -> prepare_program
       _structure -> _mark_carried -> _ssa -> access projection checks
  -> emit_program
       official operations/loops -> protocol supplementation
       -> global pending-effect check -> ordinary projection
  -> Program/analyze -> model/joint/report
```

There is only one public structural intake, but some downstream components still
make independent semantic decisions. In particular, `prepare_program` is not
just a serializer. `ordinary_projection` records consumption by existing official
completion order; it does not add dependency edges.

| State/fact | Authoritative owner in the replacement | Other components' role |
| --- | --- | --- |
| Node identity, lexical scope, execution axes and condition domains | `structure.py`, `dependencies/recursive.py`, `domains.py` | Carry identity forward; do not reinterpret structure |
| Control scalar values and loop recurrences | `dependencies/scalars.py`, `recurrences.py`, under recursive traversal | Vocabulary reads the context; target preparation does not recompute it |
| Operation kind, arithmetic work, accesses and explicit effects | Central vocabulary plus `AccessFact` and element aggregation | Publish an invocation result atomically |
| Storage versions and ordinary RAW/WAR/WAW | `sequence.py`, `choices.py`, `loops.py`, region geometry | Target SSA names encode the resolved versions, not choose writers |
| Queue completion and addressed barrier state | Queue/barrier interpreters sharing source occurrence inventory | Target projection binds their endpoints and distances |
| Target operation identities and dependency consumption | `product_bindings.py`, target emission/projection | Return actual bindings or local representation issues |
| Output values and missing inputs | The consumer calculating that quantity | Reports render the same result, not reconstruct eligibility |

### Proposed resolution of the two-phase intake issue

Retain the syntax-only tree and the existing vocabulary. Move invocation
interpretation into the single recursive semantic visit, before its exit context
is passed to the next sibling. The vocabulary returns operation/effect facts and
local issues; it does not mutate future branch decisions or visit children.
The recursive state owner applies control effects, then continues.

This replaces `interpret(empty callback) -> hydrate(saved contexts)` as a
production staging boundary. It is not a second traversal repairing stale
snapshots. Exact API and collector transaction changes require stage B review.

Atomic publication covers event IDs/products, captured definitions, buffer and
view registrations, and protocol declarations—not only an event list. Preserve
already captured immutable values; an unknown later effect does not retroactively
erase earlier work. Unknown storage/synchronization effects propagate through
their existing owners, not one universal new state interpreter.

## 3. Capability matrix

Paths in this section are relative to `src/tilesight_for_tilelang/semantics/`
unless stated otherwise.

| Area | What exists | Current boundary / required change | Disposition |
| --- | --- | --- | --- |
| Sequence and lexical nesting | `recursive.interpret` retains occurrence order; `sequence.compose` propagates region frontiers | Local gaps can still collapse enclosing summaries or stop hydration | Keep algorithms; local continuation replaces global stop |
| Known constant branch | Bindings can select a live arm and retain inactive syntax without work | Do not interpret inactive work as executed | Keep |
| CTA/loop interval branch | `domains.partition` handles comparisons of ranged variables to constants and Boolean combinations as exact disjoint boxes | Not an arbitrary predicate solver; `_consumable_branch` cannot emit general temporal partitions | Keep domains; add target selection consumer for represented cases |
| Branch control-state merge | `scalars.merge` preserves equal values at all exits | Unequal branch results used later are invalidated; no conditional scalar value is currently carried | Genuine interpretation extension, not gate deletion |
| Ordinary temporal loop | Symbolic axis identity, nested body, constant start/count in current context | `loop_axis` currently requires constant start/extent; unknown bounds retain syntax, not a known execution domain | Local bound issue; do not claim all dynamic loops supported |
| Invariant region loop dependence | `loops.close_loop` retains first entry, final exit and distance-1 RAW/WAR/WAW for supported invariant regions | Varying regions return `varying_loop_region_not_closed` | Keep invariant closure; varying closure is a separate missing capability |
| Affine cross-round address matching | `temporal.match_translated` derives bounded equal-image coordinate/ordinal relations | No production caller; does not select the reaching writer or close a loop | Retain mathematical helper/tests; integrate only with an explicit producer-selection design |
| Element-axis aggregation | `ElementLoopClassifier`, `aggregate_element_work` and `element_interchange` separate counting axes from temporal axes | Not every serial loop is an element loop; unsafe interchange stays unmodeled | Keep counting/reordering distinction, no blanket flattening |
| Tile access region | `regions.normalize`, intersection/subtraction and affine footprint helpers | Rectangular/contiguous supported images; arbitrary gather, nonrectangular domains, private frames and alias views have remaining limits | Preserve exact known regions; local access issue for the rest |
| Selected on-chip read | Expressions can retain `Q[i,k]` and a region such as `[0,64) x [k,k+1)` | `_element_access` requires full non-global coverage; `mapped_input_descriptor` accepts only full coverage | Remove whole-buffer admission by implementing exact selected-region representation |
| Scope entry/exit versions | Recursive summaries retain entry reads, last writers and nested identity in supported cases | `_mark_carried`/`_ssa` still use old flat/full-write decisions and can stop before target binding | Replace competing decisions; retain required carried/version transformations |
| Ordinary target order | `project_ordinary`, `ordinary_order.serial_order` resolve actual Sequence/serial Loop completion order and ordinal identities | Adds zero edges; a Pipeline's actor issue order is not completion; incomplete cells currently lose known relation consumption | Consume individual known relations; explicit edge lowering when structure does not already express them |
| WS role composition | Normalizer merges role loops with matching normalized counts | At most one temporal loop per role remains the agreed boundary | Preserve this deliberate scope limit |
| WS barrier handoff | Real barrier flips/relations are injected; multi-consumer contributions, slot/address/generation and initial state exist | New projector selects explicit root ARRIVE/mbarrier roles; implicit arrival, named barriers and some boundary cases still have other consumers | Preserve actual supported relations; consolidate consumers without treating every WS case as already migrated |
| Compiler pipeline plan | `protocols.compiler_plan_events` binds original statement occurrences; `verify_compiler_schedule` consumes stage/order, physical-to-logical epochs and finite-domain completion relations | Current consumer covers direct global-to-shared copies and synchronous GEMM in one known zero-based source loop, not arbitrary compiler-plan bodies | Preserve source coordinates and real inferred/explicit relations while replacing global exception admission |
| CTA dispatch/swizzle | `dispatch_projection.select_dispatch/project_dispatch` connects scoped metadata, final XYZ, split coordinates and work-unit order to official ExplicitOrder/cache; joint checks actual XYZ | Non-cluster launch mapping; even explicit unit cluster metadata is not equivalent to an ordinary launch; mixed/conditional/local scopes retain gaps | Keep exact coordinate transformations and consumer tests; local mapper issues must not be silently replaced with row-major order |
| Unknown call/effect | Source syntax and local diagnostic contracts exist | Vocabulary can abort hydration; precomputed control snapshots can become stale; ordinary `unknown_effects` is sticky across composition | Genuine local-effect/state-transfer work; not a try/except-only fix |
| Model/joint/report | Full examples use official Program/analyze and report formats; diagnostic snapshots survive several errors | `builder` and `joint` depend on global status/interruption; ordinary gaps are not all reflected in that status | Per-output state and actual executable target, not status-driven admission |

Additional intake boundaries are separate from ordinary structure: `capture.py`
currently requires one planned PrimFunc and one device kernel, and a successful
lowering snapshot. A source producing multiple launches is not handled by
removing a branch gate. Keep this visible as a capture/association limitation;
this stage does not implement multi-kernel analysis or silently choose a device
function. Capture accepts 0.1.12/0.1.14, but protocol handling is explicitly pinned
to 0.1.12; this audit and checkpoint use 0.1.12 only.

The missing implementations in this table are not proposed permanent rejection
rules. The deliberate WS composition limit, unavailable source inputs and model
scope limits must be distinguished from temporary parser/wiring defects.

### Official target capability checked at the pinned revision

In TileSight `modeling/program/contract.py`, the region union is
`Op | Sequence | Loop` (line 844); periodic loop bodies can use `Pipeline`.
There is no general source-language conditional region in this contract.
`Dependency`, `Carry`, `BufferSlots` and WorkGroup loop-count overrides exist.
The adapter must therefore express resolved source cases through supported
execution structures without changing order; it cannot simply forward an `if`.

`KernelBuilder.mapped` in `program/builder.py` accepts an index-map descriptor.
This is an available representation mechanism, not proof that TileSight recovers
arbitrary source addresses or accounts for every selected on-chip transaction.

## 4. Concrete examples for the boundary discussion

The examples below are illustrative pseudocode, not new catalog kernels.

### A. Ordinary sequence: no additional admission rule

```text
A[:] = x
B[:] = A[:] + 1
```

Known tile regions give RAW. If the actual official Sequence already expresses
completion-before-start, record that consumer rather than add a duplicate edge.
No global proof pass is necessary.

### B. Known iteration split: parsed, but missing target structure

```text
for k in range(4):
    if k < 2: F(k)
    else:     G(k)
    H(k)
```

The domain parser can distinguish `[0,2)` and `[2,4)` for supported expressions.
A correct serial representation preserves `F,H,F,H,G,H,G,H` and the state between
segments. It is not `F,F,G,G,H,H,H,H` or both F and G every iteration. A pipelined
version additionally needs its cross-segment relations represented; do not
assume splitting the loop preserves cross-boundary overlap.

### C. Conditional scalar state: a real interpretation gap

```text
if bx < 2: s = 1
else:      s = 2
read A[s]              # s is mutable local control state
```

Branch domains can be known while the subsequent scalar value is not retained:
current merge is equal-only. A future conditional state must preserve `(domain,
value)` alternatives through this use. Do not classify this as target-only.

### D. Invariant recurrence versus varying addresses

```text
S[:] = initial
for k in range(4):
    R[:] = S[:]
    S[:] = f(R[:])
```

Supported invariant region closure exists. Old shared/cross-scope checks may
still prevent target consumption. Conversely, `write S[k]; read S[k-1]` needs
varying-region producer selection and closure; the standalone affine matcher is
not that complete implementation. These must not share one generic diagnosis.

### E. Selected region versus full allocation

```text
for k in range(128):
    X[i,j] = Q[i,k]     # shared Q[64,128]; element axes i,j each have 64 lanes
```

The one-iteration selected footprint is 64 elements and the executed read count
is 4,096. Across 128 iterations there are 524,288 reads and an 8,192-element union.
These are distinct quantities. Full-allocation access is not a prerequisite to
valid interpretation. Loop-varying closure remains a different question.

### F. Unknown effects: continuation without stale knowledge

```text
S[:] = initial
unknown_call(...)
read S
S[:] = 0
read S
```

Retain the unknown call, all later syntax and independently known work. Do not
reuse the pre-call writer for the first read. A definite overwrite may restore
only the relevant storage region for the final read. Neither that overwrite nor
known surrounding work supplies the unknown operation's cost or sync effects.
Current sticky unknown state and pre-hydration snapshots need redesign here.

## 5. Proposed new output eligibility contract

The term "gate" means an individual consumer's ability to calculate a stated
output, not permission for a file or kernel to enter analysis.

No `supported_kernel`, `all_gaps_empty` or `ordinary_summary.complete` condition
controls the whole parser. Syntax collection and reports are not gated by unknown
operation semantics. Exceptions caused by software defects are not swallowed.

| Consumer/output | Actual inputs needed | If an input is unavailable |
| --- | --- | --- |
| Local arithmetic work | Operation semantics, dtype and relevant execution count | Retain expression/classification; numeric work unavailable for that scope |
| Local access/footprint | Storage identity, index image and active domain | Keep known work and raw symbolic access; mark only affected access quantity |
| Dependency relation | Endpoint identities and the corresponding data-version or synchronization relation | Retain known relations and the unresolved boundary; never infer independence from missing information |
| Target operation/region | A representation preserving active work, state and required relationships | Keep facts; mark target representation unavailable for that composition |
| Timing/schedule | Actual represented target, relevant costs/context and dependency inputs | Do not invoke analyze on a silently reduced target; affected predicted aggregate unavailable |
| Joint prediction | The representable target plus matched, usable observed quantities | Keep runtime observations independently; no guessed source semantics or dependencies |
| Report | Available facts/results and issues | Always render retained evidence when intake is available; never require a predicted latency |

Proposed shared result record (schema to approve before stage B):

```text
OutputResult
    quantity              e.g. work, access, dependencies, latency, timeline
    scope                 source/operation/loop/kernel identity
    status                available | incomplete | unavailable | not_applicable
    value                 the value/structure for that quantity, if available
    issue_ids             references to local issues relevant to this output

InterpretationGap         reuse the existing contract
    identity/source/scope/category/reason/affected_outputs
```

`incomplete` applies to a collection with known parts, e.g. a dependency list or
a work breakdown. A scalar total without necessary inputs is `unavailable` with
no number; known subtotals are separately named and scoped. `not_applicable`
means no such requested phenomenon (e.g. no periodic loop), not failed analysis.
`available` means computed under the documented modeling assumptions, not a
hardware-accuracy guarantee. Register-layout or optional cache details outside
the selected model do not automatically invalidate an otherwise defined result.

Consumers propagate missing inputs through their normal return values. Do not
build a separate global dependency engine for these status records. Retained
source trees/report payloads and executable target objects remain distinct.
No new backend partial scheduler is introduced in this stage.

### Internal errors and external execution failures

Duplicate occurrence IDs, inconsistent binding inventories and impossible
internal transitions remain implementation errors. Unavailable files, missing
environment, failed lowering or backend execution remain operational failures.
Do not re-label them as an incorrect kernel or hide them as a successful partial
result. Mathematical helpers may return unresolved rather than invent a region
after an unsupported arithmetic/alias transformation; that is not kernel validation.

## 6. Retirement manifest and replacement obligations

| Target | Action | What must survive |
| --- | --- | --- |
| `analyze._Walker.walk/_stmt/_branch/_for` and traversal-only helpers | Delete obsolete traversal and test-only entry paths after caller separation | Shared vocabulary, declaration, counting and access helpers still used by recursive intake |
| Two-phase empty-leaf interpretation followed by hydration | Replace production staging as proposed in section 2 | Single source occurrence identity, exact lexical contexts and atomic registration |
| `VocabularyAdapter.frame` global domain refusals; operation exception admission | Return local extraction issues for unresolved properties | Correct domain/count math; never interpret unknown participation as full execution |
| `RecursiveProgramInput.prepare` global `self.gaps` veto | Delete | Useful neutral facts, explicit missing target representation |
| `_consumable_branch` as a rejection switch | Replace with a real case-aware target consumer | Iteration order, activation and state merge, including surrounding operations |
| `_mark_carried/_ssa/_incoming_accesses` competing relation decisions | Retire writer/relationship decisions in favor of recursive state contracts | Necessary carried/version conversion and real target binding |
| Full-buffer-only `_element_access` / `mapped_input_descriptor` / access validation | Replace with the exact selected-region contract | Actual dtype, shape, storage alias identity, footprint/count distinction |
| `protocols.require/verify_effects` global unsupported-semantics exceptions | Consolidate into existing interpreters and their local projection results | Current supported queue, named barrier, compiler schedule and handoff relations |
| `copy_channels/verify_channels`, implicit fallback consumers | Retire duplicated selection/validation after their supported facts have an assigned sole consumer | Do not erase implicit-arrival or non-selected-case behavior by deleting fallback alone |
| `emit_program` pending-effect veto | Delete | Both protocol and ordinary attribution run; unknown required effects remain visible |
| `choices._visit`, `close_loop`, `ordinary_projection` whole-summary discard behavior | Retain interpreted local facts when neighboring portions are unresolved | Correct scope applicability and no tentative partial conjunctions |
| `sequence.compose` permanent global unknown flag | Replace with scoped unresolved state in the existing transfer contracts | Unknown effects must not be ignored; definite writes only restore their own region |
| `api.builder`, `joint.joint` status/interruption eligibility | Replace with actual input availability for the requested computation | Diagnostic subsets are not executable complete kernels; observation association remains checked |
| Public `refusal` orchestration and report assumptions | Replace with result/issue envelope, update readers | Capture/backend/internal failures and measured/predicted distinction |
| `ordinary_consumption.audit_ordinary_consumption` | Do not promote this test-only proof ledger into a new production gate | Reuse meaningful endpoint/operand assertions in product tests |

This is a removal manifest with obligations, not a promise to delete all named
modules. Functions mixing useful transformations and obsolete decisions require
separation. Stage B/C patches must identify the exact remaining callers; do not
delete `_Walker` wholesale while it owns the vocabulary.

## 7. Test ownership and retirement

The untouched checkpoint suite establishes history, not the final product
specification. Keep tests with real semantic content even when their current
assertion uses `Refusal`. Only obsolete behavioral requirements are retired.

| Test family / concrete example | Treatment |
| --- | --- |
| `test_sequence_transfers`, `test_loop_summaries`, `test_temporal_regions` numeric/region tests | Keep algorithms and counterexamples; explicitly label helper-only coverage |
| `test_temporal_regions::test_unique_writer_fixture_reaches_official_pipeline` | Keep as a hand-assembled target integration test, not production writer-selection evidence |
| `test_ordinary_wiring::test_existing_round_relations_reach_actual_serial_program` | Keep as projection of supplied relations, not proof that public loop closure generates them |
| Ordinary wiring identities, all builder sites, case/operand/CTA relations | Keep; no name-only joins or actor-issue-as-completion shortcut |
| `test_recursive_value_materialization`, `test_recursive_materialization_retirement` | Keep producer/use, alias, overwrite and scope semantics |
| `test_expression_domains::test_one_guarded_binding_cannot_be_reemitted_for_multiple_stores`, `test_guarded_and_legacy_consumers_cannot_share_a_definition`, old `observe(guarded=...)` exclusion | Retire old mutual-exclusion requirements; retain actual definition/use and evaluation-domain tests |
| `test_access_consumers`, `test_access_facts`, interrupted catalog captures | Split actual access/state assertions from global refusal behavior; partial access must not be conflated with silently clamping an out-of-range expression |
| Protocol/barrier diagnostics | Keep no-invented-edge, contributor, slot, parity, initial-token and ownership assertions; test scoped results separately from executable target availability |
| Compiler-plan binding/schedule tests and `test_cta_swizzle` / dispatch wiring tests | Keep actual source occurrence, epoch/distance, finite-domain, final-XYZ, split/work-unit and cache-order assertions; do not erase these production consumers when retiring global checks |
| `test_source_hydration::test_population_failure_does_not_visit_later_vocabulary` | Distinguish injected implementation exceptions (still errors) from local unknown semantics (must allow continuation); do not blanket-delete the test because it stops |
| `test_recursive_program` identity/inventory faults; foreign-context tests | Keep implementation invariant assertions; do not turn corruption into a local supported result |
| `test_analysis_progress` model/joint/CLI/report tests | Replace global interruption/status expectations with scoped results while retaining no-fake-schedule assertions |
| Entry/file/shape/environment/lowering failure tests | Keep operational/API diagnostics, not a kernel-validity checker |
| Four primary public-example tests | Keep real emitted work, relations, timing and JSON/HTML/CSV/Perfetto assertions |

Additional tests are needed for unequal conditional scalar merges, unknown-effect
continuation through addresses/conditions/loop headers, selective state restoration,
and case-aware target activation. These are new capabilities, not obsolete-test
cleanup. No tests are deleted in stage A.

## 8. Checkpoint verification and evidence

Clean native checkout:
`/tmp/capability-checkpoint-ea43e70.GId0pc` on `tileops-jp`.

- Exact HEAD bundle, no uncommitted local protocol-test migration.
- `results/checkpoint-manifest.json` records commit, source/catalog hashes,
  Python/TileLang/TileSight versions and all 273 unique case IDs.
- Environment and catalog compared against the historical manifest; preflight
  succeeded. GPU hidden; no NCU/CUPTI collection or device execution requested.
- Full suite: `results/checkpoint-tests.log`, `checkpoint-tests.xml`,
  `tests-exit-code`, UTC start/end records.
- Catalog: `results/coverage.log`, `results/coverage/`, `coverage-exit-code`,
  UTC start/end records. Four workers and 900-second per-case limit, as before.
- Both tasks are bounded by a 14,400-second outer timeout; timeout is recorded
  as incomplete verification, not a semantic failure or a pass.

The catalog run finished with exit code 0: **273 cases; 108 complete, 144 partial,
15 refused, 6 failed**. UTC start/end: `2026-10-21T02:23:39Z` /
`2026-10-21T02:39:09Z`, elapsed 930 seconds. This is a pre-change checkpoint.
Do not infer individual transitions from aggregate differences versus the
historical scans. The full suite remains in progress; do not call stage A fully
verified until its terminal results have been classified.

Previously completed, bounded evidence at this production checkpoint is retained
in `compiler-plan-occurrence-binding-plan.md`: 187 passed / 15 failed in related
regression, with the four public examples passing work/protocol digests, timings
and reports. All 15 failures reproduced on the unchanged parent. That is not a
replacement for the new full checkpoint suite.

The immutable four-example comparison is
`tests/fixtures/public-entry-baseline.json`, exercised by
`test_public_recursive_entry::test_public_four_examples_without_old_visitor`.
It freezes work/protocol digests and residency-1 predicted timings. The test
explicitly checks the reviewed GQA alpha-work correction before comparing other
fields; do not silently rewrite that baseline. These are regression observations,
not measurements or a claim of hardware prediction accuracy.

Static review records:

- `/root/barrier_handoff_plan_review`: PASS for the stage-A design/document;
  no approval to implement stage B and no native acceptance claim.
- `/root/barrier_handoff_code_review`: core findings and retirement/test matrix
  accepted; requested compiler-plan and CTA-dispatch production capabilities are
  now included above. Reviewers made no production changes or native test runs.

## 9. Approved discussion decisions

1. Approve quantity/scope-based output eligibility rather than a new global gate.
2. Approve invocation effects entering the single recursive state transfer before
   subsequent contexts are fixed; do not patch continuation around stale snapshots.
3. Separate missing consumers from missing interpretation. General conditional
   scalar merge and varying-region loop closure are real extensions; decide their
   staged scope explicitly instead of claiming they disappear with old checks.
4. Retain the deliberate WS composition boundary and document the narrower current
   barrier-projector coverage without turning each unhandled case into file refusal.

The user approved these directions on 2026-10-21, including recording temporary
gaps and progressively removing their corresponding restrictions. There is no
new all-gaps-empty gate. Next: a concrete stage-B plan, independent review, then
implementation and code review. No production commit or push is implied by the
document approval. Native checkpoint verification remains separately tracked.
