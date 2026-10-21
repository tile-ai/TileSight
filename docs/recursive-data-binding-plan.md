# Recursive Data Binding and Single Evaluation

Status: capture-time materialization, actual use links and physical/logical
coordinate restoration are committed through `048946b`. The independently
approved old group-engine deletion passed native regression and final independent
code/evidence review; this bounded retirement slice is ready for commit.
B2.2a and the parent coverage goal remain incomplete; later selected on-chip
reads and other explicitly recorded projection gaps are not covered by this
retirement slice. Sections below retain the staged design and evidence history.
Parent: `structured-element-projection-plan.md`, B2.2.
Starting checkpoint: `18b1e76`.

## Purpose and observed boundary

The recursive interpreter already records lexical definitions and their frozen
contexts. The public vocabulary currently registers a binding as a zero-product
event. `consume_bindings` accounts for control/address/effect uses, but not data
evaluation. Consequently, GroupNorm's `v = cast(x[bx, j]) - shift[0]`, used by
both `centered_row[0, j] = v` and `squares[0, j] = v * v`, remains a local gap.
Inlining the expression at both stores would double its evaluation and would
not preserve a captured load across a later write.

This change gives the existing binding invocation its real work products and
connects its consumers. It does not add another structural interpreter, perform
global candidate-writer proofs, or use source names as dynamic identities.

### Reviewed implementation slices

B2.2a implements occurrence/witness identity, event lifecycle, actual computed
values or global loads, literals/aliases, lexical children, and same-coordinate
operand links. The frozen no-affine GroupNorm binding above belongs to this
slice: subtraction naturally produces a captured result. A planned-IR probe
confirmed it is the only lexical binding in that case; only an end-to-end run
can establish that the complete case is recovered.

B2.2b covers a pure on-chip load with no computation that naturally creates a
new value. Its target-version representation requires a separate read-only
probe and reviewed contract before implementation. B2.2a does not claim this
case is supported. B2.3 quotient images remain a separate work item.

## Single chain and internal contracts

1. Interpret the statement tree once, as today.
2. Inspect interpreted invocation snapshots and their `BindingOutput` witnesses
   to classify uses. Inspect expression operands, not control flow again.
3. Hydrate bindings and ordinary leaves in the existing recursive order.
4. Aggregate element coordinates and project source products in that same order.
5. Use the existing ordinary dependency, Program and report consumers.

Use three internal records, colocated with the existing definition contracts:

| Record | Contents and ownership |
| --- | --- |
| Definition occurrence | Invocation token, original variable, immutable definition witness, source, effective domain, data/address/control use roles. |
| Produced value | Occurrence token, typed opaque symbol, logical buffer or inline scalar, producer event/product keys, capture-time access facts. |
| Value use | Consumer event/product key, exact occurrence token and witness, operand slot, coordinate correspondence. |

Assign invocation tokens during an identity-only traversal of the interpreted
tree; do not derive them from `SourceRef`, printed variable names or expression
equality. Event IDs become available during hydration and are attached then.
Repeated invocations of one source variable must retain distinct entries.
Resolution starts from the consumer's captured definition witness. Ambiguous
or missing ownership remains an explicit localized projection gap, not a
whole-function admission test. Do not silently substitute an equal expression.

`DefinitionProjection` becomes the single opaque-operand registry. Replace its
Var-keyed ownership map with occurrence/witness entries; `for_context` resolves
the definition actually present in that context. An original variable alias
with the same parent witness and dtype reuses its parent's logical value.
An address-only integer binding continues through the existing context path.
Mixed data/address uses retain both views: opaque value for work, original
captured expression for addresses. No arithmetic re-evaluation at a data use.

## Event lifecycle and lexical children

Extend hydration with a binding callback alongside the existing leaf callback.
A binding invocation has exactly one event: reserve, validate/extract its
expression, append products, finish, attach to the binding node, then descend
into its children. Do not additionally register it in the zero-product scope
hook; declaration/block hooks remain product-free. An inline scalar or alias
may have no products, but must have an explicit consumed-value record.

Both statement-form bindings and bindings with lexical bodies use this order.
`ordinary_input.element_region` currently rejects a product-owning node with
children. Replace that specific limitation with ordered projection of the
node's own product group followed by its already interpreted children. Preserve
the original node and occurrence identity in source evidence. Do not move the
definition after its body, duplicate the body's products, or erase child gaps.
Extend the ordinary completion vocabulary for synchronous binding-owned
load/compute products; do not relabel binding events as stores.

## Value work and accesses

Refactor the reusable expression materialization code into one invocation-local
engine in `materialization.py`. The existing global operand extraction,
registered operation counting, access validation and target-store/reduction
construction remain shared helpers. The new API consumes a captured expression
context, effective lanes, existing produced operands and the current output
list; it does not inspect ancestor TIR to infer execution again.

Factor the expression side of `_elementwise` so a binding and a store use the
same workload vocabulary. Keep destination mapping/reduction handling in the
store path. Stores with no data-binding references must retain their existing
workload and access outputs. Do not create a second expression counter.

- Determine the produced logical value's shape from its effective evaluation
  coordinates, not from one selected destination buffer.
- Resolve addresses with the original invocation context. Opaque value symbols
  must never enter index normalization or input-content substitution.
- Use `_element_operand` for physical operands, including on-chip reads already
  supported by the vocabulary. Preserve original storage and source address
  identity in capture-time facts. A compute result is a fresh logical value;
  later writes to its inputs do not overwrite it.
- Global loads are emitted at their definition point, once per actual evaluation.
  Do not share their temporary buffer merely because a later load has the same
  printed buffer name. Existing physical-storage WAR/WAW remain visible.
- Existing produced operands are real inputs to subsequent compute/store
  products, not just substitutions that make arithmetic counts look correct.
- Plain aliases have no new evaluation. Literal scalar values may be inlined
  without artificial work. A source load is not a literal, even if supplied
  input contents make its value known.
- Pure on-chip load captures must preserve the captured version. Before coding
  that case, verify whether the existing neutral/official value representation
  can bind a read version without inventing an extra timed move. If it cannot,
  amend this target contract under review; neither alias mutable storage nor
  introduce an arbitrary copy cost.
- Unknown/effectful expressions retain their source-local diagnostics. This
  work does not declare unknown calls pure or omit unaccounted evaluations.

First implement the already representable same-coordinate element domain.
Selected branches use the interpreter's effective domains. Equal shapes alone
do not establish equal activation or coordinate ownership. Cross-domain value
reuse remains in the parent gap inventory until its target mapping is supplied;
it is not a reason to reject unrelated scopes. Temporal axes remain symbolic.

### Definition-time expression domains versus value-use domains

The old `expression_domains.DefinitionConsumers` gate observes definitions from
`_elementwise` and from `_validate_site/_external_definition_use`. It must not
mistake a use of a produced value for another evaluation of its original
expression. The producer performs the original eager/lazy expression-domain
validation and workload accounting at capture time. Consumers validate their
actual value links, effective domains and coordinates without reevaluating the
producer expression.

Replace the old repeated-evaluation observation only for the exact witness
whose producer and use are both accounted for. Do not disable `observe` globally
or exempt other definitions merely because they appear in a registry. Preserve
the existing protections for unmaterialized or unlinked definitions. A narrower
consumer guard cannot rescue an invalid access at definition time. Conversely,
a valid materialized guarded value can have multiple uses without reexecuting
its guarded expression or triggering the old repeated-evaluation restriction.

## Downstream consumption and reports

`recursive_bindings` must account for data bindings using actual producer/use
records, while retaining its existing control/address/effect accounting. A
binding's data products are consumed through the same source product ledger
as stores. An event with products is not automatically evidence that all uses
were linked. Every active use needs either its value link or its existing
structural/address/effect consumer. Inactive uses stay explicitly inactive.

Expose producer and consumer keys in recursive diagnostics, and preserve them
through ordinary dependency projection. Check the real Program operands and
ordinary consumption records. Binding sources remain report provenance; this
does not create a second public report schema or an alternate analysis mode.

## Retirement in the same implementation

The old group preflight/publish materializer is only used by development tests;
the public recursive path does not call it. Replace, do not keep, that route.

- Remove `prepare_materialization` / `publish_materialization` and the old
  whole-group ownership/materialization records once their tests are migrated.
  The existing global-load/compute/alias/diamond/interleaved positive tests are
  B2.2a acceptance obligations. If an existing positive case actually needs
  B2.2b, retain its test and postpone the affected retirement; do not relabel
  the case as a passing gap-only test or silently drop its capability.
- Retire `DefinitionInventory.prove`, group `candidates`, and their private
  whole-function hazard/one-destination admission machinery. Retain only the
  source-use inventory needed by actual invocation consumers.
- Replace `_parallel`-override test harnesses with the real recursive public
  entry. Preserve tests for single evaluation, alias identity, addresses,
  write-after-capture and workload; do not turn positive tests into gap tests.
- Migrate obsolete global-rejection expectations into semantic outcome checks:
  a later global write is not itself a reason to reject a captured value.
- Bulk retirement of the old structural visitor remains separately reviewed;
  no production fallback to its methods is introduced here.

## Verification and commit gate

Native tests, not dependency-skipped local results, must verify:

1. One load/compute definition used by two stores; exact work once at definition.
2. Alias chains and nested lexical bodies; no duplicate events/products.
3. Two physical inputs with structurally equal printed loads remain distinct.
4. A captured value used after a write; source read/write and value dependencies
   retain the actual order and producer. Test RAW, WAR and WAW consumers.
5. Nonzero lane origins, repeated source/Var with distinct witnesses, inactive
   branches, selected activation and temporal symbolic coordinates.
6. Mixed address/data use and explicitly supplied input contents; no lost load.
7. Unknown/effectful expressions and incomplete child scopes retain diagnostics.
   Also verify invalid definition-time reads cannot borrow a consumer guard,
   and a valid produced guarded value is reused without duplicate evaluation.
8. Real Program/analyze for the frozen no-affine GroupNorm, plus the affine
   case as a diagnostic check. Quotient-image work belongs to B2.3 and must not
   be silently implemented here.
9. Four primary examples retain frozen work/protocol/timing and all reports.
10. Migrated ownership/materialization tests and source/ordinary identity tests.

Independent plan approval precedes code. Independent code review and native
verification precede the commit. Report exact recovered frozen cases, not an
inferred new whole-catalog success count. The unchanged final 273-case scan
and full suite remain mandatory for the parent goal.

## Independent plan review

The reviewer accepted the single-chain design in principle, requested the
explicit B2.2a/B2.2b split and the `DefinitionConsumers` migration contract above,
and confirmed the no-affine GroupNorm input does not depend on B2.2b. The second
review approved B2.2a after these amendments. No implementation is approved for
B2.2b or B2.3 by this review.

## Binding lifecycle foundation checkpoint

The single recursive entry now passes a dedicated binding callback. A binding
keeps its definition-time `DomainMeasure`, owns exactly one finalized event,
and is hydrated before lexical children. The vocabulary's product-free scope
hook no longer owns binding registration. Existing definition witnesses are
recorded, not reconstructed or re-evaluated. A malformed internal callback
cannot attach multiple events or an unfinished event as a complete occurrence.

Element projection can consume a binding's synchronous load/compute products
before its lexical body. Source event/product keys remain exact; a child gap,
effect, async product or source-store product preserves the original region
instead of committing a partially projected body. The projection tests use
real native Bind witnesses with explicit product fixtures; they do not claim
that production data-value materialization has already been implemented.

Native runs (fixed TileLang/TileSight, GPUs hidden):

- `/tmp/b22-binding-lifecycle-r2.yrtM6n/binding-r2.xml`: 73 passed,
  203.12 seconds. Includes four primary examples with frozen
  work/protocol/timing and JSON/HTML/CSV/Perfetto checks.
- `/tmp/b22-binding-projection-r3.m1t1M4/projection-r3.xml`: 92 passed,
  42.57 seconds. Adds the new ordinary projection branch and role/ordinary
  regression tests.
- `/tmp/b22-binding-projection-r4.FgrHSi/projection-r4.xml`: 74 passed,
  5.10 seconds. Final stronger projection fixtures cover one/two products,
  lexical children, precise key order and all retained-gap counterexamples.
- Local dependency-limited suite: 240 passed, 747 skipped, 2.69 seconds;
  these skips are not native validation.

The initial native run exposed missing binding domain measures; that implementation
error was corrected before the passing runs. Final local/remote SHA-256 hashes
match for all eight changed production/test files. Independent code review
approved this bounded foundation checkpoint, not complete B2.2a.

Next: occurrence/witness value registry, shared expression materialization,
actual producer/use evidence and guarded-evaluation consumer migration, followed
by retirement of the superseded group materializer and its test injection.
GroupNorm recovery and complete B2.2a acceptance remain unproven.

## Value-materialization candidate and review findings

The current candidate adds occurrence/witness-owned values at binding events,
uses the same expression materializer for captures and stores, and records
actual consumer product keys. Global loads receive distinct capture-time
temporaries. Aliases share the original value identity; work counting preserves
physical buffer identity rather than alpha-renaming distinct memory inputs.
Conditional expressions in data definitions remain data uses, not structural
branch consumers. Source/work facts are not replaced by dependence-only views.

The r6 targeted native run produced 85 passes and three failures in 21.95 s
(`/tmp/b22-values-r6.iVCFE4/values-r6.xml`). All three failures concerned old
intermediate shape expectations for the fixed All/Any/CountNonzero cases.
Their recursive representation retains the source two-iteration leading loop
and materializes each binding per iteration. The test migration must validate
the two capture stages, per-operation-class work summed across both rounds,
accumulator recurrence, final reduction, and total input traffic. Merely
changing `(2, 64)` to `(64,)` is insufficient.

Independent r6 review also found two real correctness gaps:

1. Individual guarded-domain injectivity does not prove safe statement-wise
   grouping. Disjoint halves of `i % 8` can access the same locations at
   different lane coordinates. The candidate now checks a common full-axis
   mapping for potentially conflicting accesses. This widened view is used
   only to establish lane identity; actual access images and work stay guarded.
2. An exact aggregate image must not retain predicates on eliminated lane
   coordinates in its dependence-only clone. Otherwise ordinary analysis
   cannot recover load-to-compute RAW. After exact image construction, only
   pure eliminated-coordinate predicates are discharged from the clone.
   External predicates are retained; mixed predicates that cannot be projected
   remain a local gap. Original access evidence, work, and reports keep their
   predicates. Tests inspect `summary.local_complete` and the specific RAW
   endpoints, not just the top-level aggregation gap list.

The initial standalone probe in this round loaded the environment's installed
adapter and is invalid evidence. Subsequent probes explicitly select candidate
`src` and assert the imported module path before collecting any result.
Candidate r6 reports complete public analysis for the fixed no-affine GroupNorm
and the three guarded-read cases, but this is not a new whole-catalog count or
a claim that all ordinary-dependence obligations are closed. Final candidate
tests, code review, old materializer retirement and the full frozen scan remain
required.

### GQA count correction discovered by the primary regression

Candidate r7 passed 130 of 131 targeted tests in 235.98 seconds; the only
failure was the frozen GQA work digest. Source-level comparison isolated the
change to the two `alpha` updates:
`exp2(previous_max[i] * scale - current_max[i] * scale)`.
The old structural-equality CSE merged the two multiplications even though
the buffers have distinct physical identities and `current_max` is updated
after its previous value is copied. The corrected per-element work is one
multiply, one FMA and one exp2, rather than one multiply, one subtract and one
exp2. Independent native review reproduced both counts by changing only the
equality function and approved the correction.

Both changed operations execute 65,536 times over 64 elements. Their useful
FLOPs therefore increase from 12,582,912 to 16,777,216 each. Issue counts do not
change. The candidate GQA latency remains exactly 0.0004483431869327951 seconds
and the protocol digest remains
`b2e1c8f42071051924b2f91f8ce729df962e50087e85c80c1a6275f6aa656860`.
JSON/HTML/CSV/Perfetto were generated at
`/tmp/b22-values-r7.XSky4z/gqa-b22-evidence/`.

The frozen fixture is not rewritten. The primary test asserts the two exact
corrected operation-class counts, reverses only this documented historical
FLOP delta in its comparison copy, then checks the unchanged historical work
digest, protocol digest and latency. The published report retains the correct
new counts. This is a documented semantic correction, not a general relaxation
of the no-regression gate.

The r7 independent code review approved the guarded-domain fixes and actual
source-to-target dependency consumption for basic, diamond, alias, load,
identity and overwrite tests. Any/CountNonzero totals were independently
compared to `113b992`, including reduction operations, and were unchanged.
The r8 expanded run passed 320 tests and failed one migrated test because it
looked up product keys on the pre-projection node rather than the source
inventory; that test is being corrected to inspect the actual inventory key.
No production result is claimed from this failing test assertion.

The final r9 candidate passed all 335 tests in 270.38 seconds
(`/tmp/b22-values-r9.2saMb8/values-r9.xml`). This includes the four primary
examples and their JSON/HTML/CSV/Perfetto bundles, the explicit GQA count
correction, and unchanged primary protocol/timing comparisons. SHA-256 hashes
match between the remote candidate and all 20 changed/new local production and
test files. Independent code review approved this bounded capture/use
checkpoint. It is not full B2.2a acceptance or a new full-catalog result.

### Reviewed retirement boundary

The next checkpoint must retire the superseded group materializer, rather than
leave two value-materialization authorities. Independent plan review identified
the following obligations to migrate before removing its tests and APIs:

- Preserve actual producer ownership for every synthetic read and dependency
  ordering across capture, overwrite and later reads.
- Cover parameter-inline roots, binding/store/alias/store order, distinct
  same-named variables, supplied symbols and changed or missing witnesses.
- Preserve physical thread-by-serial coordinates (`128*c + tx`, not an
  execution-row-major replacement), original index aliases and real index-table
  loads even when input contents are known.
- Exercise identity, cast and pure-load captures through official analysis,
  checking real stores, traffic, costs and sequence ordering.
- Retain real BatchNorm producer-work assertions and Mamba identity/use gap
  assertions through the recursive entry, without legacy visitor injection.
- Retain alias, partial-write, cross-lane, unknown-effect and predicate
  obligations; retire old blanket write/scope/multiple-consumer admission rules.

After these migrations, delete `prepare_materialization`,
`publish_materialization`, the projection constructor's old plan-loading path,
`DefinitionInventory.prove/candidates` and their exclusively used helpers and
contracts. Keep recursive definition/scope tests, use-role inventory,
`terminal_uses`, `uses`, `incomplete`, and the produced-value/use contracts used
by the current interpreter. Audit production, tests and subclass overrides
before deleting any bookkeeping. This retirement is required follow-up work,
not optional cleanup or a claim that B2.2a is already complete.

### Retirement migration findings and approved restoration increment

The native retirement r1 run (`/tmp/b22-retirement-r1.GMkl0M/retirement-r1.xml`)
passed 41 tests and failed two previously supported positive obligations.
These are implementation gaps, not reasons to retire the obligations:

1. A serial loop containing bindings and multiple stores is classified temporal
   by the old single-terminal-store classifier. With `128*i + tx`, capture
   then covers 128 elements instead of the joint 256-element domain. The real
   BatchNorm producer also fails before its previously observed selected-read
   limitation. Extend the existing read-only classifier to summarize transparent
   structured element bodies. Each store must vary with its own ancestor serial
   axes; every original binding/store read must be compared with every
   destination for recurrence and compatible-view identity. Do not evaluate
   internal aliases, branches or effects a second time. Unresolved candidates
   remain temporal; the recursive interpreter still owns their semantics.
2. A non-reduction arithmetic store into shared memory becomes a Compute whose
   official internal memory traffic is unknown, not zero. It has no separate
   Store or SMEM write service. This is a representation/cost correction beyond
   the earlier promise to preserve stores without binding references. Apply it
   uniformly to shared/shared.dyn destinations: compute into a fresh logical
   register value, then an ldst move to the physical destination. Both products
   belong to the original store event; only the move owns the physical write.
   Keep arithmetic, dtype, activation and operand mapping; identity stores,
   global/register outputs and reductions keep their existing paths.

Independent plan review approved the bounded classifier change and required the
shared-write correction to be explicitly scoped as above. Before committing,
review both implementation and native evidence. For thread-by-serial accesses,
interchange injectivity must include actual participating thread coordinates
from access facts, deduplicated with element axes; not the declared CTA size,
and not only coordinates present in the address. Explicit parallel logical
lanes must not acquire an extra physical-thread multiplier. Conflicting maps
also require matching physical participation.

Acceptance includes physical-coordinate and BatchNorm producer recovery;
cross-statement recurrence, alias views, repeated physical writes, effects and
pipeline counterexamples; shared and shared.dyn arithmetic/identity/in-place
stores with one physical write per source store; and actual official operand
and dependency consumption. Compare all four primary examples by arithmetic,
movement, protocol endpoints, residency and latency. Any newly measured shared
write cost must be isolated and documented, not hidden by changing frozen
digests. Mamba and known index-table-load gaps remain separately accounted.

The r3 native checkpoint passed 152 tests, including the four primary examples'
fixed-residency workload, traffic, protocol, timing and report comparisons. Its
remaining positive failure was an omitted indexed projection for an arithmetic
capture: a logical register shaped `(128, 2)` is consumed by a physical store
shaped `(256,)`. The reviewed correction records the capture's actual active
lane coordinates, with point extents of one and unchanged full-domain counts.
It does not reuse the physical input address as a register address, change
`mapped_inputs`, weaken validation, or change the generic logical-access helper.
The repeated-write negative test already reached the intended diagnostic; only
its expected message needed correction. This checkpoint is not retirement
completion or full-catalog acceptance.

### Restoration checkpoint validation

The production implementation was unchanged between r4 and r5; r5 only fixed
three new test-helper assertions (do not rebind an existing TVM range; consult
the collector's finalized product table rather than a nonexistent event field).
All five changed production files were SHA-256 matched between the local
worktree and the native r5 candidate.

| Native evidence | Outcome | Scope |
| --- | --- | --- |
| `/tmp/b22-retirement-r4.qZPMvr/retirement-r4.xml` | 166 passed, 3 test-helper failures; 378.05 s | Recursive materialization, element domains, four primary examples and default-residency example tests |
| `/tmp/b22-retirement-r5.DqGZHO/retirement-r5.xml` | 43 passed; 20.22 s | Corrected migration tests, logical/physical coordinates, real BatchNorm and Mamba obligations |
| `/tmp/b22-retirement-r5.DqGZHO/retirement-related-r5.xml` | 230 passed, 5 existing fixture failures; 191.31 s | Related binding, work, expression, element-product and access tests |
| `/tmp/b22-restoration-control.2OSLYz/control.xml` | 10 passed, the same 5 failed; 2.46 s | Control restored all five production files and the affected test file from `0320b48` |

The five existing failures are `test_target_mapping_does_not_borrow_another_same_source_invocation`
and the four `test_real_official_sequence_consumes_exact_products` variants in
`test_element_product_projection.py`. Their manually assembled Program fixtures
omit original source-product metadata and report `source_ordinal_missing`.
They remain a separate fixture-migration obligation; no validator was weakened
and these failures are not reported as passing.

All four primary fixed-residency workload/traffic and protocol digests, timing
comparisons and JSON/HTML/CSV/Perfetto checks passed. Default-residency example
tests also passed. The shared-write correction introduced no new changes to
those four examples; the explicitly documented earlier GQA arithmetic correction
remains in force. The real BatchNorm prefix now preserves one `sc` capture and
two consumers, with four loads, two computations and two physical shared writes.
Its later selected-read gap and Mamba's selected-read gap remain unresolved;
fragment pricing is not a complete-kernel latency claim.

This is a restoration checkpoint before removal of the old group engine.
Retirement of that engine, remaining fixture migration and final unchanged
273-case acceptance are still required.

### Old group-engine removal plan

At `048946b`, production constructs `DefinitionProjection()` without a plan and
materializes through `VocabularyAdapter.binding/leaf`. The only callers of
`DefinitionInventory.prove`, `prepare_materialization` and
`publish_materialization` are the two legacy development test modules.

Removal scope:

1. Delete the group-plan constructor path, group ownership proof, group
   materializer/publisher and their three plan/step contracts. Retain actual
   capture/use contracts and the common expression materializer.
2. Reduce `DefinitionInventory` to original use-role and incomplete-metadata
   inventory. Retain alias parent chains, unknown-call operand roles and every
   original address/predicate/metadata use. Remove unused group candidate,
   write-hazard, allocation-dominance and ordering bookkeeping. This inventory
   must not decide program order or create target products.
3. Remove the two development test modules that invoke the retired engine,
   only after their live obligations below are covered. Add direct use-role
   inventory tests and test that loss of one actual captured-value consumer
   remains a localized consumption gap.
4. Migrate the five already reproduced element-product fixture failures by
   supplying actual original source-product records, not weakening official
   endpoint validation. Retain all deliberate ordinal/missing/reverse mutations
   and cross-invocation isolation assertions. Inspect the exact current
   source/target binding contract before selecting the fixture update.
5. Run native recursive/materialization/access/role regressions and four main
   examples, then independently review code and evidence before committing.
   No production behavior change is intended in the deletion slice. Full-suite
   and catalog acceptance remain later goal gates.

Legacy-test obligation mapping:

| Retired test group | Maintained monitoring |
| --- | --- |
| Single evaluation, alias/diamond, literal/parameter, same-name identity | `test_recursive_value_materialization.py`, `test_recursive_materialization_retirement.py` |
| Producer before consumers, interleaved alias, overwrite stability | Actual capture/store event ordering, `test_overwrite_retains_physical_war_raw_and_official_sequence_order`, `test_later_read_of_same_physical_input_cannot_overwrite_captured_value` |
| Physical thread/serial coordinates and shape changes | `test_physical_lane_coordinates.py`, capture logical/physical region and official mapped-input tests |
| Source index aliases, known input contents/index tables | Original-index and real-load retention tests in both recursive materialization modules |
| Physical read identity/CSE | Distinct-buffer and same-buffer sqrt/multiply cases in recursive value/materialization tests |
| Actual official stores and costs | Recursive identity/cast/load tests and uniform shared/shared.dyn store tests |
| BatchNorm producer and Mamba residual gap | `test_recursive_catalog_captures.py`; complete prefixes are not full-kernel claims |
| Missing/forged witness, scope/participant/guard changes | Recursive definition-identity, binding-consumption and registry tests |
| Extra non-value/external/opaque uses | Retained original-use inventory plus recursive binding consumption; do not hide extra uses behind two successful consumers |
| Whole-function global-write/branch/parent-loop prohibition | Retired policy, replaced by actual capture-time values and recursive order/activation; no equivalent blanket prohibition |
| Selected/partial writes, recurrence and aliases | Structured element interchange, exact access images and physical lane conflict tests; preserve local unsupported cases, not the old group admission policy |
| Single-consumer non-admission and canonical same-map admission | Retired engine-specific policy; recursive single-consumer captures and actual mapped-input checks are authoritative |

The old ownership/projection test names are not public API. Deleting their
implementation does not retire the `uses`, `terminal_uses` or `incomplete`
contracts used by the live interpreter. No compatibility alias or fallback to
the old group mechanism will be left behind.

### Group-engine retirement verification

The deletion candidate removes the old group admission/projection constructor,
materialization preflight/publisher and their three plan contracts. Actual
capture-time materialization and value-use links are unchanged. Original-use
inventory keeps alias parents, unknown-call arguments, call annotations,
BufferLoad predicates, buffer metadata and localized unexamined metadata.

The two old-engine test modules are removed only after migrating the useful
obligations listed above. A new three-consumer test removes one real consumer
link while preserving the real producer, source products and the two other
links; the missing use remains a localized binding-consumption gap. New inventory
tests assert the original reference roles directly. These are not tests of a
replacement whole-function admission gate.

The five prior element-product fixture failures are resolved by passing the
actual finalized collector events into `Program.source_events` alongside the
existing source-product bindings. Endpoint validation is unchanged. Deliberate
ordinal, missing-target, reversed-order, missing-source-event and cross-invocation
mutations still diagnose their specific missing or invalid mapping.

| Native evidence | Outcome | Scope |
| --- | --- | --- |
| `/tmp/b22-group-retirement-r1.1P4tcI/group-retirement-targeted.xml` | 55 passed; 2.87 s | Original-use inventory, element-product fixture migration, actual capture/store retirement obligations |
| `/tmp/b22-group-retirement-r1.1P4tcI/group-retirement-regression.xml` | 557 passed; 578.14 s | Recursive domains, values, selectors, scalar state, WS, source identities/scopes, physical lanes, accesses, expressions, four public examples/report bundles and default-residency examples |
| `/tmp/b22-group-retirement-r2.zTQWzp/group-retirement-additional.xml` | 178 passed; 4.36 s | Stronger specific-diagnostic assertions, structured elements, participation/work, element classification/images and operation effects |

These are overlapping runs, not an additive unique-test total. Neither run
skipped native requirements. The r2 production files are identical to r1; only
test assertions and documentation changed. All three changed production files
were SHA-256 matched to the local candidate. Local compileall and diff whitespace
checks passed; they do not replace native testing.

The four fixed-residency examples retain the reviewed work/traffic, protocol
and timing comparisons and generate JSON, HTML, CSV and Perfetto. The earlier
explicit GQA arithmetic correction is still tested against the immutable
historical fixture. No new timing change is attributed to this deletion.

Independent final code/evidence review passed after checking deletion callers,
remaining inventory consumers, migrated obligations and native outcomes. This checkpoint does
not retire the remaining structural visitor or establish full-suite/catalog
acceptance. The unchanged 273-case final scan remains required by the goal.
