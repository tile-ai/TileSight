# Obsolete Structural Visitor Retirement

Status: independently reviewed implementation plan; public cutover verification
and classification of the full native candidate precede implementation.
Parent: `recursive-public-entry-plan.md`.

## Objective and boundary

Delete the replaced structural visitor from `semantics/analyze.py` after the
public-entry cutover. Retain its shared operation vocabulary until relocation
can be performed without changing semantics. Do not keep an old-parser mode,
test-only production fallback or executable reference implementation.

Tests must exercise the same recursive interpreter used by the public entry.
Migration preserves semantic inputs and assertions about values, participation,
work, accesses, ordering, effects and provenance. A test of an obsolete refusal
is replaced by a positive semantic assertion only when the new interpreter
actually supports that input. A remaining gap is explicit, never equivalent to
zero work or a complete prediction.

## Shared test entry

Extract the thin test utilities already used by `test_vocabulary_adapter` into
a shared test module where required to avoid circular test imports. They call
`collect_source`, `VocabularyAdapter` and existing aggregation/projection; they
do not interpret expressions, reconstruct control flow or emulate the old
visitor output. Pure recursive structure/state tests may call `interpret`
directly with a recording leaf callback.

Thread participation is expressed by actual test IR launch/branch nodes, not
by setting an old walker actor argument. Scope-exit state is observed by a
following IR use, not by expecting the caller's initial context to mutate.
Loop coordinates remain symbolic within their owning temporal scope.

## Migration groups

| Tests | Retained semantic obligation | New observation point |
| --- | --- | --- |
| Structural tree and thread domains | Child order, inactive arms, exact nested/complement domains | Recursive nodes, leaf invocation order, effective domains |
| Branch and loop contexts | Lexical values, scalar state, recurrence, entry/exit ownership | Node entry snapshots and following uses |
| Access facts and expression domains | Storage identity, bounds, access shape, predicates, participation, work counts | Actual hydrated products and access facts |
| Source events, effects and provenance | Occurrence identity, operation ownership, ordering, declared scopes, pending effects | One source collector and retained recursive tree |
| Ordinary coordinates | Source loop to neutral loop correspondence | `lower_program` loop occurrences |
| Store work boundary | Work extraction does not mutate control state; state updates have one owner | Shared `_store_work` and recursive scalar state |
| Definition materialization and ownership | Single evaluation, alias/write boundaries, coordinates, work and publication lifecycle | Recorded bindings, invocation frames and actual materializer records |

Do not merely change expected event counts to match the implementation. Repeated
source positions must remain distinguishable and all real products/effects must
be accounted for. Keep tests of the shared expression/access/materialization
helpers that are independent of the retired traversal.

## Materialization boundary

Existing BatchNorm tests override `_parallel` to inject materialization that the
old public entry did not perform. Such test behavior is not a public feature to
preserve through a second interpreter. Reconstruct test materialization inputs
from recorded binding definitions and effective invocation contexts; do not
publish new products onto an already finalized event.

Preserve the real BatchNorm and Mamba inputs and their materialization semantic
assertions. If public materialization still lacks an implementation, report it
separately; replacing positive work/alias assertions with only a gap assertion
does not satisfy test migration. A required materialization implementation is
a separately reviewed slice rather than an unreviewed side effect of deletion.

## Production retirement

After caller verification, remove `walk`, `_stmt`, `_interpret_stmt`, `_branch`,
`_if`, `_predicated`, `_attr`, `_for`, `_slot_select`, `_block_realize`,
`_bind_launch`, `_trips`, `_thread_domain`, `_thread_interval`, `_evidence_loop`,
`_store`, `_element_body`, `_element_nest`, `_carried`, `_reads_other`,
`_parallel`, `_flatten` and `_flatten_impl`, plus exclusively owned imports.

Keep `_environment`, registry/access helpers, collection/event helpers,
`_validate_site`, expression/store checks, block declarations/predicates,
`_control_store`, `_store_work`, `_evaluate` and other called vocabulary helpers.
Keep `semantics/loops.py` helpers used by recursive scalar/write/escape analysis;
retire `LoopState` only after verifying its callers are gone. Keep the existing
normalizer, SSA, reroll and target barrier handling where still in use.

## Gates and evidence

1. Independently review this plan and the exact caller inventory.
2. Migrate semantic tests in bounded groups; run native tests for each group.
3. Delete the now-uncalled methods and imports. Search production and tests for
   references, including subclass overrides and dynamic monkeypatch targets.
4. Independently review the diff, including retired assertion coverage, then
   commit. No bulk skip/xfail or kernel/catalog changes.
5. Verify the four public examples and complete report bundles against the
   frozen work/protocol/timing references. Run complete tests and the unchanged
   catalog as required by the parent plan. Intermediate test groups do not prove
   full acceptance.

### Independently reproduced diagnostic-observation migration

While the full native suite and development catalog are running, the reviewed
exception is limited to `tests/test_barrier_projection.py`. Its seven negative
cases fail at the new incomplete-effect emission boundary; the three other
cases pass (native baseline: 7 failed, 3 passed, 92.72 seconds). This does not
classify any other full-suite failure.

The tests observe the unchanged result of one real `protocols.supplement` call,
require `SOURCE_EFFECT_PROJECTION_INCOMPLETE`, and retain their original
relations, slots, queue and effect assertions. The diagnostic object is not an
executable emission result. Modified real barrier IR also exercises the public
entry and must retain diagnostics with neither an estimate nor an emitted
program. No production bypass or compatibility mode is introduced.

Independent plan and static code reviews passed. Native verification passed:
10 tests, no skips, 120.76 seconds, in
`/tmp/barrier-observation-review.FiwhNh/barrier-after.xml` on the pinned native
environment. Other unclassified test migrations and obsolete visitor
deletion remain gated on classification of the full-suite results.
