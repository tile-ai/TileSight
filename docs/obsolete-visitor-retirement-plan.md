# Obsolete Structural Visitor Retirement

> Superseded policy (2026-10-21): see
> [Recursive Capability and Output Contracts](recursive-capability-and-output-contract-plan.md).
> Old-refusal test migration is suspended, not a prerequisite to the replacement
> design. Preserve uncommitted comparison work; retire admission-only assertions.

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

## Next bounded migration: structural and participant tests

This slice follows the separately reviewed group-engine retirement. It changes
tests only; deletion of the structural visitor remains gated on all callers.
The exact initial files are `test_semantic_structure.py` and
`test_thread_domains.py`. Preserve their compiler-independent extraction and
`ThreadDomain` arithmetic tests.

Replace the one structural `_Walker.walk()` test and the three interval-based role-walker tests
with the production recursive `interpret()` entry and an observation-only leaf
callback. Use real TIR launch bindings and nested predicates, not an actor
argument or monkeypatched `_element_body`/`_stmt`. A callback may record source
identity, the original leaf value and the interpreted domain; it must not
evaluate branches, partition threads or emulate vocabulary work.

Required semantic comparisons:

- Constant branch followed by a sequence item visits values 2 then 3, preserving
  source occurrence order and retaining the inactive branch in the tree.
- Nested thread branches retain exactly `[0,64)`, `[64,128)`, `[128,256)`.
- The impossible inner arm `tx >= 200` inside `tx < 128` is inactive and never
  invokes the callback; the other arm retains `[0,128)`.
- The same central thread interval is tested inside a narrowed parent and in
  the full launch. Preserve both sides of a disconnected complement instead
  of preserving the old visitor's blanket two-sided-complement refusal. This
  is structure/domain acceptance only, not a claim that multiple intervals are
  one WS actor or a fully modeled kernel.
- A following sibling retains its immediate enclosing parent domain, showing
  no selection-state leakage. A sibling outside both thread predicates is in
  the full launch domain; a sibling inside an outer predicate retains that
  outer predicate's domain.

The fourth role test, stride selection, is **not migrated by this slice**.
Independent plan inspection identified a real gap: `domains._atom` currently
handles a bound variable compared with a constant, but not `tx % 32 == 0` on
`[64,128)`. Preserve the old positive stride test and its necessary helper
until an independently designed congruence-domain extension can represent the
actual predicates. Its later acceptance must model that modulo predicate and
then `tx % 64 == 0`, selecting threads 64 and 96 respectively. Do not replace
the positive obligation with a passing gap assertion, pre-enumerated singleton
branches or a special-case parser. This is a prerequisite for final old-visitor
deletion, not an accepted regression in the parent goal.

Assertions use the interpreted domain/membership and source order, not a second
test parser or expected-event count alone. Any genuine unsupported recursive
case is recorded and reviewed separately; do not change production or weaken
the semantic assertion merely to finish this test migration. No production
fallback, compatibility wrapper or new universal admission condition is added.

Gate: independent plan review, native migrated tests plus recursive-domain,
kernel-context and vocabulary-adapter tests, then independent code review and
a separate commit. The complete suite and unchanged catalog remain final gates.

### Structural/interval migration evidence

The narrowed plan passed independent review. The implementation changes tests
only: constant-branch/sequence traversal and the three interval-participant
tests now use `interpret` with actual launch/predicate syntax. The observer
returns no products and only reads the resulting source/domain information.
The original stride test remains unchanged apart from a helper comment.

Native verification in `/tmp/visitor-domain-migration-r1.ukRpZS` passed all
86 tests in 16.71 seconds, with no skips (`visitor-domain-migration.xml`):
structural extraction, thread domains, recursive domains, kernel contexts and
the vocabulary adapter. Half-open complements, inactive syntax, distinct
invocations of one source else arm and both inner/outer sibling restoration
are asserted explicitly. No production code or full-kernel acceptance claim
is part of this slice. Independent final code review passed, including direct
inspection of the native XML and the unchanged stride obligation.

## Proposed next migration: protocol observation and occurrence identity

This test-only slice follows compiler-plan statement binding. Independent
read-only inventory identified the following obsolete observation points;
the running protocol/queue regression must first establish their exact current
failures. Do not label an unobserved failure as a fixture problem.

### One diagnostic observation utility

Move the already reviewed `test_barrier_projection.emit_diagnostic` mechanism
to `tests/protocol_observation.py`. It observes the return of one real
`protocols.supplement` call without changing that return or the emission path.
Require the actual outer emitter to raise
`SOURCE_EFFECT_PROJECTION_INCOMPLETE`, preserve its protocol snapshot in
`AnalysisProgress`, and report `emission_finished=False` at supplementation.
No pending-effect bypass, alternate emitter or invocation of `analyze` on the
diagnostic object is permitted. If supplementation itself raises, there is no
returned diagnostic object; keep that test at its actual exception boundary.

Separate modified-IR construction from emission in the existing protocol test
helper. Positive variants retain normal emission. Only tests that explicitly
expect incomplete effect consumption use the diagnostic observer; do not add
a catch-all mode that silently returns a failed emission.

### Preserve semantic obligations

Candidates in `test_protocols.py` are the three wrong wait/free slot/free phase
variants, TMA data-slot retiming, implicit wait with previous asynchronous
groups, and the live-group tail wait. Keep their original exact unresolved
reasons, empty incorrect relation/slot/flip sets and uninterpreted coverage
assertions. Other negative tests retain their original refusal checks.

The missing-bindings cases in `test_queue_wiring.py` and the second half of
`test_queue_coordinates.test_real_gqa_queue_reaches_program_analyze_without_old_counter`
must no longer analyze an incomplete program. Preserve no-legacy-fallback and
no-partial-commit checks. Compare the actual workload at the same
supplementation checkpoint on complete and deliberately incomplete runs:
actual Compute/Load/Store specs, operands, reads/writes, work-owning actors,
loop paths/trips and memory access descriptions including shape/dtype must be
unchanged. Do not compare entire protocol actors: successful supplementation
may legitimately retire BufferSlots, replace dependencies and clean up flip
actors' sequence/resource entries, while an incomplete projection must retain
those objects. Preserve the original exact protocol assertions separately;
excluding protocol objects from work comparison does not waive their checks.
An observation-only wrapper can retain the complete run's supplementation
return before later operand projection; do not compare different stages or
weaken the obligation to operation count alone. The complete run still uses
the real analyzer. Existing primary-example work/traffic/timing assertions and
GQA DAG, prefix-extension and PV/softmax overlap assertions remain intact.

### Replace real historical event numbers, not synthetic fixture identities

`test_queue_coordinates.test_template_prefix_extension_is_narrow` currently
selects real operations using `(32, 0)`, `(39, 0)` and event `20`. Select those
same semantic endpoints from real queue requirements, owner bindings and
fixed/boundary coverage instead, then assert unique source, participant and
iteration roles. Do not search arbitrary pairs until a witness succeeds.
Retain all five variants: normal, missing marker, different window, absent
issue coverage and unconsumed fixed coverage. Hand-built fixture IDs in
unrelated unit tests need no cosmetic replacement.

### Gates

Before implementation, classify the actual regression results and obtain
independent review of the concrete helper, endpoint selectors and same-stage
work comparison. Keep this separate from the production compiler-plan commit.
Run the original affected tests, barrier-observation tests, protocol/queue
regression and four primary examples. Code review precedes its own commit.
Wrong distances, lost overlap, changed work/traffic, missing real bindings or
failed complete baselines are production issues, not test migrations.

Independent plan review: bounded PASS with the work-versus-protocol comparison
distinction above. Terminal regression now confirms the eight diagnostic
observation and five historical-ID failures. The unchanged parent reproduces
each exact failure message; see `compiler-plan-occurrence-binding-plan.md`.
The separate partial-warpgroup fixture and real GLA projection failure are not
included in this migration. Implementation may proceed after the production
compiler-plan commit is closed.

Read-only native probes now establish the original prefix-test endpoints in
both the frozen `113b992` tree and the current recursive tree:

| Semantic endpoint, first consumer `[0,128)` | Frozen event/product | Current event/product |
| --- | --- | --- |
| QK GEMM in the retained `(1,64)` source loop, window 1 | `(32,0)` | `(61,0)` |
| Following score-state copy used as the completion frontier input | `(39,0)` | `(70,0)` |
| Fixed initial QK GEMM at template prefix `(0,1)` | `(20,0)` | `(43,0)` |

SourceRef paths, operation identities and the two actual prefix-extension
witnesses agree across the probes; only event numbering changed. These new
numbers are evidence, not replacements to hardcode into the tests. Native
logs are `/tmp/ang-gao-tilesight-migration-20261015/prefix-endpoints-baseline.log`
and `prefix-endpoints-current.log`. The migration must select those semantic
roles from retained owner/mapping facts and fail if selection is ambiguous.

Endpoint selector review requires an independent anchor, not selecting solely
from `template_extensions` (which is produced by the helper under test):
select the unique `[0,128)` fixed QK owner with `fixed_boundary` interval `(0,1)`;
join its canonical path to the retained QK with source/target interval `(1,64)`
and window 1; select the real copy target from that role's
`first_template_only` boundary work change. Assert the actual calls and the
three source identities established by the probes. The two existing extension
witnesses are a cross-check, not the selector. Freeze the selected endpoints
before applying each original mutation; never select again after mutation.

### Migration implementation and initial verification

The shared observer now lives in `tests/protocol_observation.py`; the original
barrier tests import it rather than keep another implementation. Negative
protocol variants explicitly request a diagnostic observation after building
their modified source. The complete path remains the ordinary emitter.

Missing-binding comparisons retain the actual supplementation return from
both runs. Their snapshot includes complete Compute/Load/Store contracts,
enclosing loop paths/trips, work-owning actor fields and every non-body Launch
field, including work axes, grid, threads and WorkGroup overrides. Protocol
Sync/slot/dependency objects remain covered by their original specific
assertions. A new actual-GEMM counterexample changes grid, threads, work axes
and effective fractions while leaving static operations unchanged; the
snapshot must detect each change.

Initial native diagnostic verification: 13 passed, no skips, 233.22 s in
`/tmp/protocol-observation-r1.uwiG3A/observation-smoke.xml`. This covers the ten
existing barrier tests, GEMM missing queue bindings, TMA slot retiming and
live-group tail wait. It precedes the added launch-context assertions.

The initial GQA selection failed because queue ownership retains absorbed
source operations without emitted bindings. The run was deliberately
interrupted after that observed failure (one failed test, 241.65 s), not
counted as a completed regression. Selection now starts from real emitted
bindings and joins the owner inventory; uniqueness and semantic-role checks
remain. No production behavior changed. Independent static review passed
after this correction and the launch-context snapshot addition. R2 native
verification is now terminal: `observation-r2-smoke.xml` has 2 passed and 1 failed
(221.17 s; prefix endpoint selector found zero candidates), while
`observation-r2-public.xml` has 14 passed (198.36 s), including four primary public
reports. Both are in `/tmp/protocol-observation-r2.9E8i4d`. This migration is not
accepted or committed and is suspended by the replacement plan. These results
remain comparison evidence, not approval to continue old-refusal test migration.
