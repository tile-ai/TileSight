# Single Recursive Public Entry

> Admission, continuation and test-retirement policies are superseded by
> [Recursive Capability and Output Contracts](recursive-capability-and-output-contract-plan.md)
> (2026-10-21). Implementation history is retained; global interruption and
> pending-effect admission requirements below are not the new design.

Parent: `legacy-refusal-retirement-plan.md`. Implementation and catalog baseline
remain `113b992` and TileOps `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
Status: public-entry implementation independently reviewed; targeted native
verification passed. Full-suite verification and old visitor retirement remain
in progress. This is not final catalog acceptance.

## Objective

Replace the obsolete structural visitor before recursive interpretation. Do not
introduce a second production parser, an opt-in recursive mode, or a fallback to
the retired visitor. Preserve the existing vocabulary, normalizer, official
Program builder, analysis and report paths. Incomplete ordinary summaries are
not admission criteria. A target attribution record is not an observed DAG edge.

## Public flow

1. Initialize the existing vocabulary registry and expression context.
2. Call `collect_source` with `VocabularyAdapter.leaf`, `.scope` and
   `.classify_loop`. Structure, scalar state and condition resolution have this
   single owner. Keep the interpreted root before leaf hydration for diagnostics.
3. Use `aggregate_element_work(source)` for tile work and
   `lower_program(source, aggregation, adapter)` for the neutral execution tree.
   Do not use the ordinary dependency interpreter as a structural admission gate.
4. Normalize via `lowered.prepare`. Run existing queue interpretation using the
   exact same hydrated `SourceInput`, not replayed events or another traversal.
5. Retain available ordinary relationships and their local diagnostics. Emit
   through the existing official Program builder. Existing protocol coverage
   consumes pending effects and barrier declarations; reuse that coverage rather
   than inventing another dependency proof or global writer search.
6. Analyze and report through the existing model/joint entry points. Operand
   attribution, queue/barrier relations and ordinary projection remain in the
   same report envelope.

## Local gaps and reporting

Save detached source interpretation before hydration and collect finalized
events in `finally`. Record occurrence/order and interpretation status so that
repeated invocations of one source node are not collapsed. Preserve concrete
locations and missing semantics when hydration or projection cannot finish.

Do not expose the current generic `ValueError` from `prepare` as an unexplained
failure. A genuine unprojected execution semantic must use the existing partial
profile/report path, with no complete estimate. This is not kernel validation:
do not classify unknown syntax as an invalid kernel or invent its read/write
effects. The already retained checkpoint is diagnostic-only and must not be
executable through `builder` or joint analysis.

Pending synchronization consumption must be checked before a returned emitted
Program can enter analysis. Transfer the already collected pending-effect and
declaration facts to the emission boundary; reuse existing protocol validation
where it covers the same invariant. Do not reject because a WS operation is not
an ordinary synchronous operation.

## Retirement

Delete the replaced call chain after public-entry tests demonstrate that it is
unused: `walk`, `_stmt`, `_interpret_stmt`, `_branch`, `_if`, `_predicated`,
`_attr`, `_for`, `_slot_select`, `_parallel`, `_flatten`, `_flatten_impl` and
helpers exclusively owned by that traversal. Verify callers before deletion.

Retire event-replay `source_input`/`loop_execution` and the implicit no-source
queue fallback. Retire obsolete traversal re-exports in `translate.py`. Migrate
tests to the single interpreter and preserve semantic examples; frozen reference
measurements may remain as test data, not an executable second parser.

Do not delete shared vocabulary/registry, access extraction, `_environment`,
declarations or work-unit construction merely because they currently reside in
`_Walker`. Keep `_structure`, rerolling, carried-state normalization, SSA and
barrier pairing where they are still the target normalization implementation.
Rename or move the remaining vocabulary only after its actual callers are clear.

## Known follow-up projection work

These are concrete implementation gaps, not reasons to retain the old parser:

- Ordinary coherent CTA/time-dependent choices need target activation and
  branch-exit state consumption; concatenating arms is incorrect.
- CTA-dependent extents need the existing work-unit/trip-count target contract.
- Multi-statement or conditional element loops need tile work aggregation beyond
  the current perfect single-leaf nest.
- Non-control expression bindings need their actual materialization consumers.
- Remaining declaration, assertion and block semantics need explicit handling.

Preserve the agreed WS boundary of at most one loop per role and matching
normalized rounds. Do not add kernel-name exceptions, replacement cases or
dependency deletion. Report these gaps accurately during cutover and resolve
any baseline-complete regressions in independently reviewed subsequent slices.

## Verification

- Four primary examples call the unpatched public `profile_request`; verify
  operation work, traffic, protocol endpoints/distances, latency and all reports.
  Tests fail if the obsolete visitor is invoked.
- Ordinary nested/sibling structure preserves order and work. Unsupported time
  choices, unknown effects and unaggregated element bodies retain localized
  facts, return partial and have no estimate.
- Multiple invocations, zero-work effects, SSA and conversion provenance remain
  bound to actual products. Effect gaps must not reach analysis as complete.
- Interrupted hydration, normalization and emission retain report checkpoints;
  neither model nor joint may execute them.
- Existing WS boundary tests remain. Tests asserting only obsolete rejection
  are rewritten around their semantic result or specific remaining gap.

After a candidate commit, use the unchanged frozen scan script/environment:

```text
python -m tools.tileops_cases.run check
python -m tools.tileops_cases.run coverage --jobs 4 --timeout 900 --output <candidate-results>
```

Verify manifest hashes, 273 unique case IDs and pinned dependency versions.
Compare each outcome against the frozen baseline (130 complete, 137 refused,
6 failed), including timeouts, unattempted cases and all changed workloads or
latencies. A zero process exit code is not catalog success; partial is not
recovered complete latency. Development scans identify follow-up work. Final
acceptance runs the complete tests and identical full catalog, reports results
only, and makes no ad-hoc implementation changes.

## Implementation checkpoint

The public entry now uses `collect_source` and the recursive projection only.
Event replay, the implicit queue-source fallback and obsolete public re-exports
have been removed. The old visitor methods remain temporarily for semantic test
migration; their deletion is still required by this plan.

The targeted native run passed 124 tests in 382.03 seconds, including the four
primary examples, fixed pre-cutover work/protocol/timing references, report
generation and interrupted-analysis checkpoints. These checks do not establish
catalog coverage.

The initial full native candidate in `/tmp/public-entry-full-r3.fnSz4C` is still
in progress and has failures requiring classification. A focused diagnostic
independently reproduced a failure for
`test_examples_have_operation_local_access_facts[gemm_pipelined]`: the recursive
interpreter reports `structure_not_interpreted:attribute`, propagating an
uninterpreted parent context to its child branch. This specific failure was
resolved through the independently reviewed compiler-scope integration below.
The running initial candidate is not modified in place.

The frozen catalog baseline remains 130 complete, 137 refused and 6 failed out
of 273 cases. No new catalog result has been established by this checkpoint.

## Compiler WS scope integration

The focused failure is `kWarpSpecializationScope`, emitted by TileLang's
`producer_consumer_ws.cc` with `value=0` and role extents in `node`. It is
compiler metadata enclosing a body with explicit thread predicates, not an
execution predicate whose zero value disables that body.

Treat this exact attribute as a known structural wrapper in the single
recursive interpreter, including its may-effect inventory. Keep the original
syntax and source identity. Interpret its body normally: actual thread domains
come from launch bindings and branch predicates, not from a second WS parser or
the attribute payload. Record the wrapper's consumption in the neutral
projection metadata. Do not broadly ignore unknown attributes or change the
existing `tl.assume`/`warp_specialize` condition semantics.

Verify nested branches, scalar state propagation and symbolic temporal loops
inside the wrapper; an unknown attribute must remain a localized gap. Re-run
the actual `gemm_pipelined` public entry with the obsolete visitor disabled,
and retain its access-fact assertions. If further gaps remain, classify them
separately before claiming the example is restored. Independent implementation
review and native tests precede the checkpoint commit.

The independently reviewed recurrence extension inventories direct statements
through Sequence and this exact metadata wrapper only. It does not cross
branches, loops, bindings, blocks or unknown attributes. Single-write, escape,
local-allocation, alias and arithmetic checks continue to inspect the complete
original body. Test bare and nested-wrapper recurrence values and exits, as well
as conditional, repeated, escaped, locally allocated and overflowing updates.

The subsequent native probe reached protocol supplementation. It exposed an
overly strict new check that required `recursive_consumed` solely because a
barrier declaration existed. The independently reviewed correction checks exact
pending-effect coverage and unresolved selected projections, not the selected
implementation name. Compiler-generated implicit arrivals remain consumed by
the existing channel path when the recursive projector reports `not_selected`.
That path must still pass `verify_effects`; its declarations, slot constraints,
relationships and report evidence remain intact. Unused declarations are not
additional executable work. No new declaration-consumption table is introduced.

## Reviewed cutover verification

The final targeted candidate at `/tmp/public-entry-r6.nQuu2z` passed 95 native
tests in 207.26 seconds (`targeted.xml`). It includes recursive kernel scopes,
scalar recurrences, all public-entry tests, and the original `gemm_pipelined`
operation-local access test. The four primary examples retain their frozen
work, traffic, protocol endpoint/distance and residency-one timing references;
JSON, HTML, CSV and Perfetto bundles are produced. The compiler-generated WS
GEMM also completes with the old visitor disabled.

Independent code review passed the scope, recurrence and effect-consumption
changes. Local full testing passed 240 tests and skipped 705 because the native
compiler/backend environment is absent; those skips do not establish native
coverage. This is an independently reviewed public-entry checkpoint, not a
claim that the complete suite or catalog has passed. Classify the initial full
candidate's terminal failures before the next retirement implementation slice.
