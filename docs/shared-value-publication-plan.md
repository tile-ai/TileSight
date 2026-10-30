# Shared value publication in expression queries

## Responsibility

The 2026-10-30 scope correction supersedes the initial common-query proposal:
ordinary requests retain the pre-extension analysis logic. Demanded element
provenance, synchronization-mediated value visibility and finite loop expansion
are enabled only for requests belonging to a recognized WS scope. No P2
dependency algorithm or original synchronization operation is changed.

## Scope correction: 2026-10-30

The user explicitly requested that ordinary-path analysis retain its existing
behavior. Restore its original opaque shared-data handling, including value
attribution and numerical branch selection. Do not repair this regression by
changing downstream branch or dependency policies.

1. Gate the new element lookup, publication evaluation, publication visibility
   checks and query budgets on the existing valid `ws_scope` request contract.
2. Keep publication inventory as source metadata, without letting ordinary
   queries consume it as a new value-analysis rule. Review newly registered call
   effects separately to prevent incidental changes to ordinary private cells.
   Preserve the legacy handle-effect set. Add write-role effects only for
   shared storage present in both the view inventory and the current definition
   environment; otherwise retain the prior supplied-input/runtime behavior.
3. Retain WS publication tests and add ordinary-path isolation assertions. The
   existing numerical compare/swap tests remain unchanged acceptance tests.
4. Re-run focused and ordinary-path native tests, the four examples, then all
   273 cases through P2 against the frozen `d3766f2` baseline. Compare branch
   choices and assumptions, not only execution status. Use a fresh artifact
   directory so the failed common-query scan remains available.

The same-writer upstream shared RHS gap remains recorded; this correction does
not expand its implementation or claim Grouped GEMM Tight is resolved.

The implementation starts from full-CTA `tirx.tvm_storage_sync("shared")` and
an identifiable single writer. Named barriers, split arrival/wait protocols and
asynchronous transfer completion are not inferred from this operation. Missing
cases retain query-local reasons; they are not new kernel admission gates.

## Inventory

Keep immutable memory-version records and use-site identities. Add a publication
version at a shared synchronization, referring to the preceding shared version
and the original synchronization call. Follow existing write-before versions,
branch alternatives and loop entry/tail records to distinguish unwritten paths
from writers. No additional branch-entry field is needed by the epoch census,
and neither branch is discarded from the structure.

Physical thread coordinates, header uses and lexical branch conditions already
exist in the index. Use these to determine synchronization participation and the
writer's execution context. Do not infer thread identity from variable names.
Reports expose the new version, its preceding version and synchronization source.

## Value query

1. Freeze the requested element address in the reader's context.
2. Follow shared versions to the publication boundary. A synchronization does
   not supply a value by itself and does not hide opaque memory effects.
3. Inspect the entire version subgraph since the preceding publication or
   allocation, per thread in the declared CTA domain. A write to a definitely
   different element does not contribute. Uninstantiated addresses may match;
   unknown thread conditions are not treated as false. Two successive thread
   branches writing the same element are two possible writers even when their
   statements have a lexical order. Thread-independent writes can use the
   ordinary value rules; otherwise require one possible writer for this element.
4. Resolve its address and RHS in the writer's context, retaining source and
   synchronization evidence. Do not substitute reader thread coordinates into
   writer expressions. Other unsynchronized thread joins remain unresolved.
5. Return the obtained value to the original reader context. Cache identities
   distinguish publication boundaries, writer bindings, element/view identities
   and temporal coordinates. Ordinary queries do not acquire WS loop expansion.

Multiple or unresolved writers, unsupported synchronization participation,
incompatible views, unknown addresses and effects retain explicit local gaps.
Direct known-element value queries remain WS-only. Existing
runtime-value retention and numerical-branch handling must not be bypassed.

Writer authorization includes the publication version, target view/element,
epoch definition IDs, and coordinate bindings. It does not authorize another
element's unsynchronized reads or extend across the previous publication.
Writer evaluation uses a forked context and restores the reader context after
the query. Declared thread axes, not the reader's narrowed domain, supply the
enumeration. An unresolved or excessive domain produces a local finding.

Existing loop entry rebinding applies to write-before and branch alternatives.
A back-edge to the current static publication is reported as
`publication_epoch_loop_unresolved`: this stage does not equate a static sync
identity with a particular dynamic synchronization epoch. WS finite recurrence
evaluation without such a synchronization cycle retains its existing support.

Calls with registered write/read-write operands invalidate the corresponding
memory value, including BufferLoad-form atomic operands. Full-CTA synchronization
does not erase these effects or establish completion of asynchronous transfers.
Query reports retain publication source, storage/element, rule, writer bindings,
declared thread count and value status. P2 parsers and protocol rules are not
modified; improved upstream facts may legitimately change their inputs/results.

## Validation and acceptance

Review the design before implementation and the code before acceptance. Test
direct reads and publication in WS requests, and ordinary-path isolation; nonzero writer IDs;
reader/writer context separation; absent and partial synchronization; multiple
writers; effects and intervening writes; finite WS recurrences and ordinary
loop limitations. Preserve original sync operation identities.

Run the four main examples before a full repository scan. Retain structure,
selection, P1 and P2 reports and compare known results and diagnostics with the
frozen baseline. A completed scan is not complete semantic or latency coverage.
Classify new scan findings before considering further changes.

## Validation checkpoint: 2026-10-29

Implementation review found no further static blockers after the writer census
was converted to an explicit stack. Native validation passed 198 focused tests
and 111 downstream tests (overlapping suites). A repeated-static-sync test
confirms the documented dynamic-epoch limitation. The four examples preserve
source workload and existing results: GELU is 126.7032036458077 microseconds,
Sum is 43.63539435386268 microseconds, and GEMM/GQA remain pending the WS backend
milestone without a latency result.

Broader ordinary-path validation found three regressions among 299 tests.
The direct, bound-scalar and private-cell variants of
`test_numeric_compare_swap_uses_first_arm_without_simulating_data` pass on the
baseline and fail on this implementation. A symbolic shared read address now
produces `memory_read_address_unresolved` with incomplete *value* attribution.
Previously its unresolved data value retained complete data attribution, so
the agreed numerical branch policy chose the first arm. The new path instead
preserves the branch with `incomplete_attribution`, despite reporting no value
coordinate dependency.

This is a resolver-result contract regression, not missing branch-selection
functionality. The address-query status, stored-value provenance and branch
policy must remain distinct. A follow-up design must preserve address findings
without treating every failed memory-value lookup as an unknown structural
dependency; successfully resolved RHS coordinates must still propagate. No
production correction or weakened test assertion is included in this checkpoint.
The 2026-10-29 candidate did not pass overall acceptance, despite normal scan completion.

The same regression is visible in the real
`attention-nsa-topk-s8192-h16-d128` scan product: P1
`guarded_projection_pending` increases from 1 to 129, while P2 assumption
records increase from 37,971 to 38,451. Operation-instance and endpoint counts
remain unchanged. A stable scan status therefore does not establish equivalent
branch semantics; selection records and downstream structures must be compared.

The frozen Grouped GEMM Tight report also exposes an incomplete integration
case. The query for `s_total[0]` now identifies thread 0 as the unique writer
at the full-CTA publication. Its RHS is `s_cum[8]`, whose reaching definition
is an earlier thread-0 branch join. The exact-target authorization deliberately
does not extend to this other storage element, so the RHS still stops at
`memory_thread_publication_unresolved`. The report contains 25 publication
records with `rule=single_writer` but `value_status=unresolved`, and the same
25 unresolved structure queries as the baseline. These records establish
writer identification, not successful value resolution.

Follow-up design must distinguish a writer's own earlier shared-memory reads
from reads requiring another thread's publication. It must retain the existing
counterexample where another thread writes the RHS element without a preceding
publication; granting blanket access to all RHS elements would be incorrect.
No runtime value or fixture-specific constant is substituted for the missing
analysis.

Frozen scan artifacts are retained on `tileops-jp` under
`/data/home/ang.gao/development`:

- Baseline: `ws-memory-values-20261029-r1/baseline-full-scan` (273 cases).
- Current: `shared-publication-20261029-r1/full-scan` (273-case scan).
- Paired regression probes: `branch-regression-probe.json` in each parent
  artifact directory.

Both repository scans stop after P2 (`pipeline-analysis`); they test parser
products and diagnostics, not whole-repository end-to-end latency coverage.

The current frozen scan finished all 273 cases in 811.18 seconds (worker wall
time). Both runs recorded 252 cases completing through P2, 15 capture failures,
six build failures and no report-generation failures. The outcome distribution
also matches: 139 cases without an applicable ordinary pipeline, 95 completed
with assumptions and 18 completed without reported ordinary diagnostics.
These categories do not assert complete WS semantics.

Assumption records increased from 40,562 to 41,111 despite the unchanged outcome
counts. The increase is confined to NSA TopK (+480) and `topk-selector` (+69).
NSA TopK's eight `assumed_first` choices became `incomplete_attribution`;
`topk-selector` lost its two `assumed_first` choices, with incomplete-attribution
choices increasing from two to six and execution-domain choices from 20 to 21.
These changes remain acceptance failures rather than new supported cases.

Independent artifact review confirmed identical case identities and unchanged
status/stage for all 21 entry failures. No previously constant or symbolic
structure/selection value changed or regressed; known protocol scalar values
were neither changed nor lost. Of 130 changed query records, all remain
unresolved, but 66 lose complete value attribution. One previous selection
query identity in `topk-selector` is absent after the altered traversal.

All 36 WS cases passed the current event-layer invariants: 6,145 source
operations, 7,840 events, 7,745 within-round relations and 256 boundary relations.
Source conservation, event domains/references, direct expression-parent
projection and acyclicity produced zero violations. This audit does not cover
the future barrier/data dependency closure. That candidate's review remained blocked by the
confirmed branch regressions and does not treat Grouped Tight as resolved.
The independent audit is saved as
`shared-publication-20261029-r1/independent-review.json` in the remote artifact
root. Implementation files remained uncommitted at that checkpoint; the scan
findings were not patched during validation.

## WS-only correction validation: 2026-10-30

The scope correction passed independent design and code review. Native tests
passed in three overlapping suites: 202 focused, 299 ordinary-path and 111
downstream tests. The original three numerical compare/swap tests were not
modified and now pass. Additional isolation tests cover ordinary private-cell
call effects, unversioned supplied inputs and private values used as shared
indices. Their assertions preserve baseline behavior; they do not claim new
numerical semantics for calls on the ordinary path.

The four-example comparison preserves source workload, status and existing
latency results. GEMM/GQA still have no end-to-end WS latency result; GELU and
Sum retain the values recorded above. The new full scan uses the fresh
`shared-publication-ws-20261030-r1/full-scan` directory, with `examples-final`
beside it. The failed common-query scan remains available for comparison.

The corrected scan finished all 273 cases in 860.44 seconds (worker wall time).
All case identities and execution status/stage pairs match the frozen baseline:
252 completed through P2, 15 capture failures and six build failures. Conditions
and recurrence assumptions retain their baseline counts, 575 and 25,433;
total assumption records are again 40,562. The additional 549 records from the
failed common-query implementation are gone.

Both affected real cases have identical branch-selection records and P1
diagnostics to the baseline: NSA TopK has 37,971 assumption records and
`topk-selector` has 394. Scan configuration matches the baseline, and source
fingerprints confirm no implementation changes during either frozen scan.

Final independent acceptance passed for the WS-only correction. All 216 non-WS
reports preserve query values/status, coordinate and value attribution, and
branch selections. There are no added or missing queries across the repository,
and no changed known values or protocol scalars. Per-case assumption counts and
all 21 entry-failure identities/status/stages are unchanged. All 36 WS cases
pass the event invariants recorded above; the four example products also match.
The audit is `shared-publication-ws-20261030-r1/independent-review.json`.

Grouped Tight still has 25 unresolved publication queries in each of structure
and selection. Its same-writer upstream RHS gap is explicitly deferred and is
not counted as resolved. This acceptance establishes ordinary-path preservation
and the bounded WS extension, not complete WS scheduling or latency support.

## Same-thread upstream reads: implementation plan

Within a selected WS publication writer, a demanded RHS read may refer to
another shared element. Establish that element's own visibility before reading
its use-point version; never transfer the outer destination's unique-writer
finding to the RHS storage.

Reuse the existing epoch census at the peer `shared_publish` record for the RHS
storage and the same synchronization source. Inspect the full epoch, including
possible writes lexically after the RHS read. Every possible writer must be the
current physical thread. An unresolved condition, unknown effect or another
possible writer retains a query-local gap. The read's reaching definition must
belong to this epoch or its preceding publication boundary; a later publication
must not retroactively authorize an earlier read.

After this check, resolve the original read definition with the selected thread
and historical loop coordinates. Existing joins choose the arm executed by
that thread; a false write condition follows the unchanged preceding version.
Use existing finite WS loop rules for earlier iterations. Reads at previous
publication boundaries still use their original publication rules and restore
the caller's thread context afterwards.

Distinguish census probes from selected-writer evaluation in the immutable
query context and memo identity. A same-thread read context additionally records
its reference and reaching definition. Reports distinguish this read from an
actual synchronized publication. Keep ordinary queries and P2 unchanged.

Historical coordinates belong to value evaluation, not the complete-epoch
writer census. Before probing writers, collect loop coordinates in the epoch's
definition graph, stopping at allocation/publication boundaries, and remove
their historical overrides from both explicit bindings and the temporary fixed
coordinate context. Keep external bindings. Evaluate the original read with
its full historical context afterwards. A regression test covers a different
thread writing the same address in an earlier iteration; this must not become
a constant merely because the reader's iteration has been fixed.

Review and test different buffers/elements, nonzero writers, containing thread
ranges, false conditions and earlier versions, bounded prefix recurrences,
effects, nested publications and context restoration. Include other-thread
writes both before and after the RHS read, plus absent prior publication.
Validate Grouped Tight directly, compare all four examples, and scan all 273
cases against `a7053fd` artifacts before acceptance. Findings from the full scan
are recorded before any further implementation changes.

## Same-thread read validation: 2026-10-30

Independent code review passed after two counterexamples were added and fixed:
an RHS reaching an earlier publication must still check competing writes in the
current epoch, and a historical read coordinate must not hide a competing write
from another iteration. The latter test failed with an incorrect constant before
the census-context correction. Native validation passed 212 focused tests, 299
ordinary-path tests and 111 downstream tests; these suites overlap.

The four example products match the `a7053fd` checkpoint. GELU retains
`0.0001267032036458077 s` and Sum `4.363539435386268e-05 s`, both with residency 1.
GEMM and GQA remain pending WS backend completion and have no end-to-end latency.

The targeted Grouped Tight report resolves the eight-step prefix total to 16,
the two role-loop wave counts to 1, and the two inner `k_iters` extents to 2.
Structure query statuses change from 34 constant / 9 symbolic / 25 unresolved
to 38 constant / 25 symbolic / 5 unresolved. P1 retains five
`ws_condition_unresolved` records instead of the earlier domain/header/grouping
diagnostics. The remaining queries involve two `s_cum[mid + 1]` comparisons and
three `rows` conditions. Their provenance reaches unresolved `lo`/`hi` allocation
state through the binary-search loop; derived indices then cannot select supplied
input contents. These are retained findings, not evidence that the kernel or its
complete WS dependency closure is now supported.

The frozen full scan and final independent audit are stored under
`shared-same-thread-20261030-r1` on the native server. The comparison baseline is
`shared-publication-ws-20261030-r1/full-scan`; both scans stop after P2.

The frozen scan completed all 273 cases in 902.44 seconds (runner wall time):
252 completed through P2, 15 capture failures and six build failures. All case
identities and execution status/stage pairs match the baseline. Assumption
counts also remain unchanged: 575 condition assumptions, 25,433 recurrence
assumptions and 40,562 total records. Run configuration matches, and source
fingerprints show no changes during either scan.

Final independent acceptance passed after rebuilding the audit from the complete
case-ID set. All 216 ordinary reports retain query values/status, attribution
and branch choices. No previously known query value regresses; no query is added
or removed. Only Grouped Tight changes WS query results: across structure and
selection, eight become constant, 32 become symbolic and ten remain unresolved
(five per stage). Per-case assumption counts are unchanged.

Six Grouped protocol scalar instance identities change when singleton expansion
is removed. The audit maps them to the same three source `storage_sync` calls;
their parameters 8 and 128 are unchanged. Across all 36 WS cases, the final
event audit covers 6,123 source operations, 8,371 events, 10,055 within-round
relations and 1,430 boundary relations, with zero conservation, domain,
reference, expression-parent or acyclicity violations. These are event-layer
checks, not a claim that barrier/data closure or WS latency is complete. The
audit and its reproducible runner are retained as `independent-review.json`
and `independent_review_runner.py` in the native artifact directory.
