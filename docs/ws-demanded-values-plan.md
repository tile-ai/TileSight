# WS demanded memory values

## Scope and review

The preceding WS event work is frozen at `1c2afed`. Independent design review
approved this extension with an explicit requirement that the outer expression
resolver cache include the requested element address, not just buffer identity.

This extension is enabled only for expression requests carrying a valid WS
scope. It evaluates the definition chain of a requested control value. It does
not recognize prefix-sum kernels by name, execute kernels, replay unrelated
statements, or expand the structure supplied to workload and scheduling passes.

## Element provenance

Memory writes retain their preceding version after operand effects have been
recorded. A requested address is resolved and frozen at its use. Matching writes
supply their RHS; distinct concrete addresses follow the preceding version.
Unknown addresses, incompatible views and opaque effects remain local gaps.
The memo and active-query identities include storage/view, frozen element,
definition, historical context and normalized coordinate overrides.

Existing supplied-input lookup and private scalar closed-form rules remain in
use. Ordinary requests keep their current interpretation.

## Finite loop state

For a serial or unrolled loop with finite constant bounds, a demanded loop-entry
state at iteration `k` refers to the initial state at the first iteration and to
the previous iteration's exit otherwise. Loop exit refers to the last iteration
or to entry for zero trips. Only demanded versions are queried. Historical
writer coordinates change; the frozen requested address does not.

For a fixed element queried inside a loop, finite alternatives may retain the
current symbolic coordinate. A loop's final value must never replace its generic
body value. Current-use branch assumptions and scenario selections cannot prove
historical branch choices. Existing closed-form rules are tried first for
generic private-state queries. Historical overrides or a fixed current loop
coordinate instead use the explicit version chain; a generic formula must not
reintroduce current-use coordinates into a historical state.

Expansion has a 4096-request work budget and a 32-definition recursive frontier. Budget
exhaustion yields a local unresolved result, not a kernel refusal or interpreter
recursion failure. Reports retain loop-summary evidence and unresolved reasons.
Finite state tables are constructed incrementally. An unresolved entry stops
expansion; body and exit queries return one typed unresolved value with the
visited provenance and original reasons. Partial state expressions are not
propagated after budget exhaustion. Runtime values remain distinct from an
unresolved query.
Each candidate state and the assembled finite state table also have a 4096-term
expression-tree limit. Counting is iterative, stops at the limit, counts repeated
DAG references as repeated tree terms, and never renders the expression to text.
This bounds partial-result size independently of the definition-query budget.

## Validation

Verify direct shared and local elements, different elements in one query,
preceding versions, effects, views, supplied inputs, nonzero minima, empty loops,
reads before and after updates, frozen target addresses, symbolic body values,
historical conditions, and resource limits. Check ordinary-path behavior and all
four example pass reports. Review code before acceptance.

## Open questions

General-path loop expansion remains deferred. WS-only full-CTA publication and
same-thread upstream reads passed review and full-scan validation at `9fe47d3`,
under the [shared publication plan](shared-value-publication-plan.md).
Grouped Tight's prefix total and wave counts are resolved. Its remaining five
binary-search/derived-row queries are explicitly deferred until after WS wiring;
see the [current gap inventory](ws-operand-condition-plan.md#open-question-demanded-memory-values-and-loop-element-provenance).
Lexical ordering or selecting thread zero alone remains insufficient.
Named/split synchronization, dynamic repeated publication epochs and symbolic
requested addresses outside the current contract remain open.

## Implementation validation

The design and implementation, including historical-coordinate handling and
bounded partial-result reporting, passed independent review. Native validation
on `tileops-jp` passed 174 focused tests and a separate 111-test downstream
suite; these suites overlap and are not a count of unique tests. Coverage
includes an integration test resolving a WS structure loop header from a
demanded shared-element recurrence.

The four-example comparison preserves source workload and existing results.
GELU remains 126.7032036458077 microseconds and Sum remains
43.63539435386268 microseconds, both with residency 1. GEMM and GQA remain
pending the existing WS dependency/backend milestones; this extension does not
claim an end-to-end WS latency result.

Native artifacts are retained under
`/data/home/ang.gao/development/ws-memory-values-20261029-r1` on `tileops-jp`.
`examples-final` contains the final example reports; `ws-scan-final` is the
36-case WS scan. Code fingerprints are recorded by the scan runner.

All 36 WS cases generated reports in the final scan (147.1 seconds); this is
report completion, not a claim of complete WS dependency or latency support.
Compared with the preceding event-partition baseline:

- No previously resolved structure/selection query regressed or disappeared.
  134 changed query records remain unresolved, with more specific reasons.
- 23 protocol scalar records across six cases improved from unresolved:
  17 constants and six symbolic loop expressions. These are operand records,
  not 23 additional supported kernels.
- P1 WS products are unchanged in 29 cases and P2 WS products in 34 cases.
  Changes in the remaining cases retain source identities and diagnostics.
- An independent serialized-event audit covered the 36 cases plus GEMM/GQA
  examples: no source-conservation, event-domain, dependency-reference or
  acyclicity violations were found.

The first scan exposed continued propagation of incomplete finite state tables
after query-budget exhaustion. The reviewed budget-exit revision stopped that
propagation. The affected FP8 Dense and persistent noncausal GQA query expressions
now have at most 66 characters in the comparison, versus over three million in
the intermediate run. The unresolved status and original budget reason remain.
The final comparison is `memory-value-comparison-final.json`; the independent
event audit is `thread-event-audit.json` in the native artifact directory.

At this frozen validation checkpoint, Grouped GEMM Tight still needs
cross-thread publication support. Persistent GQA
retains unresolved loop-state/bound queries, and FP8 external semantics remain
outside this extension. These are not silently converted into known values.
