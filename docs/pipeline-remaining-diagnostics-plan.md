# Remaining P2 diagnostics after policy consolidation

Status: independently reviewed implementation plan, based on `d29546e`.
The reference scan has eight applicable cases with local findings; these are
not eight independent defects. WS, capture/build failures, P3 implementation,
TopK candidate reduction and backend performance optimization remain deferred.

## A. Consume the effective P1 domain

Evaluate cyclic participation using a fresh analyzer constrained only by the
P1 scope's effective minimum/extent and established coordinate/instance
bindings. Never use the operation's own branch predicate to prove that predicate
true. Preserve the Pipeline variable symbol; do not substitute a sample round.
Definition queries themselves use the Pipeline entry context plus declaration
domains and exact instance bindings, not the leaf's branch-narrowed snapshot.
Position-aware definition lookup still uses the shared expression index.
Distinguish predicate queries from thread-bound queries. Simplify resolved
expressions under the scope domain before testing for Pipeline-coordinate use.
For zero/one-trip scopes, skip cyclic participant queries entirely.

This targets Varlen and Paged Prefill segment findings. Tests must include both
arms of a split Pipeline, a genuinely alternating predicate, a nonzero minimum,
and a symbolic extent. A predicate varying inside the effective domain must not
be reported invariant.

## B. Represent positive constant integer division in P2 addresses

Add a P2-local coordinate representation for affine sums containing floor
division by positive integer constants. Preserve the quotient's numerator and
divisor, including shared symbol identities. Keep quotient/remainder correlation;
their independent min/max ranges are outer bounds, never exact access sets.

The existing access normalization helper may accept a coordinate-parser hook;
the legacy path retains its default parser. P2 supplies its own parser after
the existing finite-width and dtype checks. Support affine addition and constant
scaling around quotients (for example `k_iter * 2 + k // 32`). Unsupported nested
forms remain explicit unknowns.

For geometry, compare identical symbolic quotient terms only when their input
symbols are equated. Shift their numerators when shifting a relative round.
Compute bounds for element/thread coordinates while retaining all temporal
coordinates. Such bounds can prove disjointness or containment by an actual
rectangle; they cannot turn correlated coordinates into exact writes. Relative
families not solved exactly continue through the central distance policy.

This targets Group Conv1D. Test quotient/remainder correlation, negative
numerators with mathematical floor semantics, same-round equality, non-equated
thread symbols, time-coordinate preservation, and fallback without false kills.

## C. Explicit treatment of unresolved address and occurrence facts

Known-buffer unknown-address accesses already participate in conservative
memory analysis. Preserve that behavior and retain input-content/state-version
findings for Paged Prefill, Grouped GEMM and MoE. Do not simulate kernel tensor
values, synthesize input content, or manufacture dependencies on read-only inputs.

For issue ordering, distinguish a known physical issuer range from an unknown
operation occurrence condition. After A, where only the occurrence remains
unknown, adopt the previously discussed every-round occurrence assumption for
issue analysis and label resulting edges through the central policy. Keep
actual known round-varying conditions unresolved; keep unknown physical issuer
domains unresolved. Do not use this issue-only assumption to complete a barrier,
truncate memory state, or alter work quantities. Report the assumption's limited
scope so later Program integration cannot silently reuse it as a workload fact.
Keep source-proven invariants and issue-only assumed endpoints separate. Only
source-proven invariants reach rendezvous closure. Initial eligibility requires
complete condition attribution without Pipeline/thread coordinates; indirect
`flags[k]`, `flags[tx]` and incomplete alias attribution remain pending rather
than being relabeled as coordinate-independent occurrence. Every condition
query must satisfy this restriction: a coordinate-independent unknown cannot
hide another thread- or loop-dependent predicate. Initially the physical box
must equal the declaration domain, not merely a branch-narrowed outer box.
Each resulting edge preserves both endpoints' assumption decisions, and the
issue closure reports limited coverage even if no unresolved findings remain.

Collect source precision findings separately from unresolved emitted relations.
Where an assumed relation exists, report its original precision limitation and
policy provenance together; do not hide either or label missing semantic facts
as precisely resolved. Inherited structure/P1 findings remain attributed to
their original stage. NSA TopK's symbolic extents and coordinates may remain
approximate; its candidate-count optimization is explicitly outside scope.

## Sequence and acceptance

1. Independently review this plan before implementation.
2. Implement A, then B, then the scoped occurrence policy/reporting in C. Keep
   modules focused on domain evaluation, coordinate algebra, and policy decisions.
3. Run targeted native tests and the eight reference cases. Explain every changed
   relation/diagnostic category; do not accept a lower finding count by itself.
4. Independently review code, then validate four main examples and ordinary
   Pipeline smoke tests. Scan the fixed catalog on a frozen snapshot.
5. Report exact improvements, adopted assumptions and remaining precision gaps.
   No post-scan hotfixes. This is P2-stage acceptance, not new backend latency
   accuracy or WS support.

## A checkpoint

A passed independent review and 242 native tests. The eight-case reference run
completed in 84.19 seconds under `p2-diagnostics-20261027-r1/a-cases` on
`tileops-jp`. Varlen's two cyclic participation findings and all cyclic
participation findings in the three Paged Prefill cases disappear after scope
evaluation; their address and inherited findings remain. The other four cases
retain their findings. Same-round products, memory closure, and issue/sync edge
sets are identical for all eight cases: the removed findings did not represent
missing applicable edges in this run. Nonzero-minimum, alternating-predicate,
symbolic-extent and widened-scope self-proof counterexamples pass in the final
`p2-diagnostics-20261027-r2` native snapshot. B and C remain separate work.

## B checkpoint

B passed independent code review and 248 native tests. The frozen eight-case
run under `p2-diagnostics-20261027-r3/b-cases` completed in 75.16 seconds.
Group Conv1D same-round findings decrease from six to two: quotient coordinates
and address frames are represented, while compact-domain exactness remains
explicitly unproven. Paged Prefill fp8/plain findings decrease from 19 to 15,
and rope from 14 to 11. Varlen remains clear; Grouped GEMM, MoE and TopK retain
their findings. Across all eight cases, emitted RAW/WAR/WAW, issue and sync edge
identities/distances are unchanged. Address/frontier representations become
more informative; their remaining precision findings are not hidden. Results
and relation-set comparison are recorded in the frozen snapshot's `b-delta.json`.

## C pre-scan checkpoint

Independent review identified a mixed-predicate counterexample: an unknown
coordinate-independent flag must not allow a second symbolic thread predicate
to pass issue eligibility. The implementation now checks each query and keeps
both endpoint decisions. Independent re-review passed. The final frozen native
snapshot (`p2-diagnostics-20261027-r6`) passes 257 tests in 4.63 seconds, including
the mixed-predicate counterexample and memory/rendezvous isolation checks.
The four main examples and an additional GEMM configuration preserve default
estimates and source coverage. The frozen 273-case scan completed in 866.76
seconds: 252 P2 executions, 29 applicable cases / 34 scopes, 22 without local
findings, seven with findings, no new P2 execution/report failures. All 267
bundles pass artifact consistency checks. Full structural/edge comparison is
not yet signed off: serialization includes unordered protected-variable lists
and opaque expression object representations. Do not interpret this checkpoint
as a completed semantic-equivalence audit. The next design replaces semantic
admission and separates adopted assumptions from unresolved report findings;
see `p2-relation-decisions-and-reporting-plan.md`.
