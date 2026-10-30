# WS preparation of value-expression alternatives

## Observed gap

At `db9ea43`, the two Paged Decode cases each have four
`ws_operand_guard_unresolved` records; Sliding Varlen Attention has three.
They concern reads and division under `if_then_else` tests of the computed
`logsum[i]` value. The value is unavailable statically, but the operation sites,
read operands, condition locations and polarities are present. No barrier or
thread-domain failure is involved in these eleven records.

## Scope and contract

Change only `scheduling_plan/ws` preparation and its report. Ordinary P1 already
models potential value reads conservatively; do not invoke its parser, change
structure selection, or broaden the shared expression resolver. Retain the
WS-only ownership boundary introduced by the preceding correction.

1. Attempt the existing indexed guard query and actual-coordinate substitution.
   Keep known or symbolic prepared conditions unchanged. Never replace the main
   loop coordinate, evaluate tensor contents, or invent a Boolean result.
2. When an indexed `lazy_branch` guard is not statically resolved, a known
   value-only site (load, scalar expression, or centrally registered pure value
   call) may use `conservative_union`. Both alternative value/read sites remain
   represented with their original polarities. This is a potential-read model,
   not a claim that both arms execute or that a numeric result is known.
3. Keep query failure status and reasons, original condition, use/path identity
   and modeling decision in the report. Conservative handling is an assumption,
   not a blocking preparation diagnostic. Do not suppress other operation,
   address, context, weight or structural diagnostics.
4. A missing indexed use or invalid child path remains an implementation gap.
   Do not apply this value-only rule to writes, atomics, collectives, async
   operations, synchronization, unknown calls, structural branches or thread
   membership. These require their own effect/protocol policies.
5. A statically excluded operation remains inactive even if another nested
   condition is conservative. Preserve existing inactive handling without
   evaluating dead operands. Workload formulas, weights, issue order and
   participation are unchanged; the future WS P2 consumer must honor the
   explicit alternative/assumption record rather than infer definite execution
   from absence of a diagnostic.

## Review and validation

Independent plan review precedes implementation, followed by code review.
Add tests for two unresolved numerical alternatives, exact/false conditions,
symbolic main coordinates, missing query information, effectful alternatives,
and report preservation of original condition and unresolved reason. Verify
operation IDs, work references, weights and participant facts are unchanged.

Run four examples first, then the three target cases. Finally freeze and scan
all 273 P1 cases, comparing with `ws-scope-20261029-r1/full-scan`. Expect these
three cases to lose only the eleven addressed diagnostics; report any other
changes without unrelated hotfixes. Do not claim WS P2 or final latency support.


## Implementation and targeted acceptance

Independent plan and code reviews passed. `PreparedGuard` retains the original
indexed condition separately from the query result. The report publishes query
status, reasons, use/path/polarity, and an instance-owned modeling decision.
`conservative_union` records explicitly state that execution is not definite;
`operand_guard_assumption_count` counts operation/guard records, not distinct
source predicates. No operation or guard is removed to obtain a complete status.

The guard walker stops querying nested guards after a known-false enclosing
alternative. Missing use/path, other guard kinds and effectful sites keep their
existing diagnostics. Tests include a real source expression mixing a pure
alternative with `call_extern`, and existing tests cover symbolic main-axis
preservation, actual inner bindings and inactive WS operands.

Native validation: 114 focused tests plus the added real effectful-alternative
test passed; 111 downstream/example regression tests passed. The batches overlap.
Four examples preserve status, workload and estimate against the preceding
snapshot. GELU remains 126.7032036458077 us and Sum 43.63539435386268 us;
GEMM/GQA P1 remain complete, with WS final latency still pending P2.

| Target case | Previous guard diagnostics | Current diagnostics | Assumption records | Preserved operations |
| --- | ---: | ---: | ---: | ---: |
| `attention-mha-paged-decode-nosplit-k8192` | 4 | 0 | 4 | 79 |
| `attention-paged-decode-nosplit-k8192` | 4 | 0 | 4 | 76 |
| `attention-sliding-varlen-s8192` | 3 | 0 | 3 | 139 |

The three P1 reports are complete. Their operation records outside guard metadata
are identical to the preceding reports. Roles, loops, weights, participation,
source order and handoff groups are preserved. Tree/header comparisons normalize
only the printed ordering of the `protected_variables` set; they do not normalize
operation order or loop axes. Independent artifact review confirmed these facts.

Evidence root: `/data/home/ang.gao/development/ws-operand-20261029-r1/`.
The targeted comparison is in `targeted-comparison.json`; four-example artifacts
are in `examples-r1/`. The frozen 273-case scan is in `full-scan/`;
the final comparison is in `comparison.json`.
No GPU or NCU collection is used.

## Frozen repository scan

The scan finished in 859.29 seconds against TileOPs
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
Its 245-file source/catalog digest is
`085891a150fe9dd4633ba170024af47cbccb571d40154e7be2fe1890867b49e6`.

| P1 outcome | Before | After |
| --- | ---: | ---: |
| Complete | 220 | 223 |
| Complete with local diagnostics | 32 | 29 |
| Entry or capture failure | 21 | 21 |
| Report generation failure | 0 | 0 |

Among 36 WS cases, 32 now have no local preparation diagnostics and four retain
diagnostics. All 216 captured non-WS cases are unchanged. Structure and branch
selection reports, operation records outside guard metadata, and entry-failure
case identities match the baseline. No new diagnostic case was introduced.

The three target cases account for all complete-status improvements. The same
rule also handles two value-expression guards (`0 < lo[0]`) on load sites in
Grouped GEMM Tight; its
structural diagnostics are unchanged. Thirteen operation/guard assumption
records remain visible across these four cases. These are P1 preparation
results, not claims of complete WS dependency solving or latency support.

Independent final artifact review passed: all 36 WS reports, the 216 non-WS
cases, unchanged entry failures, and all thirteen assumption records were
checked without unexplained regressions.


## Separate structural questions

Inspection of the preceding frozen reports identifies different requirements
behind the remaining structural conditions:

- FP8 Dense Attention and both Persistent GQA cases retain slot/parity tests of
  `gi_kp`, `gi_vp`, `gi_kc*` and `gi_vc*`, reported as
  `loop_state_rule_unavailable`. Dense Attention also has a threshold test such
  as `2 <= gi_vp[0]`. Their relation to nested handoff loops requires a separate
  state/iteration design; potential value reads do not determine protocol state.
- Grouped GEMM Tight retains conditions involving `num_blocks`, `s_cum[mid+1]`
  and `rows`. Reaching definitions, evolving indices and supplied-input lookup
  contribute to these diagnostics. Their effect on loop headers and participant
  ranges is outside this value-alternative correction.
- Dense FP8 Attention also retains 54 operand records under
  `unknown_call_evaluation`, involving external FP8 transpose, TMA, rescale,
  accumulation and store implementations. These are not unresolved numerical
  `if_then_else` alternatives. Their external-call semantics require separate
  treatment; the value-only policy intentionally leaves them unchanged.

Do not generalize the conservative-value rule to these structural conditions.

## Open question: external FP8 implementation semantics

Status: deferred by user decision; outside the current WS structure and loop
grouping work. The frozen `attention-dense-fp8-s8192` report retains 54
`unknown_call_evaluation` operand records associated with external implementations.
These are repeated operand records, not 54 distinct external functions.

Future work must define how external FP8 transpose, TMA load, accumulator
rescale/update, and output-store implementations expose access effects,
workload and synchronization/completion semantics. A function name or argument
pointer alone does not establish those facts. The source operation and specific
missing semantics must remain visible; do not classify an external operation as
a pure value expression merely to remove preparation diagnostics.

This deferral does not defer investigation of the same case's nested handoff
loop groups or evolving slot/phase state, which are separate WS concerns.

## Open question: demanded memory values and loop element provenance

Status at `9fe47d3` (2026-10-30): WS-only demanded-element queries, bounded loop
queries, full-CTA publication and same-thread upstream reads passed independent
review and the 273-case scan. Ordinary queries retain their previous behavior.
See the [value-query design](ws-demanded-values-plan.md) and
[publication validation](shared-value-publication-plan.md).

`moe-grouped-gemm-tight` invokes the real TileOPs `MoeGroupedGemmKernel` /
`M_GROUPED_TIGHT_PSUM` template from pinned revision `ec7637d9`; the catalog
supplies its configuration and input values. It is not a synthetic parser
kernel. The prefix total (`s_total[0] = 16`), role wave counts (`1`) and inner
`k_iters` extents (`2`) are now parser results. The former inability to follow
`s_total[0] -> s_cum[8]` across thread-zero write blocks is resolved within the
reviewed WS contract.

The user has explicitly deferred the remaining queries until after WS wiring:

| Remaining item | Current evidence | Future scope |
| --- | --- | --- |
| Binary-search state | Two `s_cum[mid + 1]` comparisons retain unresolved `lo`/`hi` state through the loop; address lookup cannot finish. | Review the use-point definitions, loop entry and update selection for the demanded scalar state. |
| Derived row bounds | Three conditions involving `rows` inherit that state gap and an unresolved supplied-input index. | Recheck after binary-search state is resolved; do not inject row counts or create another value parser. |

Each of structure and selection now has five unresolved queries, down from 25.
P1 retains five `ws_condition_unresolved` records. These are query records, not
five additional kernels. Preserve them in downstream reports; do not claim the
whole case or its WS latency is complete. Their resolution is not a prerequisite
for wiring the main GEMM/GQA examples.

General-path finite-loop expansion, symbolic element addresses outside the
current contract, named/split publication and dynamic repeated publication
epochs remain open. Publication here establishes a queried value, not a
scheduling edge; keep it separate from P2's barrier dependency solver.

### Original frozen findings (historical; superseded above)

The original gaps were distinct:

- Even `shared_control[0] = 16` followed by a read remains
  `memory_version_unresolved`; adding shared synchronization does not currently
  make that value query resolve. The write is indexed, but the resolver does
  not follow shared memory versions to element values.
- `s_total[0]` is traceable through its branch join to `s_cum[8]`. Resolving that
  value additionally requires indexed loop provenance: which iteration wrote
  an element, which preceding element/version the RHS reads, and how the loop
  entry and exit connect. Existing private-scalar recurrence support does not
  provide this array-element query contract.
- The fixture computes the shared table on thread 0 and reads it after a CTA
  synchronization. Future value analysis must distinguish writer participation
  from reader participation and retain the publication boundary.

Frozen input values imply `s_cum = [0,2,4,6,8,10,12,14,16]`, `num_blocks = 16`
and `num_waves = 1`; these were manual deductions at that historical checkpoint.
Do not inject those constants or mark the case resolved. Preserve source
definitions, query reasons and affected loop-header diagnostics in reports.

On resumption, design the demand-driven element query identity (storage/view,
address, definition version, use location and loop coordinates), then review
direct-write, conditional-write, cross-thread publication and bounded loop
queries separately. Do not turn structure traversal into general tensor
execution or alter workload/dependency parsers to reconstruct these values.

The separately discussed use of branch-entry facts remains a distinct resolver
item; resolving `k_iters` alone would not resolve the shared table or establish
complete support for Grouped GEMM Tight.
