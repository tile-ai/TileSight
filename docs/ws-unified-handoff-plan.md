# WS workload side branch and P2 output binding

Status: thin output binding implemented, independently reviewed and validated.
This contract supersedes the
representative-task and P1 parser-replacement proposals in earlier revisions.

## Consumer boundary

    P1 prepared WS structure -----> existing WS P2 semantic solver
              |                               |
              +-> count / mean-work table ----+ output binding
                                               |
                                       common P2 product -> P3

Averages are a P1 side product. Only the P2 output-binding layer consumes them.
The P2 solver does not import workload modules, receive averages, change its
structure, or change integer protocol counts. The existing task-bound predicate
preparation remains in the parsing route. Averaging must not replace it.

This is intra-CTA task-load averaging. All task rows share the existing selected
CTA context; inter-CTA selection and its approximation record remain independent.
Ordinary WS without outer tasks uses original quantities unchanged.

## Side product

Keep one row per original prepared operation, with source, actor, owner, phase,
serial identity and legal outer-task coordinates. Resolve the invocation count
f_o(k) from existing prepared expressions; enumerate only numeric counts, not
new operation trees. Average over the complete owner domain, preserving zeros
and unknown values. Headers belong outside the loops they introduce. An
outer-only prefix is not duplicated across inner tasks.

Use already-bound workload facts for quantities. The average side branch and
binding layer do not interpret unit-work formulas, tensor contents or barriers.
Existing P1 instance mappings and bound per-task count facts may supply a missing
slot-variant count. This is a keyed numeric join, not another expression parser;
record its provenance and check agreement with already-known counts. No named
kernel route or selected real task is used. In particular, these 22 GQA variant
predicates have already been resolved by existing task preparation.

The mean row carries per-owner-task quantities, total quantities, exact rational
mean counts, operation references and assumptions. cap16 weights are included
once in represented counts and bound quantities. Empty populations and unknown
populations remain distinct. Missing joins remain specific numeric findings;
they do not invalidate successfully parsed P2 dependencies.

## Thin P2 binding

After semantic analysis, attach a separate workload-binding field to the P2
result. It contains the original per-invocation work view, the selected mean-work
view and explicit links from original prepared IDs to existing P2 endpoints and
thread events. Use P1's operation-instance mapping; never match solely by name.

The binding layer must preserve the exact P2 structure, operations, participants,
accesses, buffer slots, relations, barrier states, round axes and trip counts.
It does not merge events, solve dependencies or construct another Program.
P3 receives the same output type for ordinary and averaged WS.

Replacement changes numerical quantities only. Units must remain explicit:

- M is mean work per owner task.
- S is scheduled invocations per the same owner task.
- Per-invocation work is M/S, with the existing event allocation fraction applied
  once. This replaces original work; it is not added to it.
- A whole-program count cannot be substituted for S without converting owner
  multiplicity. The API requires the per-owner-task domain explicitly.
- Zero S with positive M is a binding error. Unknown S remains unknown.
- A source operation split into thread events retains its allocation fractions;
  copying the full M to every event would duplicate work.

Existing finite task/event inventories are parsing/audit products. Do not attach
per-task mean work directly to every concrete event as if it were per-invocation
work. The downstream periodic converter must provide its scheduled invocation
measure before replacement. Its current pending status is not repaired by
inventing Loop(1), changing protocol counts or fabricating latency.

## Files

- `workload/ws_counts/`: original-P1 count tables, numeric fact joins and mean work.
- `ws_projection/binding.py`: thin P2 output attachment and quantity replacement.
- `ws_dependency/contracts.py`: optional output binding field only; solver unchanged.
- `scheduling_plan/pipeline_output/`: final P2 contract and assembly; P3 has one
  input. See [P2 output unification](p2-output-unification-plan.md).

Retire actual-task coverage checks and W/(T*R_selected) allocation proposals.
Do not retire existing task-bound parsing as part of this change. The old
standalone allocator remains an explicit historical audit until cleanup; it is
not a fallback. Compact periodic backend conversion remains a separate existing
integration requirement.

## Verification

1. Independently review the consumer contract and measurement domains.
2. Test count joins, nested owner denominators, zero/unknown counts, source/actor
   identity, cap16 once, event fractions and work conservation.
3. Assert all semantic P2 fields are unchanged by binding. Changing a mean must
   change only quantities; disabling averages must preserve original work.
4. Run four examples, then targeted persistent causal/noncausal GQA and Shared
   Expert. Inspect numerical binding and original relation equality. No full
   corpus scan is required for this thin-layer increment.
5. Report binding completion separately from periodic Program/timing readiness.

## Existing evidence

The r21 count checkpoint passed 30 native focused tests. Main examples retained
prior behavior: GELU/Sum complete, GEMM/GQA pending periodic backend conversion.
The raw count audit produced 154 Shared Expert, 463 noncausal GQA and 415 causal
GQA rows. Each GQA had 22 unresolved original-scope slot-variant count rows.
All 22 source sites in each case were subsequently matched to 176 task-bound
operations in the validated n11 P1/P2 artifacts. All predicates were present,
with zero P2 diagnostics. Independent oracles verified 512/260 KV generations
and 14 cross-task free-buffer handoffs per case. Therefore the count-side input
position does not indicate missing buffer or barrier parsing capability.

## Output-binding checkpoint (2026-11-02, r22)

The native focused suite passed 44 tests. A subsequent local report-consumer
check passed with the related binding suite (14 tests). Independent code review
covered duplicate input identities, preservation of upstream findings, unknown
owner populations, allocation conservation and replacement provenance. The
final report fix was independently rechecked (2 tests passed); review has no
remaining blocking findings for this binding layer.

The four main examples retained their previous outcomes. GELU and Sum produced
126.7032036458077 us and 43.63539435386268 us respectively. GEMM and GQA retained
their explicit pending periodic-conversion status; no WS latency is claimed.

Shared Expert completed the real output-binding audit: 154 mean rows and links,
171 conserved quantities, no row or link findings, and no P2 diagnostics. Every
semantic P2 field retained its object identity across attachment. Persistent
noncausal GQA also passed: 463 complete rows and links, 623 conserved quantities,
no row or link findings, no P2 diagnostics, and unchanged semantic fields.
Persistent causal GQA passed with the same checks: 415 complete rows and links,
573 conserved quantities, no row or link findings, and no P2 diagnostics.
Both GQA count tables are complete after joining existing task-bound facts.

For noncausal GQA, the numeric mean join took 0.042 s and output attachment
0.364 s. The count and workload evaluation stages took 218.016 s and 239.088 s;
their cost remains a performance follow-up, separate from the thin binding.

Native artifacts are retained under
`/data/home/ang.gao/development/ws-timing-20261102-r22/` (the `examples` and
`binding` directories and `binding-check.log`). The audit command is:

```sh
python -m tools.validate_ws_workload_binding --output-dir reports/ws-binding \
  --case shared-expert-dense-down \
  --case unmapped-gqa-ws-persistent-noncausal-8192 \
  --case unmapped-gqa-ws-persistent-causal-8192
```
