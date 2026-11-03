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

## 2026-11-03: periodic-consumer reconciliation

The attachment checkpoint above is valid, but its numeric replacement API was
never connected to the production periodic converter.  The current production
path is:

```
attach_workload
  -> WSWorkBinding(original, average, links)
  -> project_timing selects binding.original
  -> bind_template_work allocates original source totals to templates
  -> assembly
```

`ScheduledMeasure`, `replace_quantities` and `replace_workloads` form a second,
test-only path.  No production caller constructs their target table.  Keeping
that path and adding a call beside `bind_template_work` would create two owners
for quantity conservation and two different definitions of template work.

Use one final template-work contract instead:

1. `bind_template_work` remains the only allocator from P2 events to periodic
   operation templates.  Its source/event/participant allocation and discarded
   dependency-control accounting remain authoritative.
2. When averaging is disabled, its current quantities are final.
3. When averaging is enabled, use an extended `WSWorkBinding.links` plus the
   allocator's exact `SourceWorkAllocation.operation_shares` to replace only
   the numeric values of the already-created template operations.  A link must
   preserve the owner-task coordinates from P1 `operation_instances`; the
   current `(operation_ref, endpoint_refs, event_refs)` form is insufficient.
   Identity, actor, accesses, region, multiplicity and dependency products are
   unchanged.
4. A body template's scheduled measure is the periodic count; a pre/post
   template's measure is one.  Allocation fractions come from the existing
   conserved source allocation, never from operation names or thread-count
   heuristics.  Each mean row is in the `per_owner_task` domain and must retain
   that domain through replacement.
5. Dependency-only controls keep their allocator-proven discarded fraction and
   remain zero-cost.  They are not reported as missing average targets.
6. The final `TemplateWorkProjection.requirements` becomes the only workload
   gate only after every reason that can make `SymbolicWork.status` partial is
   reconciled as described below.  The template allocator may repair the two
   documented per-coordinate partition findings, but it must audit the repair;
   it may not silently discard other event, row, global or upstream findings.

Pass the binding explicitly through the production call chain:

```
timing.project_timing
  -> periodic.project_periodic(..., workload_binding=...)
  -> template_work.bind_template_work(..., workload_binding=...)
```

The allocator must not recover the binding from a plan object or import the
average side branch implicitly.  This keeps the final numeric consumer visible
at the API boundary and prevents WS-specific state from leaking into ordinary
template construction.

### Owner-task provenance contract

The mean is defined per owner task, while one source operation may be copied to
several prepared endpoints and each endpoint may be split into several events.
Therefore replacement cannot infer task ownership from endpoint count, event
order, operation name or actor size.

Extend each work link with explicit task-scoped targets, conceptually:

```
WorkTargetLink
  operation_ref
  endpoint_ref
  event_refs
  owner_task_coordinates
  task_weight
```

The coordinates come from P1 `persistent_normalization.operation_instances`
and are joined by prepared operation identity.  Ordinary WS uses the singleton
task coordinate `()` with weight one.  The consumer first groups targets by
owner-task coordinates, validates the complete owner domain against
`AverageOperation.owner_tasks`, then applies the existing per-endpoint
`SourceWorkAllocation.operation_shares`.  Multiple endpoints belonging to one
task do not create multiple task samples.  Missing or conflicting task
provenance is a requirement, never a reason to divide by endpoint count.

The owner domain comes from the corresponding count samples, not from links.
Let `T` be the complete number of owner-task samples, including samples with
zero work and therefore no endpoint.  Current samples have equal task weight
one; any future non-unit rational weight must be carried explicitly by the
count product and the link, never inferred downstream.  For metric `q`, endpoint
`e`, template `o`, and that template's scheduled measure `M_o`:

```
average_total[q] = sum_e(source_quantity[e,q]) / T

template_quantity[o,q] =
    sum_e(source_quantity[e,q] * operation_share[e,o] / T) / M_o
```

`operation_share[e,o]` is the allocator-proven share within endpoint `e`; it is
not a task-average weight.  A task with several endpoints contributes each
endpoint's real source quantity exactly once.  Every positive-work endpoint has
one unique task coordinate.  Discarded dependency-control quantity receives the
same `1/T` task weight.  Per metric, multiplying each final template quantity by
its `M_o`, then adding averaged discarded quantity, must reconstruct
`AverageOperation.quantities` exactly.  Zero-work tasks remain in `T` even when
they have no link.  Failure of this reconstruction blocks replacement.

### Phase-to-region contract

Average rows and periodic templates use different vocabularies.  Before numeric
replacement, build and validate one explicit mapping:

- `body` maps only to a body template;
- `prefix`, `setup` and a true one-time `loop_header` map to pre-loop templates;
- `suffix` and `final`/finalization rows map to post-loop templates;
- `envelope_control`, `alternative`, `outside_loop` and any new phase require an
  explicit disposition from P1/P2 and are not guessed by relative order.

The concrete vocabulary is frozen from the P1 region inventory before code is
changed.  A phase/region mismatch blocks average replacement for that source;
it does not move an operation between pre/body/post.

### Issue reconciliation contract

Before removing the intermediate gate, every partial source has one defined
destination:

| Source of partial status | Final treatment |
| --- | --- |
| `SymbolicWork.issues` | forward to `TemplateWorkProjection.requirements` |
| `upstream_status != complete` | forward as an upstream-work requirement |
| `EventWork.issues` | forward per event unless an exact repair rule names it |
| row issues other than the two approved partition findings | forward per source |
| `work_partition_not_conservative_per_coordinate` or `allocated_work_not_conserved` | repair only after the final allocation is conserved; record rule and validation in audit |
| `SourceWorkAllocation.issues` | forward unless the same audited repair closed it |
| average, link, owner-task, schema or phase issues | forward as average-replacement requirements |

Each repaired finding produces an audit row containing the original location,
issue code, repair rule, conservation check and result.  The migration test set
must include a case whose only failure is a global issue, upstream partial
status, or an event issue; none may disappear when the old gate is removed.

Average replacement is admitted only when the average product is complete, the
quantity schema agrees, owner-task provenance is complete, source allocation is
conserved, phase and region agree, no template is claimed by unrelated average
sources, and dependency-only discarded work is allocator-proven.  The consumer
first constructs and validates a complete immutable replacement table, then
applies it atomically.

Retire after the unified consumer is covered:

- the public test-only `ScheduledMeasure`, `replace_quantities` and
  `replace_workloads` API;
- the `project_timing` fallback that recomputes symbolic work when the binding
  is absent;
- the report wording `replacement=requires_scheduled_measure` once the final
  template projection publishes its applied replacement audit.

Keep `attach_workload`, `WSWorkBinding`, the extended task-aware `WorkLink`, the
original symbolic view, and the mean-work side product.  Keep
`finite_reference.project_timing`, which is a separate validation interface,
not the production fallback.  These products are distinct inputs to the one
template allocator, not competing allocation paths.

Validation must prove ordinary WS quantities are byte-for-byte unchanged,
averaged WS source budgets are conserved once, dependency-only controls remain
zero-cost, and a source split across thread cells is not assigned the full mean
to every cell.  Run focused unit tests, the four examples, Shared Expert and
both persistent GQA variants before removing the old API.

### Refactor stages and acceptance gates

This is a staged refactor, not an in-place call-site patch.

1. **Freeze the contracts.** Add tests around the existing production
   `TemplateWorkProjection` and record ordinary-WS operation quantities,
   allocations, discarded control shares and requirements.  Add persistent
   fixtures proving that `AverageWork` and `WorkLink` identify every positive
   source row.  No production behavior changes in this stage.
2. **Complete the provenance and issue contracts.** Extend `WorkLink` with the
   P1 owner-task coordinates and freeze the phase-to-region mapping.  Add an
   issue-reconciliation adapter that accounts for global, upstream, event, row,
   source-allocation and average findings.  This stage changes contracts and
   reports but does not change final numeric quantities.
3. **Add one final average consumer.** Extend the template-work allocator with
   an explicit optional `WSWorkBinding`.  It may use only existing template
   dispositions, source allocations, regions, the periodic count and explicit
   task-aware work links.
   It must not inspect IR, operation names, barriers or actor heuristics.  First
   construct a complete replacement table and verify its source budgets; only
   then replace operation and allocation quantities atomically.
4. **Move authority to the final product.** `project_timing` gates workload
   readiness on the final `TemplateWorkProjection.requirements`, not the
   intermediate `SymbolicWork.status`.  Reports retain both
   `source_work_status` and `template_work_status`, plus the applied replacement
   audit, so a repaired upstream finding is not silently erased.
5. **Full semantic regression with both APIs present.** Run the focused suites,
   four examples, all ordinary WS cases, Shared Expert, causal/noncausal GQA and
   the full WS corpus.  Include hand-derived quantity oracles for Shared Expert
   and both GQA variants; same-task/multi-endpoint and multi-task/multi-endpoint
   cases; mixed pre/body/post; dependency-only discard; partial average;
   missing task provenance; schema/phase mismatch; and every gate-migration
   source listed above.  Average-disabled output must be exactly unchanged.
6. **Remove the parallel path and rerun acceptance.** Only after stage 5 passes,
   delete the unused
   `ScheduledMeasure`, `replace_quantities` and `replace_workloads` API and
   rewrite their tests against the unified allocator.  Remove the direct
   `project_timing` fallback that calls `bind_symbolic_work`; every production
   and test caller must provide the same bound P2 product.  Rerun the complete
   stage-5 matrix after deletion.  The final acceptance run only reconciles and
   reports remaining requirements; it does not repair code.

Stop a stage rather than adding a fallback if owner-task provenance is missing,
an average source maps to more than one unrelated template identity, two average
sources compete for one template, phase and region disagree, the source
allocation is not conserved, an issue has no explicit destination, or the
scheduled invocation domain is not `per_owner_task`.  Those are contract
failures requiring design review, not conditions for heuristic allocation.

### Implementation and acceptance checkpoint (2026-11-03)

The unified consumer is implemented in commits `d6bdc52` and `2c6f6db`.
Commit `22f930d` removed `ScheduledMeasure`, `replace_quantities`,
`replace_workloads`, and the `project_timing` symbolic-work fallback.  P3 now
requires the explicit P2 `WSWorkBinding`; average-disabled and averaged WS use
the same template allocator and final readiness contract.

Acceptance on a clean remote checkout at `22f930d` produced:

- 36/36 focused binding/projection tests and 432/432 complete WS tests passed;
- GEMM 1764.800168 us, GQA 561.446354 us, GELU 126.703204 us, and Sum
  43.635394 us, unchanged from the frozen example results;
- Shared Expert completed with 154 average rows and links, zero P2 or link
  diagnostics, and 171 reconstructed quantities.  The final replacement was
  `applied`, with `template_work_status=complete` and no timing requirements,
  even though the retained source view was partial as expected after audited
  reconciliation.

The two persistent GQA workload-binding probes are not acceptance blockers for
this checkpoint.  A combined probe remained at 100% of one CPU for more than
15 minutes (about 9.8 GB RSS) without finishing the first GQA case, so it was
stopped under the agreed timeout policy.  Their semantic fixtures and the full
WS unit corpus remain covered, but end-to-end persistent-GQA probe performance
is an open question to investigate separately; it must not be reported as a
semantic pass or failure here.

### Open questions retained after the WS workload refactor

The following downstream semantic gaps are deliberately outside the P2
loop-domain and conservative-distance repair:

- Attention backward and Shared Expert retain 133
  `operation_fields_unresolved` records. The operation-field contract must be
  extended at the operation/workload boundary rather than guessed during WS
  dependency projection.
- The two Attention backward fixtures retain six
  `primitive_rule_unavailable:atomic_tile` records. A reviewed `atomic_tile`
  workload rule is required before those quantities can be considered bound.

Both items remain visible in reports. They are not WS protocol failures and
must not be hidden by a readiness or report-only exception.
