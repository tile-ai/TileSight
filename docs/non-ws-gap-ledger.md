# Non-WS staged latency gap ledger

Status: classified after throughput mapping, 2026-11-04.

Source scans:

- complete staged baseline:
  `/data/home/ang.gao/development/nonws-staged-full-20261103-r4`;
- throughput rerun:
  `/data/home/ang.gao/development/nonws-throughput-mapping-20261104-r1`.

Of the 216 cases classified as non-WS, all complete P2.  After adding the
width-derived CUDA integer throughput mapping, 151 produce complete latency.
The remaining cases split at the public `analyze` boundary as follows.

## Before analyze: 56 cases

These cases contain explicit ProgramTable or primitive-binding requirements.
No backend operation is fabricated, so `analyze` is intentionally not called.
Requirement families overlap by case.

| Requirement | Cases | Records | Owning layer |
| --- | ---: | ---: | --- |
| `operation_fields_unresolved` | 28 | 1715 | workload/instance-work binding |
| `copy_conversion_needs_explicit_endpoint_mapping` | 24 | 44 | access/primitive binding |
| `cross_region_target_constraint_pending` | 1 | 113 | P3 target projection |
| `primitive_rule_unavailable:atomic_scalar` | 6 | 8 | primitive binding |
| `numeric_trip_count_missing` | 4 | 5 | structure/workload aggregation |
| `fill_storage_mapping_pending` | 3 | 4 | primitive binding |
| RNG init/sample rules | 1 | 2 | primitive binding |
| scan rule | 1 | 1 | primitive binding |
| compound-group target projection | 1 | 1 | P3 target projection |

The largest family is not a dependency failure.  Its underlying findings are
unresolved operation count, read/write bytes, FLOPs, physical participant
count, partial-participant logical elements and one unresolved instance weight.
Representative groups are pooling and ArgMax/ArgMin; NSA/Paged/Varlen
attention; GEMV/grouped GEMM; Mamba/GDN/GLA; FFT; and MoE alignment.

The copy-conversion family likewise already has source and destination access
records, but lacks a declared conversion endpoint contract.  It covers BMM,
DeltaNet/GDN recurrence copies, DSA/NSA attention and two unmapped examples.

### Engineering-size audit

The requirement counts above are instance counts.  They must not be used as
implementation-size estimates: loops and representative-instance projection
can duplicate one source operation many times.

`operation_fields_unresolved` contains 1,715 instance requirements but only
875 unique `(case, source operation)` pairs.  Those pairs reduce to a small
number of owning contracts:

| Root contract | Cases | Unique source operations | Notes |
| --- | ---: | ---: | --- |
| logical/physical participant domain | 21 | 751 | one domain-to-count rule; unresolved byte/FLOP/count quantities are consequences |
| P1 instance weight | 1 | 56 | NSA TopK only; 896 projected instances amplify these 56 sources |
| source-work identity join | 5 | 62 | `workload_fact_missing`; sampled rows are normalized-source identity mismatches, not 62 unknown operation rules |
| symbolic copy extent | 2 | 4 | NSA Compress and TopK |
| reduction combine geometry | 2 | 2 | two small-batch GEMV cases |
| atomic update geometry | 1 | 1 | overlaps the participant-domain group |

The dominant operation names (`mul`, `load`, `store`, `add`, `convert`, and
comparisons) confirm that this is chiefly a shared counting-domain problem,
not a missing primitive vocabulary.  The largest affected cases are AvgPool3D,
Paged Attention variants, FFT, MoE scan, MaxPool2D and grouped GEMM.

The first concrete cause was repaired by moving logical counting-domain checks
out of the WS helper and removing role ownership from numeric authorization.
The 573 catalog records now all report the next specific cause:
`logical_participant_membership_unresolved`.  Their physical thread boxes are
generally available; ordinary participant construction marks membership
inexact when any execution predicate is unresolved, including CTA-, logical-
or data-dependent predicates that do not alter thread membership.  Structure
must separate execution certainty from thread-membership certainty before the
workload formula can remain numeric.  Physical-thread-only work is similarly
held when the participant domain is not represented as one reliable exact box.
The later primitive binder still rejects the whole row when it sees either an
issue or a `None` quantity; that admission change remains separate.

### Source identity after scenario normalization

The source-work identity join is not an operation-vocabulary gap.  Workload is
bound before P1, while representative-CTA selection may normalize the selected
tree again.  Removing a structural wrapper can change an occurrence such as
`then/body` into `then` even though the underlying source operation and its
expression path are unchanged.  An exact join on the normalized occurrence then
loses an existing workload fact.

The source structure and local workload fact are authoritative.  A normalized
occurrence is only a scenario-local placement.  Because an operation may pass
through more than one normalization (initial selection, representative-CTA
selection, segmentation and later structural reduction), this cannot be a
single old-ID/new-ID repair.  Every operation carries one immutable source-work
identity plus a composable lineage of scenario-local placements.  A transform
copies the immutable identity to every retained or cloned operation and appends
one provenance step; removing another wrapper later does the same.

Do not overload `OperationInstance.source_operation_id`: P2 uses that field to
look up the current `PlannedOperation`, so changing its meaning would alter the
P2 interface and dependency logic.  A detached adapter after P1 publishes a
side table from the current operation/instance to its immutable `workload_ref`
and lineage; it is not stored in `ExecutionStructure` or `PipelineOutput`.
`instance_inputs` consumes that table when joining workload; P2 and P3 ignore it and
continue to consume the unchanged current operation ID and instance topology.
Instance-work must not walk the lineage or recover an owner by fuzzy path
matching.  A transform that genuinely merges several source operations must
publish an explicit multi-source aggregation instead of choosing one identity.

The P1-to-instance-work handoff also carries the selected
logical-element/participant domain so
that choosing an arm can close a previously conditional count without rerunning
workload classification.  Reports retain the lineage for auditing, while normal
workload consumers use only the immutable source-work reference and current
instance ID.  P2's contracts and consumers remain unchanged.

Remove this gap only after tests cover repeated wrapper removal, multiple
selection passes, one-to-many clones, repeated normalized occurrences and
ambiguous source paths, and demonstrate that one source fact is neither lost nor
charged twice.

### Open question: work that varies on the main Pipeline axis

The NSA symbolic-copy rows are not missing copy rules.  Their declared byte
formula is retained, but it depends on the main Pipeline variable.  P1 keeps
that variable symbolic for P2 cross-round dependency analysis, so ordinary
instance bindings cannot reduce the formula to one number.

Do not expand or concretize the dependency loop to make workload numeric.  The
future design should give workload projection a separate finite evaluation
domain, evaluate each operation per round, bind the mean to the periodic
template and report whether the distribution is nonuniform.  A singleton domain
is exact.  This is deliberately deferred and must be solved together with the
persistent-WS workload-average scalability problem documented in
`ws-pipelineplan-conversion-design.md`; both need a compact evaluation strategy
instead of materialized task/round instances.  Until then, retain the symbolic
formula and `global_transfer_bytes_unresolved` requirement.

Corrected scope (2026-11-05, supersedes the earlier grouping of TopK/MoE
conditional activation with persistent averaging): distinguish loop trip
counts/operation sizes from branch predicates. Trip counts or operation sizes
depending on an enclosing iteration use workload averaging. For a branch
predicate depending on a loop coordinate, select a representative path by
evaluating that predicate at the loop's first executed iteration; do not
average branch activation over all iterations. This is a fixed-scenario
approximation, not an exact model of iteration-varying control flow.
This representative-first-iteration branch policy applies only outside WS.
Do not apply it to any branch inside a WS scope; WS conditions remain under
the existing WS preparation/protocol rules.

For TopK's `tx < 256 - (1 << i)` with `i` starting at zero, representative
evaluation gives `tx < 255`. Preserve the thread coordinate and obtain the
corresponding participant subset rather than treating all threads as true.
For MoE's `e_start + b < e_end` with `b` starting at zero, evaluate
`e_start < e_end`; the boundary values are parameters entering this loop.
Substitution alone does not resolve unknown parameter values or prove the
predicate true. Preserve those unresolved facts for the existing scenario
policy instead of claiming an exact result.

This representative substitution is local to predicate selection: it does not
replace the symbolic loop axis in addresses or cross-round dependency analysis.
Use the actual loop entry value, not an unconditional numeric zero; an empty
loop has no representative iteration. Record the representative predicate,
chosen path/participant domain and approximation in reports. Implementation
remains pending; this decision does not change established WS slot/barrier
protocol handling or authorize a broad structural-pass refactor.

`copy_conversion_needs_explicit_endpoint_mapping` contains 44 requirements and
44 unique source copies across 24 cases; it is not inflated by instance
projection.  All are numeric converting copies from `float32` to `float16` or
`bfloat16`:

| Endpoint form | Source copies | Existing implementation coverage |
| --- | ---: | --- |
| register to shared memory | 34 | the WS `cast -> transfer` decomposition already expresses this form |
| register to global memory | 8 | the same decomposition already expresses this form |
| global to shared memory | 2 | needs an explicit load/conversion/store endpoint contract |

The existing conversion helper is currently wired only into WS projection.
The 42 register-origin copies should therefore be handled by moving/generalizing
that cost lowering at the common ProgramTable boundary, with dependency
endpoints rewritten once.  The two global-to-shared copies need a separately
reviewed lowering because a TMA transfer cannot be assumed to perform the
dtype conversion.  Tensor rank, tile shape and CTA projection vary, but those
are data carried by the access records rather than separate conversion rules.

## After analyze: 9 cases

These cases have a fully bound Program and enter TileSight `analyze`.

| Failure | Cases | Interpretation |
| --- | ---: | --- |
| no feasible periodic resource ordering | 3 | backend scheduling/model topology |
| unsupported `float8_e4m3fn` dtype | 3 | TileSight dtype canonicalization |
| unsupported `uint16` dtype | 1 | TileSight dtype canonicalization |
| global-to-global operation bound as `Load` | 2 | primitive binding contract bug |

The resource-ordering cases are BatchNorm train and raw DeltaNet/gated-DeltaNet
decode.  The dtype cases are FP8 quantization, two FP8 GEMM variants and TopK
selector.  The contract failures are the aligned and tight MoE contiguous
gather kernels.

## Priorities

1. Fix the two global-to-global gather bindings; they are a narrow adapter bug.
2. Add public dtype canonicalization for `float8_e4m3fn` and decide the CUDA
   issue contract for `uint16`.
3. Close the shared participant/workload representation first, then repair the
   P1 weight and source-identity joins.  Treat missing numeric quantities as
   consequences rather than adding per-operation fallbacks.
4. Generalize the existing converting-copy decomposition at the common table
   boundary for the 42 register-origin copies; design the two global-to-shared
   conversions separately.
5. Inspect periodic resource-ordering witnesses separately; do not weaken
   dependencies to obtain a schedule.

## Implementation update (2026-11-05)

The following agreed policies are now implemented and independently reviewed:
ordinary fixed-loop containment, first-round ordinary branch scenarios,
global/global copy decomposition, atomic RMW approximation, allreduce group
binding, RNG zero cost, and scan arithmetic/traffic. The dated decisions below
record their original scope; current evidence and remaining requirements are
in [latency-coverage-followup-validation.md](latency-coverage-followup-validation.md).
Full-catalog scanning is complete (213/268 latency outputs, ten gains and no
coverage losses; six changed estimates need inspection). Persistent/MLA and variable-work averaging
remain deferred; no new claim of complete latency coverage is made.

## Agreed follow-up: non-WS participant-guarded fixed loops

Decision (2026-11-05, not yet implemented): fix the topology in Structure,
before thread-domain partitioning duplicates a loop into multiple variants.
For an ordinary, non-WS loop with a common known iteration domain inside a
partial-thread guard, move the participant guard into the loop body:

```python
# Before
if tx % 32 == 0:
    for k in range(2):
        store(k)

# After
for k in range(2):
    if tx % 32 == 0:
        store(k)
```

The MoE fused-topk tail is this pattern: the 16 lane-zero participants should
share one loop topology. The body retains the original participant domains,
operation source identities and actor bindings. P1/P2 then analyze one loop;
P3 consumes its normal loop product instead of merging 16 separately analyzed
loops or serializing the thread variants. This is topology normalization, not
first-iteration branch selection and not a change to workload counting.

Apply only to non-WS scopes, with a loop-invariant thread guard and the same
known iteration domain for its participants. Preserve the loop kind, bounds,
annotations and operation provenance. Preserve surrounding one-time statements
and any sibling branch rather than moving them into the loop. Zero-trip loops
remain empty; no operation becomes active on previously excluded threads.
WS topology and protocol conditions are excluded from this transformation.

Read-only reproduction from the frozen moe-fused-topk source confirmed one
participant group containing 16 active single-thread loop variants and 16 empty
else variants. P3-C reports one compound-group projection requirement and 113
cross-region requirements, with the latter amplified by its whole-chain
ordering flag. Validate the structure correction through P2 and P3 before
deciding whether a separate C change is still necessary; do not add a special
late loop-merging path to fix this source pattern.

## Agreed follow-up: thread-allreduce binding

Related agreed follow-up: thread-allreduce binding (2026-11-05, not yet
implemented). Keep the change at the workload boundaries:

- Source-work binding and instance-work projection must consume the existing
  `collective_group` basis instead of turning it into an unresolved quantity.
  Count logical combines per reduction group and multiply by independent
  group count; do not multiply again by the threads inside each group.
  Existing instance multiplicity accounts for repetitions exactly once.
- Post-P3 tile-work binding maps the closed allreduce facts to the existing
  `ReductionComputeSpec`; the Program emitter uses its existing reduction
  translation. Preserve operation identity, actor and dependency endpoints.
- P1/P2/P3 structure and dependency analysis remain unchanged. The workload
  operation decoder already supplies reducer, group axes and logical work;
  this is not authorization to rederive them downstream from raw IR.
- Report the logical-reduction cost approximation: mathematical combine count
  does not include a measured shuffle/shared-memory communication or broadcast
  cost and is not the physical instruction count of a particular lowering.

## Agreed follow-up: RNG zero-cost approximation

Decision (2026-11-05, not yet implemented): treat RNG initialization and
sampling as non-dominant costs in this stage. Bind both to zero-duration,
resource-free events, preserving operation identity, actor, state/result
dependencies, and the existing workload invocation counts. Missing RNG cost
rules must not block latency output under this explicit policy.

Reports must record that RNG costs are ignored under the non-dominant-cost
assumption. Do not replace measured invocation counts with zero or delete the
operations. This is a final cost-binding policy, not a change to workload
counting or P2/P3 dependency analysis.

## Agreed follow-up: shared scan cost approximation

Decision (2026-11-05, not yet implemented): model memory and arithmetic work,
without expanding scan-internal synchronization or segment dependency edges.
The following effective-add count applies to the inspected TileLang CUDA
`InclusiveScanLine` implementation (32-lane segments), not every scan algorithm.

For scan-axis length N, let each nonempty segment have active length
`a_s = min(32, N - 32*s)`. For each independent scan line:

```
segment_adds(a) = sum(max(a - d, 0) for d in (1, 2, 4, 8, 16))
line_adds(N) = sum(segment_adds(a_s)) + sum(a_s for s > 0)
total_adds = independent_line_count * line_adds(N)
```

The second term adds the preceding segment's carry. For reverse scans, sum the
active lengths of all segments except the first *visited* segment for the carry
term; a partial segment can therefore change the total with direction. Zero-length
lines have zero work; a one-element line needs no add. For four forward lines
of length 256: `4 * (8 * 129 + 7 * 32) = 5024` effective additions, with 4096
logical bytes read and 4096 written for float32.

Preserve the original logical combine count as a semantic fact; expose this
implementation-cost count separately rather than relabeling it as warp
instructions. The count belongs to workload/cost-description preparation;
final binding consumes it without rediscovering the scan algorithm. If the
operation graph is decomposed into read/compute/write, use the common
normalization boundary and preserve original external dependency endpoints.
P2/P3 must not gain scan-internal dependency analysis. Report the omission of
shuffle and internal synchronization costs, and the logical traffic convention.

## Open question: atomic contention and backend cost model (low priority)

Backend follow-up is consolidated as TS-03 in
[TileSight backend open questions](tilesight-backend-open-questions.md).
The 2026-11-06 decision defers these backend questions for later discussion
with the authors; the approximation below remains in force.

Decision (2026-11-05): atomic contention modeling is outside this stage. It
requires backend modeling work and is deferred at low priority, after the
current staged latency coverage work.

For the current primitive-binding work, use an explicitly reported
read-modify-write cost approximation. Preserve atomic source identity,
read/write effects, and existing dependencies; users of a returned previous
value must still depend on completion of the atomic operation. This cost
approximation does not turn the source operation into a non-atomic operation.

Do not interpret ordinary load/store or arithmetic throughput as measured
atomic throughput. Reports must state that same-address contention, atomic
serialization costs, and cross-CTA contention are not modeled; the estimate
is not a conservative latency bound. Logical read/write bytes are likewise
not a claim about physical atomic memory traffic.

Future backend work should distinguish shared/global atomics, operation and
dtype, return-value behavior, and contention patterns, with calibration against
representative kernels. This deferred work must not block implementing the
current approximation. The decision recorded here is not an implementation
or validation claim.

## Priority follow-up: logical-element predicates across pass contracts

Decision (2026-11-05): design this first in the next implementation round,
explicitly identify each pass's inputs and consumers, then implement and run
the full corpus for regression validation. Ordinary shared-value tracing below
remains deferred; Grouped GEMM is still its first validation case.

Current `group_conv3d_kernel-explicit-f16` evidence: representative CTA
`bx=by=bz=0`, exact consumer membership `[128,256)`, logical axes `i,j` each
`[0,64)`, and a resolved output guard `i < 32`. The two affected operations are
outside the main loop. `ws_ledger.domains.select_rounds` treats this element
predicate as whole-operation activation, so `invocation_count=None` and
`workload_structural_condition_unresolved` propagate into periodic conversion.
The later invocation mismatch compares an unknown source count with event
support; it is not independent evidence of duplicated events.

Design requirements: distinguish occurrence/round activation, physical actor
membership and logical valid-access domains. Define where element domains are
established and transformed, how workload counts them, and how dependency
analysis retains partial read/write coverage. P3/backend binding must consume
prepared facts rather than reinterpret the predicate. Preserve the predicate's
semantic information; simply dropping it would bind the existing full `64*64`
formula and overcount. Reference output work for each valid CTA is `32*64`
float16 elements: 4096 shared-read bytes and 4096 global-write bytes.

This is a design priority and observed failure, not an implemented fix. After
contract review and implementation, run targeted examples plus the full corpus,
checking quantities, dependency coverage, latency availability and justified
numerical changes.

## Open question: ordinary-path demanded shared-value tracing

Decision (2026-11-05): defer implementation while reviewing the remaining
requirements. Do not globally enable the WS value-query path in this round.

Investigation priority (user-confirmed, 2026-11-05):

1. `grouped-gemm-nt-m8192-g8`: first validation case, without atomic updates.
   Supplied `batch_sizes=[1024]*8` gives
   `s_cum=[0,16,32,48,64,80,96,112,128]`. Follow the finite shared prefix,
   binary-search group selection, row offset and `actual_rows` in that order.
   Every valid CTA has `actual_rows=64`; invalid CTAs must not inherit this fact.
   The two remaining requirements are output scalar-conversion count and global
   store bytes. Check this reference before widening ordinary-path coverage.
2. `moe-contiguous-aligned-scan`: investigate synchronized atomic histogram
   final values and the downstream prefix only after the first case.
3. `topk-selector`: atomic return values and predicate counts remain the separate,
   later open question below; success on final counter values does not solve it.

This ordering does not start implementation or authorize global enablement.

The current `moe-contiguous-aligned-scan` fixture supplies all 8192 `flat_ids`
values (`arange(8192) % 8`). Its synchronized atomic histogram has 1024 entries
per expert; 128-aligned prefix accumulation therefore gives
`offsets = [0,1024,2048,3072,4096,5120,6144,7168,8192]`.
These values are derivable from supplied inputs, not inherently unknown runtime
data. This calculation is an independent reference, not an implemented resolver
capability.

The first current stop is `expression_query.py`: ordinary shared reads with a
definition version do not enter the WS-only demanded-memory query path and
return `memory_version_unresolved`. The `row < offsets[8]` guard surrounds the
four-iteration binary-search Pipeline inside an outer 18-iteration serial loop.
Its unresolved membership propagates into six scalar-count and one scalar-memory
byte requirements. The inner `offsets[middle + 1]` query is a separate follow-up.

Proposed investigation:

1. Opt in the Grouped GEMM fixture first, without changing the default ordinary
   route. Verify its shared writes and finite recurrence, then group and row
   selection. Follow with MoE publication and atomic-histogram final-value
   semantics separately. Existing WS support must not be assumed to cover
   either whole chain.
2. An unsupported query retains its unresolved result; never substitute stale
   initialization or a partially accumulated value. Bound recursive work.
3. Verify selected branches, participant domains, loop structure and work
   quantities against the supplied-input reference before considering latency.
4. Before broader enablement, compare the full ordinary-path corpus: previous
   latency availability, justified numerical changes, new failures and timeouts.
   Existing failed cases have no successful latency to regress, but global
   enablement can change previously assumed paths and query cost elsewhere.

Current fallback is deliberately recorded separately: dependency analysis can
continue under existing conservative rules; an unresolved thread inequality
does not automatically turn its possible participant envelope into an exact
workload count. The unknown-equality count estimate does not cover inequalities.
Using the known envelope as an upper participant-count estimate is a discussed
alternative, **not an approved or implemented policy**. It must not establish
exact actor membership or barrier contribution counts.

This belongs to upstream value-query preparation, not P3 or tile-work binding.

## Open question: atomic return values used in workload predicates

Decision (2026-11-05): defer value/count inference for atomic-return predicates;
do not add a new approximation or expand shared tracing in this round.

Representative evidence is the `topk-selector` same-iteration sequence:

```python
if bin_id > threshold:
    pos = atomic_add(histogram[bin_id + 1], 1)
    if pos < 32:
        output[pos] = input_idx
```

The current resolver reaches the assignment but reports
`call_rule_unavailable:tl.atomic_add_ret_elem_op`, alongside pointer/shared
value reasons. Atomic read/write effects and cost descriptions exist; they do
not supply the returned old value. Removing the enclosing loop would not add
this missing value rule. The enclosing loop separately affects the counter's
incoming state and accumulated updates.

Future design must distinguish synchronized final counter values from per-thread
atomic return values. Concurrent threads may receive different old values under
different legal atomic orders. For workload, a count of successful predicates
may be sufficient without assigning a specific return value to every thread;
establish the initial counter, participating updates, increment, address groups,
overflow assumptions and prior-round effects before claiming such a count.
Do not infer exact actor membership or scheduling order from a workload count.

This fixture supplies `index_score` content as well as starts/ends; its failure
must not be described simply as missing input data. The current 52 requirements
include other paths, so this example is not evidence that all 52 have the same
root cause. This semantic question is distinct from the low-priority atomic
contention timing model above. No implementation or full-coverage claim is made.

## Newly reachable analyze gaps after requirements strengthening

2026-11-05 targeted evidence (not a new refusal policy): the nine-item
[requirements strengthening](requirements-strengthening-validation.md) round
closes the previous pre-analyze requirements, exposing these backend outcomes:

- `fp8-quant` and `attention-paged-prefill-fp8-q8192-cache8192`: public analyze
  rejects `float8_e4m3fn`. Retain actual storage/compute dtypes; do not relabel
  FP8 as another dtype merely to obtain latency. A supported dtype/throughput
  mapping requires a separate design and numerical check.
- `moe-align-count` and both `attention-bwd-f16-s8192-h16-kv16/kv4` variants:
  analyze reports no feasible periodic resource ordering. The latter use
  certified half-budget tensor operations; pre-analyze work conservation is
  established, but no scheduling feasibility or timing claim follows from it.
  Inspect the emitted constraints and backend search separately; do not delete
  dependency edges or alter actor identities to suppress the error.

These were previously blocked by requirements and are newly reachable failures,
not losses of previously emitted latency. The full scan must verify that claim
case by case. No backend changes or scan-driven hotfixes are included this round.

## Representative logical-element branches (plan approved in discussion)

The logical-domain contract scan exposes AvgPool2D, AvgPool3D, MaxPool2D with
indices and Mamba CB: their source formulas exist, but selected logical counts were already
unresolved. The previous full-domain fallback produced numeric work without an
exact selected count. Removing that fallback loses their latency output; this is
recorded explicitly in [validation](logical-domain-boundary-validation.md).

The user rejected exact finite logical-element counting as out of scope. Extend
the ordinary representative-path policy to known minimum logical coordinates,
specializing only branch predicates. Physical threads and WS remain unchanged.
See [the reviewed-work plan](representative-logical-branch-plan.md). The old
implicit full-domain fallback must not be restored; selected-path provenance
and the approximation are recorded explicitly. The four targeted cases now
produce latency with zero requirements; four staged examples retain identical
workload, Program tables (excluding run identity) and latency. Independent review
approved; [full-scan validation](representative-logical-branch-validation.md)
finished with 224 latency results, one new `rope-position-ids` latency loss and
four changed latency values requiring follow-up. This is not a clean regression
acceptance and does not claim exact branch-dependent workload.

The subsequent [priority correction](logical-branch-priority-fix.md) restores
exact logical masks before fallback. Nine targeted cases pass: RoPE's latency
is restored, all four changed timings return to the earlier baseline, and the
four representative-path gains remain. Full-corpus revalidation completed:
268 cases, 225 latency outputs, four requirement cases (62 records), and the
same 39 failed cases. No previously available latency is lost; all shared
latency values match the logical-boundary baseline. Five deferred cases remain
excluded. The remaining four requirement cases are deferred while analyze
failures are investigated.

The source-to-Program dependency semantic audit is now deferred separately as
[frontend FE-01](frontend-open-questions.md#fe-01-semantic-correctness-of-dependencies-submitted-to-analyze),
covering ordinary and WS paths. The backend's failure to find existing feasible
orderings does not establish that all emitted dependencies are correct.
