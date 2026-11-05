# Staged latency coverage follow-up

Status: implemented and independently reviewed; full-catalog scan complete, 2026-11-05.
Baseline `a5074d8`.
The decisions in `non-ws-gap-ledger.md` are authoritative; this document
specifies implementation boundaries and acceptance. No kernel-name routing.

## Scope and pass ownership

| Change | Owner | Frozen consumers |
| --- | --- | --- |
| Global-to-global copy | post-P3 operation graph normalization | P1/P2/P3, mechanical emitter |
| Atomic read/modify/write cost approximation | common graph normalization and tile work binding | dependency solvers, backend |
| Allreduce group counts | workload source binding and instance projection | P1/P2/P3 |
| Allreduce primitive | final tile binding, existing reduction emission | backend |
| RNG zero cost | final tile binding | counts, identities, dependencies |
| Scan arithmetic count | workload cost description | dependency solvers |
| Scan read/compute/write | common graph normalization and final tile binding | backend |
| Ordinary first-round branch scenario | post-Structure selection, with report | symbolic address/carry analysis; all WS |
| Participant-guarded fixed loop topology | Structure, before domain splitting | P2/P3 contracts and solvers |

No backend contention model, persistent scalability fix, symbolic per-round
workload averaging, generic shared-state simulator, or broad pass relocation.

## 1. Common implementation decomposition

Extend the sole graph-changing post-P3 boundary, `normalize_operation_graph`.
Retire overlapping decomposition logic there instead of adding emitter
fallbacks. Preserve existing converting-store behavior and reports.

Publish a decomposition record per original operation: generated IDs, source
work reference, semantic kind, cost policy, and start/done endpoint mapping.
IDs must be deterministic and collision checked. Rewrite every incoming and
outgoing dependency by event type, retaining distances and buffer metadata:
original start -> first implementation start; original done -> last
implementation done. Add only internal done-to-start links. Update pipeline
membership consistently. Inactive operations remain inactive, not charged.

Global/global copy becomes global->register load, optional dtype cast, and
register->global store. Keep source cache/access facts only on the load and
destination facts on the store. Each leg consumes its own existing byte count;
do not multiply already-bound tile work by participant count again.

Atomic scalar/tile operations retain semantic RMW identity in provenance and
existing external dependencies. Approximate the implementation by target read,
update computation, target write; account separately for any memory-resident
update operand without duplicating separately represented operand loads.
Use the actual known atomic operator/dtype; unsupported operators remain
requirements. Returned-old-value consumers conservatively wait until the
whole modeled operation completes. Never treat this as an ordinary semantic
non-atomic update, a measured atomic throughput, or an upper latency bound.
Contention/atomic serialization/physical atomic traffic remain low-priority
backend open questions. Reports must expose this approximation.

Scan consumes existing source/target regions and a prepared implementation-add
count. Shared scan becomes read->compute->write, preserving the full output
shape and original external dependencies. Do not use a reduction output shape.
No internal segment/carry/synchronization graph. Logical traffic convention and
omitted shuffle/synchronization costs are explicit assumptions.

## 2. Workload facts and final primitive binding

Allreduce `collective_group` is a supported counting basis. A group's logical
combine count is tuple size * max(reduced-thread-count - 1, 0); aggregate over
independent groups, never over every thread in the same group. Source binding
must preserve the group count/geometry; projection specializes those facts
with instance bindings and weights once. Distinguish per-group combines from
per-thread result bytes. Existing reducer kinds and dtype facts are consumed
by final binding. Start with supported homogeneous add/min/max reducers;
unsupported heterogeneous tuple reducers keep explicit requirements rather
than silently becoming sum. A singleton group legitimately has zero combines.
Map to existing ReductionComputeSpec without changing dependency endpoints.
Report that logical combines omit lowering-specific communication costs.

Independent group count comes from non-reduction physical thread axes, with
complete reduced-axis membership verified per group; do not divide a generic
active-thread count by the reduction extent. Publish simple closed attributes
for reducer, reduction extent, tuple size and group geometry in workload rather
than parsing stringified reducer/axis tuples in final binding. Partial groups
retain a specific requirement. Per-thread result bytes keep their own basis.

RNG init/sample bind to zero-duration, resource-free SyncSpec under the agreed
non-dominant-cost assumption. Preserve counts, identity, actor and dependencies;
report the policy. Do not require a calibrated RNG throughput.

Scan keeps logical combine_count and adds a separate implementation count.
For each scan line and 32-lane segment of active length a, effective additions
are sum(max(a-d,0) for d in [1,2,4,8,16]). Add a carry addition per active
element of every segment except the first visited segment. Reverse scans visit
the partial last segment first. Multiply by independent line count, then by
existing instance weighting exactly once. N=0/1, partial segments, reverse,
axis and dtype are tested. For (4,256) float32 forward: 5024 adds, 4096 logical
read bytes and 4096 write bytes. The rule is tagged to the inspected CUDA
segmented-scan implementation; it is not a universal scan instruction count.

## 3. Ordinary representative branch scenario

Only outside WS: evaluate a loop-dependent branch predicate with each relevant
enclosing temporal loop coordinate set to its first executed value. Do not
replace addresses, loop domains, operation formulas or dependency axes with
those values. Preserve thread coordinates: TopK becomes tx<255, not CTA-wide
true. Select a resolved Boolean arm, or partition a residual pure-thread
predicate. Unknown non-coordinate data still follows the existing explicit
scenario policy; unknown attribution is not proof of truth. Record original
predicate, representative bindings, residual predicate, choice and assumption.
Zero-trip loops do not acquire an executed first iteration. Existing compiler
WS anchors (including inferred WS) bypass this policy entirely. Do not apply
the policy to WS slot, phase, initialization or protocol guards.

## 4. Structure-owned fixed-loop topology normalization

Outside recognized WS, transform an invariant partial-thread guard enclosing
a known common temporal loop into a loop containing that guard. Preserve loop
kind, bounds, annotations, source identity and operation identity. The first
implementation handles the actual standalone branch->loop pattern (possibly
transparent wrappers); preserve other statements and sibling branches rather
than duplicating them per iteration. Guard must be pure and thread-domain
only, invariant in the moved loop; loop bounds must not depend on per-thread
data. Leave unsupported shapes explicitly unchanged.

Do not rewrite raw compiler IR or rebuild the definition inventory with new
source IDs. Structure owns a traversal topology/normalization record over the
original source inventory, and selection replays that topology (including P1's
existing second selection) instead of undoing the rewrite. Raw source facts,
query definitions and source-work identity remain stable. WS discovery runs
before this rewrite so inferred WS is excluded as well as compiler-marked WS.
Reports show original and normalized containment and the transformation reason.
Also exclude any candidate containing a recognized WS descendant: a rewrite
must neither occur within WS nor move a loop/branch across a WS boundary.

The original guard evaluation remains a one-time operation at its old position.
The guard inside the moved loop is a predicate-only participant mask referring
to that evaluation/source condition; selection must not create a new costed
condition operation every iteration. Keep this ownership explicit in topology
records so repeated selection cannot duplicate condition work or lose its
source identity. This does not make thread selection a uniform Boolean.

Acceptance for fused-topk: one common tail loop whose body has the 16 lane-zero
participants, rather than 16 standalone loop variants. P2 still exports its
ordinary loop contract. P3-A/B/C remain unchanged initially. Verify whether
the compound-group and 113 amplified cross-region requirements disappear.
Any residual C issue is reported/reviewed rather than patched by blanket
serialization or dropping constraints.

## 5. Review and validation

Independent plan review precedes implementation. Resolve review findings in
this document before changing main code. Then implement with focused tests
for count conservation, event endpoint/distance preservation, provenance,
noncontiguous participant guards, nested/repeated selection and WS exclusion.
Review the combined implementation before full-scan acceptance.

Run the four primary examples first (GEMM, GQA, GELU, Sum), then targeted cases:
both MoE contiguous gathers; MoE atomic count/scatter; both small-batch GEMVs;
Dropout; Mamba dA cumsum; TopK selector and MoE align count; MoE fused-topk.
Check numerical work and dependencies, not merely report generation. Partial
cases may retain unrelated requirements; report them without declaring full
latency coverage. Compare unchanged primary example timing/semantics.

Freeze source and run the default full staged catalog in the background.
Default exclusion remains four persistent cases plus
`attention-mla-decode-split1-k8192`. Do not set the include-deferred flag;
explicit targeted case selection remains available for later audits. Compare
case identities, latency presence, failures, requirements, and four-example
results against `/data/home/ang.gao/tmp/workload-lineage-r4-final-scan`, removing
MLA from the comparison denominator. Expected default catalog size: 268.
Summarize new failures and attribution; no unreviewed scan-driven hotfixes.

## Review outcome

The independent implementation review approved the changes after closing two
findings: mixed-dtype allreduce tuples retain a specific requirement instead
of binding all components to the first dtype; empty scans retain their original
zero-cost event instead of producing unresolved zero-byte transfers. Review
also verified nested guard ownership and three successive selection passes.

See `latency-coverage-followup-validation.md` for evidence and remaining cases.

## Follow-up requirements discussion (2026-11-05)

The following incremental policies were agreed after inspecting the frozen
full-scan reports. They are not full-scan-validated fixes yet.

| Item | Agreed boundary and treatment | Implementation status |
| --- | --- | --- |
| MoE align count representative path | Ordinary branch selection must specialize known first-iteration coordinates even when residual data values are unknown, then apply the existing residual branch policy. Do not replace address/dependency loop axes or change WS selection. | Pending |
| Fused TopK unknown equality participation | Workload-count fallback may assume one legal matching thread-coordinate value per relevant domain (one lane per active warp here). Record the assumption; do not invent a concrete actor or override a proven empty domain. | Pending |
| DeltaNet global FP32 to shared BF16 copy | Extend existing post-P3 graph normalization to load, cast, store; retain endpoint and distance mappings and consume existing byte/element counts. | Pending |
| GDN shared fill | Extend final tile-work binding to shared stores using declared write bytes; omit separate constant-generation cost with an explicit approximation. | Pending |
| FP8 quant absmax, and abssum | Post-P3 graph normalization splits abs then max/sum reduction using existing counts and dtypes. Retain actor/source identity and the original completion endpoint. | Local implementation started; 30 focused unit tests passed. Native FP8 quant rerun, review and broader validation not yet performed; uncommitted. |
| NSA Compress zero-trip representative loop | A proven zero trip count is empty execution, not an unresolved bound. Remove the loop in P1 bound-loop normalization with an audit record; keep surrounding operations and the chosen representative CTA. Retain CTA-load-variation notice. | Agreed; pending |
| Paged Prefill plain/FP8 representative CTA | Extend the expression safety check used by P1 to support integer right shift with validated operand types and shift bounds before simplification. Do not bypass safety or approximate an otherwise resolvable trip count. | Agreed; pending |
| Attention backward partitioned GEMM | Preserve the existing M/N/K-consistent binding. Only explicitly marked, valid work partitions may use assigned FLOPs via explicit tensor MMA work; retain source shape as provenance, keep actor/dependency endpoints, and do not rescale the assigned amount. Unmarked inconsistencies remain requirements. | Agreed; pending implementation. Backend interface probe passed; full case not rerun. |

The partitioned GEMM interface probe used the existing TileSight public
`ElementwiseOpSpec` work container with `ScalarWorkSpec('mma', FLOPs/2,
engine='tensor', semantic_flops_per_op=2, issue_equivalent_flops_per_op=2)`.
This retains tensor-engine scheduling through the same `program/analyze`.
On H100 SXM, full 2,097,152 FLOPs matched `GemmOpSpec(128,64,128)` at
279.781420765 ns tensor service; 1,048,576 FLOPs used 139.890710383 ns.
Both `resource_ii` and `periodic_best`, including snapshot roundtrip, passed.
This establishes API feasibility only, not Attention backward correctness or
full-program latency equivalence. No backend changes or monkey patches.

Implementation was paused at the user's request to continue discussing the
remaining requirements. The abs-reduction change is not a latency-coverage
result yet; do not update the frozen full-scan totals from unit-test evidence.

## Implementation follow-up

The user subsequently authorized the complete round. The approved nine-item
plan and its implementation now live in
[requirements-strengthening-plan.md](requirements-strengthening-plan.md).
The discussion table above records the earlier approval checkpoint, not current
implementation status. See the new validation report for targeted evidence and
the frozen full-catalog comparison.
