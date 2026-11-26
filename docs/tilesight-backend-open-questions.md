# TileSight backend open questions

Decision (2026-11-06): defer backend capability/cost-model work and discuss it
with the TileSight authors later. Do not repair these issues by changing
frontend program semantics, deleting dependencies, inventing actor capacities,
or tuning per-kernel resource windows. This document prepares that discussion;
no upstream issue or message has been sent.

Evidence applies to pinned TileSight revision
`75428c41b7a1127497151a3db4316a1223d342cf`. A missing backend capability is distinct
from missing frontend facts. Existing requirements remain a separate queue.
The correctness of dependencies submitted by the frontend is also a separate,
deferred audit: [FE-01](frontend-open-questions.md#fe-01-semantic-correctness-of-dependencies-submitted-to-analyze).
Backend search incompleteness does not certify frontend dependency semantics.

| ID | Topic | Evidence / current impact | Current treatment |
| --- | --- | --- | --- |
| TS-01 | Feasible periodic resource-order candidate generation | All 12 default failures reproduced with current tables; complete-constraint feasible candidates found for every failed region | Preserve failure and report; no production search-option change |
| TS-02 | Actor thread-subdomain containment and overlap | Public Program actor contract lacks thread sets and parent/overlap relations | Frontend supplies explicit launch/completion constraints |
| TS-03 | Atomic cost and contention | Ordinary read-modify-write costs do not model atomic serialization or contention | Keep reported RMW approximation; low-priority backend work |
| TS-04 | FP8 CUDA conversion/selection throughput | Four cases lacked CUDA throughput after dtype translation was fixed | Omit only the audited costs, retain events/dependencies and memory costs |
| TS-05 | Cross-actor, cross-iteration resource-window search | Historical WS GEMM experiments found better feasible windows; manual placement was rejected | Keep accepted dependency-only bookkeeping approximation; defer general scheduling support |
| TS-06 | Loops and nonuniform work inside a periodic Pipeline | Pipeline operation bodies do not accept nested Loop regions; fixed per-operation work cannot directly represent arbitrary round-varying work | Keep reviewed frontend expansion/averaging policies and their approximation reports |

## TS-01: periodic resource-order search

Latest full scan: `/data/home/ang.gao/tmp/release-readiness-r1-full-scan`.
The 12 cases are BatchNorm train; DeltaNet decode native/raw; Gated DeltaNet
decode raw; GLA decode native; W4A16 decode/dense; MoE align count; Shared Expert
dense gate-up/down; Attention backward KV4/KV16. The
[full-corpus checkpoint](release-readiness-scan.md) reproduces all 12 after the
FP8 fixes. Their failure remains
`no feasible periodic resource ordering found`.

Current BatchNorm replay isolates the cause:

- The incoming Program table lists the operations in the expected order and
  includes `op28 -> op30 -> op31 -> op32`, all in the same iteration.
- `op28` is multiplication, `op30` addition, `op31` a global store, and `op32`
  the subsequent condition comparison. The comparison belongs to the CTA actor;
  the preceding update belongs to a thread-subdomain actor.
- The adapter emits the public Pipeline's actor-grouped representation;
  backend actor flattening places `op32` before `op28`. The first CUDA resource
  candidate adds `op32 -> op28`, closing a positive zero-distance cycle.
- All 52 default CUDA candidates fail the zero-distance-cycle check. A candidate
  derived from dependency topology passes the same complete feasibility check,
  retaining all phases, costs, dependencies, resources and iteration distances.
  Its II is `9.147357834357419e-08` seconds. This is a feasible witness, not an
  optimality claim or a new production latency measurement.

The adapter's `semantics/program_binding/regions.py` explicitly groups rows by
actor, as required by the chosen public Pipeline representation, with empty
actor sequences and explicit dependencies. This is a representation order,
not an instruction to ignore cross-actor constraints. The earlier description
that grouping happened only inside the backend was incomplete.

Backend code locations at the pinned revision:
`program/builder.py:1170` also groups statements for the builder API;
`ir.py:1007` flattens actor phases;
`_pipeline/periodic_schedule.py:1005` generates limited order templates;
`:557` turns resource orders into constraints; `:1364` reports search failure.

[Current replay evidence](validation/batchnorm-periodic-search-audit.json).
[Earlier 12-case candidate audit](validation/logical-boundary-analyze-candidates.json)
found feasible candidates for all 12, but does not prove the identical detailed
cause for every case. Earlier public-API topology-trial experiments were diagnostic
only; production options remain unchanged. Ask the authors how to ensure
dependency-compatible candidates survive actor grouping, and how to distinguish
search exhaustion from a proven infeasible input graph in reports.

Follow-up: [the current 12-case audit](periodic-search-failure-audit.md) now
reproduces every failure and validates complete-constraint alternatives. Eight
exhaust CUDA candidates, two exhaust Tensor Core candidates, and two exhaust
SMEM candidates. Four WS main-loop conflicts are entirely inside one actor,
so actor subdomain representation alone is insufficient. Both Shared Expert
failures occur in P3 serial tails; all 99 SMEM orders are infeasible even in
isolation, ruling out earlier beam pruning as the cause there. No production
latency recovery is claimed by these candidate checks.

## TS-02: actor subdomains

`program/contract.py:493` exposes actor name, operations, sequence, order,
resource and execution scope. It cannot encode `tx == 0` as a subset of all CTA
threads, or partial overlap of two thread sets. The lower-level
`ExecutionDomain` (`ir.py:204`) records scope, instance/member counts and
provenance; it is not a thread-ID membership/overlap scheduling contract.

Ask whether a future public API should expose membership/containment or retain
the current explicit-constraint contract. This is not a prerequisite for fixing
TS-01: BatchNorm's necessary dependency is already present and its graph has a
feasible schedule. Do not merge different actors to hide the search failure.

## TS-03: atomic cost and contention (low priority)

Retain the decision in
[the atomic open question](non-ws-gap-ledger.md#open-question-atomic-contention-and-backend-cost-model-low-priority):
logical read + update + write is a reported approximation, not measured atomic
throughput, physical atomic traffic, or a conservative latency bound. Preserve
the original atomic effects and returned-value dependencies. Same-address and
cross-CTA contention and atomic serialization are not priced.

Future author discussion should cover shared/global storage, operator/dtype,
return-value variants, contention patterns and calibration. Atomic return-value
inference used in predicates is a separate frontend semantic question; it is
not solved by adding an atomic cost model.

## TS-04: FP8 CUDA costs

The FP8 spelling mismatch was an adapter defect, fixed in `f8381de`; it is not
an outstanding backend issue. TileSight supports FP8 Tensor Core GEMM, but its
throughput mapping does not cover the audited FP8 CUDA `convert`/`conditional`
operations. The public API permits explicit per-engine/dtype/op-class capacity,
but a calibrated value has not been established.

User-approved interim policy (`3fcb1ab`): omit compute duration/resource use for
FP32-to-E4M3 conversion and E4M3 conditional selection, retain zero-duration
events, identities, actors, dependencies and memory costs, and report each
omission. Do not generalize this to FP8 arithmetic or Tensor Core GEMM.
The six FP8 targets now produce latency, with four recovered by this policy;
four examples retain their prior work and latency.
[Scope and validation](fp8-cost-omission.md).

## TS-05: cross-iteration placement

Keep [the historical WS investigation](ws-periodic-projection-plan.md#open-question-cross-actor-resource-window-placement-2026-11-02)
and its rejected manual-window direction. Resource-return edges are resource
arbitration, not value dependencies between producer/consumer counters. Ask how
the scheduler can search general legal interleavings without caller-supplied,
kernel-specific windows. This concerns excessive modeled serialization and is
distinct from TS-01's failure to find any feasible candidate. The accepted
dependency-only control-cost approximation remains explicit.

## TS-06: periodic body representation

This is a capability boundary, not a new diagnostic or proof of a backend bug.
The existing design in [the dependency consumer plan](dependency-consumer-pass-design.md)
keeps outer serial loops as Program loops, expands inner serial loops fully or
with the configured cap16 approximation, and uses agreed workload averaging
where applicable. Ask about native support for nested serial bodies and
per-round work variation in future. Do not change these policies in this round.

Persistent/MLA audit timeouts and the scalability of frontend averaging remain
separate, deferred investigations; they are not established TileSight defects.

## TS-07: cluster work-unit contract at Program/analyze

Checked 2026-11-25 against both `75428c41b7a1127497151a3db4316a1223d342cf`
and event-provider revision `cbb91d471e83af70fdf7509aed4638a4c2196c8f`.
The public `modeling/program/contract.py::Launch` accepts `cluster`, but
`program/analysis.py::_analyze_launch` treats one work unit as a whole cluster,
uses `sm_count // cluster_size` scheduling slots, and explicitly omits DSM and
multicast costs. This is not a transparent physical-launch annotation.

The frontend currently captures cluster dimensions and carries them in launch
resource facts. Its body and work axes still describe a representative CTA and
physical CTA grid. Passing the cluster tuple without changing the work-unit
contract would reinterpret those units. New TileOps TopKMask and TopKTopP use
four-CTA cooperative clusters (rank-dependent work, cluster synchronization and
remote shared accesses), so they cannot be classified as independent CTAs solely
from the launch shape.

The accepted frontend approximation is now
`representative_cta_cluster_counting/v1`: retain representative-CTA temporal
pricing and physical-CTA quantity totals, then group spatial dispatch into
clusters in the common binding/result layer. Residency stays one. Joint
association requires the matching physical cluster size and a completed counting
contract; ordinary CTA occupancy counters are not cluster residency. Search,
event-timeline and S4-timeout coarse-serial routes share the implementation.
Rank imbalance, remote access/synchronization overhead and cluster-specific
bandwidth allocation remain outside this approximation.

The separate native executor defines ordinary/cooperative cluster topology.
Ordinary cluster execution is explicitly rejected because cluster issue/tail
handling is absent. Cooperative execution requires a cluster-aware cost oracle;
the B200 two-CTA GEMM prototype is not a general H200 peer-SMEM model. This is
not the currently selected Program/analyze path and is not substituted silently.
