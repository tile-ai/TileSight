# Logical-domain and finite-boundary validation

Date: 2026-11-05. Baseline: `1dcf5ea`, frozen checkout
`/tmp/requirements-strengthening-r2-checkout`, scan
`/data/home/ang.gao/tmp/requirements-strengthening-r2-full-scan`.
Implementation checkout: `/tmp/logical-boundary-r1-checkout`.
Plan: [logical-domain-boundary-contract-plan.md](logical-domain-boundary-contract-plan.md).

## Review and scope

Independent plan and implementation reviews approved. P3, ordinary/WS shared
tracing policies, main-loop representation and Program/analyze emission remain
unchanged. Logical-element selection is a workload query; actor membership and
original access predicates remain available to dependency analysis.

Finite barrier generations are normalized before control contraction and region
partition. Each generation keeps a distinct endpoint and paired provenance;
finite generation numbers are not interpreted as pipeline iteration numbers.

## Native tests

- Focused logical-domain, finite-boundary and workload/projection suite: 76 passed.
- Periodic coordinate/dispatch/template, workload lineage/counting and binding
  regression suite: 115 passed.
- Symbolic work and participant-domain suite: 68 passed, 1 failed.
  `test_unresolved_membership_is_not_claimed_exact[loop]` fails identically on
  the frozen baseline (59 passed, 1 failed there). Its expectation predates
  representative-first-iteration selection. It was not modified or counted as
  passing.
- Review-requested coverage includes unequal role windows followed by template
  conversion, finite broadcast pairing through control contraction, and retaining
  the originating issue when invocation count is unknown.

## Four examples

Reports: `/data/home/ang.gao/tmp/logical-boundary-r1-examples`.
All four complete; latency and source workload records exactly equal the frozen
`requirements-strengthening-r2-examples` reports.
Their final Program tables are also identical after excluding the per-run
`input_identity` field; no operation, dependency, quantity or region changed.

| Example | Kernel body, microseconds |
| --- | ---: |
| GEMM | 1764.8001684481603 |
| GQA | 561.4463536699903 |
| GELU | 126.7032036458077 |
| Sum | 43.63539435386268 |

## Targeted cases

Reports: `/data/home/ang.gao/tmp/logical-boundary-r1-targets`.

| Case | Requirements | Kernel body, microseconds |
| --- | ---: | ---: |
| group_conv3d_kernel-explicit-f16 | 0 | 59.18474366518542 |
| attention-sliding-varlen-s8192 | 0 | 635.2293662706468 |

Group Conv3D's selected logical domain contains 2048 elements; its two affected
float16 access rows each bind 4096 bytes. Actor membership remains unchanged.
Sliding Varlen's two finite named-barrier generations remain separate post-loop
events, with last-body and generation-order dependencies preserved.

## Full corpus

Completed: `/data/home/ang.gao/tmp/logical-boundary-r1-full-scan`.
Same 268 selected cases, four workers and 600-second per-case timeout as baseline.
The existing five deferred persistent/MLA exclusions remain in force.
Elapsed 1851.99 seconds, exit code zero; no timeouts.
[Full comparison](validation/logical-boundary-full-comparison.json).

| Outcome | Baseline | Current |
| --- | ---: | ---: |
| Latency | 223 | 221 |
| Requirement cases | 6 | 8 |
| Requirement records | 67 | 103 |
| Analyze failures | 18 | 18 |
| Capture failures | 15 | 15 |
| Build failures | 6 | 6 |

Both targets gain latency; the four cases below lose it. All retained latency
values are exactly equal. The failed case set, error types and substantive causes
are unchanged; six raw error records differ only in checkout tracebacks or
temporary compiler paths. This is not a clean latency-coverage regression pass.

Remaining requirements: TopK selector 52, MoE contiguous aligned scan 7,
Grouped GEMM 2, NSA TopK 1, and the four newly exposed cases below totaling 41.
Of the 221 numeric results, 217 have complete semantic reports and four retain
existing gaps. No backend or scan-exclusion change was used to obtain them.

### Newly exposed counting gaps

Four previously numeric cases currently lose latency: AvgPool2D, AvgPool3D,
MaxPool2D with indices and Mamba CB (3, 3, 32 and 3 requirements respectively). Their entire
instance-lineage query records are identical to baseline: logical counts were
already unresolved. Baseline `project_quantities` nevertheless used the full
source formula; the new unresolved-count contract prevents that implicit fallback.
These are real latency-coverage losses, not passing regression results.

Independent follow-up review checked the accepted contracts in
`workload-lineage-projection-plan.md` (selected logical count),
`middle-ir-recursive-participation-plan.md` (effective versus declared extent)
and `middle-ir-pass-architecture.md` (collective Copy/Fill exception).
None authorizes a full scalar-element count after an unresolved selection.
For AvgPool2D CTA 0 with `kh=kw=0`, direct evaluation selects 196 of 256 elements;
all nine `(kh,kw)` combinations total 2122 rather than the old fallback's 2304.

Keep the unresolved result and document the exposed gap. A bounded, safe
finite-logical-domain counter is a possible follow-up design, not an implemented
part of this patch. Restoring the old value as an explicit approximation would
need a separately agreed change to the counting contract.

## Analyze investigation (read-only)

The frozen baseline has 18 analyze failures: six dtype validation failures and
twelve failures to find a feasible periodic resource order. A separate replay
uses the saved closed V2 tables, without recapturing IR or changing dependencies,
workloads, resources or window offsets. Evidence is retained in
`/data/home/ang.gao/tmp/logical-boundary-analyze-audit`.

The six dtype failures use `float8_e4m3fn`. The pinned backend supports the
canonical `fp8_e4m3` identity but lacks this source spelling in `DTypeSpec` aliases
(`tilesight/modeling/ops/schema.py`). This is a dtype-boundary normalization issue,
not evidence that the backend lacks FP8 entirely. No dtype substitution has been
applied in production in this round. The legacy semantic translator already
contains this alias in `semantics/operations.py`; the new primitive preparation
in `composition/tile_work_binding/binding.py` forwards the original spelling.
The appropriate follow-up boundary is canonical primitive preparation, keeping
the downstream Program/analyze emitter mechanical.

The periodic error is raised after the searched resource orderings produce no
witness (`tilesight/modeling/_pipeline/periodic_schedule.py:1364`). It does not
by itself prove that the supplied data dependencies are inconsistent. Individual
failed orderings must be distinguished from a failure of the whole search.

A diagnostic experiment on all twelve captured failing DAGs constructs a candidate
resource order from their existing zero-distance dependency topology. It preserves
all dependency/token constraints, latencies, resource reservations, fixed orders
and iteration offsets, and submits the candidate to the backend's complete fixed
ordering feasibility check. All twelve candidates pass. This establishes an
existing feasible schedule for those captured DAGs; it does not establish optimal
latency or completion of the entire programs. Production code is unchanged.
[Candidate evidence](validation/logical-boundary-analyze-candidates.json).

For example, BatchNorm's final 27-phase region has the dependency chain
`op_28 (mul) -> op_30 (add) -> op_31 (store) -> op_32 (next condition)`.
One default candidate puts `op_32` before `op_28` on CUDA, forming a positive
zero-distance cycle. A topologically consistent candidate passes with II
`9.147357834357419e-08` seconds. This is a resource-search candidate issue in this
example, not a reason to remove the data/launch dependencies or tune windows.

The pinned public `Options.periodic_topology_trials` already enables additional
topological proposals (`program/options.py:58`, `native_executor.py:819`).
Production leaves it at its default zero. A separate diagnostic replay set it to
one (seed zero), with unchanged saved Program tables and all other options.
BatchNorm train, Gated DeltaNet raw decode and Attention backward KV4 all completed
Program/analyze. Their results are retained in
[the experiment record](validation/logical-boundary-program-topology-trial.json).
This isolates a viable public search-control path; it is not an approved default
change or an accuracy validation. Further experiments were paused after the user
asked to clarify what was being adjusted. The full scan continues with the
original production options.
