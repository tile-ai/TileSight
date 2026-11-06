# Exact logical-domain priority over representative fallback

The representative-logical-r1 scan showed that unconditional logical-coordinate
sampling discarded exact masks: FFT's 128/256 elements became 512, Mamba's
single-column output became all 32 columns, and RoPE lost the parent bounds
required to query its supplied position IDs. The user approved correcting the
priority: preserve existing exact domain analysis before representative fallback.

## Change

Ordinary temporal first-iteration selection stays as designed. Before sampling
logical-element variables, try the existing exact partitioner on the residual
predicate and its complement. Accept only complete results for both arms. Do not
add exact enumeration, infer missing bounds, or invent a new counting algorithm.

When exact partitions exist, retain logical variables and let the existing
context traversal enter each arm under its narrowed expression context and
predicate. This preserves input-query bounds, symbolic addresses and selected
element counts. Empty arms remain inactive. The existing execution-group
representation and P1/P2/P3 consumers remain unchanged; this patch allows the
traversal to carry the established exact domains through that representation.

Multi-box arms keep one operation owner and the complete union predicate. Their
existing workload query counts the union once. Single-box arms alone narrow the
expression context directly. Nested fallback selects a legal joint minimum from
the current exact parent domain, not the declaration's possibly excluded start.
Unknown legal support retains the unresolved condition.

Mixed thread/element masks keep the prior representative-plus-thread route:
their exact partition is not yet a separable workload input. This patch does not
expand that contract or turn an existing approximation into a new requirement.

When exact partitioning is incomplete, use the reviewed representative-minimum
fallback. Temporal and logical representatives remain predicate-only. Physical
thread and WS exclusions remain unchanged. No backend option or workload
full-domain fallback is added.

## Validation

Tests cover exact masks, complementary disjoint domains, temporal representative
plus logical mask, repeated selection lineage, supplied-input lookup after CTA
reselection, and continued fallback for unsupported periodic/coupled masks.
The supplied-input fixture must register its content view as well as values.

Final checkout: `/tmp/logical-priority-r1-checkout` (r2 overlay, frozen for scan).
Nine targets: `/data/home/ang.gao/tmp/logical-priority-r2-targets`.
Four examples: `/data/home/ang.gao/tmp/logical-priority-r2-examples`.
[Target evidence](validation/logical-priority-targets.json).

Independent implementation review approved after fixing multi-box duplicate
counting and nested effective-minimum selection. The reviewer independently ran
20 focused tests successfully. The final broader suite passed 78 tests, with one
pre-existing expected failure. `git diff --check` passes.

All nine targets complete with zero requirements and no lineage diagnostics:

| Case | Kernel body (microseconds) | Comparison |
| --- | ---: | --- |
| rope-position-ids | 0.21259493181782854 | Restored pre-regression result; no atomic operation remains. |
| gdn-merge-bwd-outputs-tl-s8192 | 34.494363069882205 | Restored pre-regression result. |
| mamba-decode | 2.9748374052815874 | Restored pre-regression result. |
| fft-c2c-256-batch32 | 0.6288819411201862 | Restored pre-regression result. |
| attention-decode-nosplit-rope-f16-k8192 | 147.5612193339463 | Restored pre-regression result. |
| avg_pool2d_kernel-explicit-f16 | 5.799851253377997 | Previous representative-path gain retained. |
| avg_pool3d_kernel-explicit-f16 | 7.412580801793081 | Previous representative-path gain retained. |
| max_pool2d_with_indices_kernel-explicit-f16 | 173.40508853055 | Previous representative-path gain retained. |
| mamba-cb | 0.2794999643462786 | Previous representative-path gain retained. |

All four staged examples retain identical source workload and latency relative
to logical-boundary-r1: GEMM 1764.8001684481603, GQA 561.4463536699903,
GELU 126.7032036458077, Sum 43.63539435386268 microseconds.

Full scan completed: `/data/home/ang.gao/tmp/logical-priority-r2-full-scan`,
exit code 0, 1889.02 seconds, staged route, four workers, 600-second per-case
limit. All 268 selected cases finished; the five existing deferred cases remain
excluded. [Full comparison](validation/logical-priority-full-comparison.json).

225 cases produce latency (204 non-WS, 21 WS), including five with retained
semantic gaps. Four cases have 62 requirements; 39 failures are unchanged
(15 capture, six build, 18 analyze). Relative to representative-logical-r1,
RoPE recovers and the four inflated estimates return to their earlier values;
no latency is lost. Relative to logical-boundary-r1, four cases gain latency,
all previously available latency values are unchanged, and the failed-case set
is identical. Remaining requirement cases: topk-selector (52),
moe-contiguous-aligned-scan (7), grouped-gemm-nt-m8192-g8 (2), and
attention-nsa-topk-s8192-h16-d128 (1).
