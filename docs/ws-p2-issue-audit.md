# WS P2 thread-event validation

## Accepted scope

This validates independent thread-event projection in P2 on 2026-10-29. It does
not validate complete WS barrier-generation solving, data dependencies,
cross-round closure or backend latency. Those stages remain explicitly pending.

The earlier single-frontier candidate was rejected: it connected producer-last
through a full-CTA scalar condition to consumer-start, although the two edges
concerned different thread subsets. The current representation keeps one source
operation and separate event identities for its independent thread subsets.
Events are not merged or assigned equal times through their source-work identity.

Independent design and code review passed after two corrections: direct
expression parents are established before event projection, so a pending call
cannot be bypassed; disjoint cell updates do not use alternative-branch joining,
which would retain obsolete issue frontiers.

## Verification

The pinned TileOps revision is `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
All 36 WS cases from the fixed 273-case catalog were scanned through P2.
The scan finished in 142.22 seconds with no worker or report failure.

| Check | Result |
| --- | --- |
| Source operation inventory | 6,145 operations retained |
| Projected events | 7,840: 6,610 active, 104 inactive, 1,126 locally unresolved |
| Event relations | 7,745 ordinary and 256 finite-boundary relations |
| P1 WS-product comparison | Prepared WS structure, source work and protocol products unchanged; unordered `protected_variables` lists compared after sorting; whole-report run identity is not compared |
| Event projection | Identity, source attribution, nonoverlapping cells and exact per-thread fraction sums checked |
| Expression projection | Only direct source parent/child relations in the same cell; no bypass of pending intermediate calls |
| Issue and boundary relations | Source order, active event references, cell identity and first/last-active selector ownership checked |
| Composed domains | All current issue/value edges remain within a physical cell, preventing cross-cell transitive paths |
| Original GQA counterexample | All nine false paths absent, with both original endpoint operations still active |
| Focused native tests | 146 passed |
| Downstream native tests | 111 passed; overlaps with the focused batch exist |

The independent serialized-product audit found no contract violations in all
36 cases and the two main WS examples. This is bounded validation of the event
stage, not proof of complete WS semantics.

The four-example comparison preserved source workload and existing model
results. GELU remains 126.7032036458077 us and Sum 43.63539435386268 us at residency
1. GEMM and GQA remain pending WS solver/backend completion. Event partitioning
does not modify the workload-pass product; participation fractions are only for
known per-thread counts, never generic tile FLOPs, transaction bytes, arrival
thresholds or latency scaling.

## Local pending records

29 catalog cases have no P2 issue-stage diagnostics. Seven retain local gaps.
The kernel is not globally rejected, and every source operation remains visible.

| Case | Remaining issue |
| --- | --- |
| `attention-dense-fp8-s8192` | Existing nested handoff/extern conditions; 19 event memberships unresolved |
| `moe-grouped-gemm-tight` | Existing nested handoff, loop-domain and shared-state issues; 191 event memberships unresolved; one cross-cell register-control call |
| `unmapped-gqa-ws-persistent-causal-8192` | Existing nested handoff mapping; six event memberships unresolved |
| `unmapped-gqa-ws-persistent-noncausal-8192` | Existing nested handoff mapping; six event memberships unresolved |
| `gqa-ws-f16-s8192-h16-kv4-d128` | One `set_max_nreg(24, 0)` call spans multiple event cells; collective event granularity pending |
| `shared-expert-dense-down` | 24 cross-cell protocol/tile calls need operation-specific event granularity |
| `shared-expert-dense-gate-up` | Same 24 cross-cell protocol/tile calls |

Across the two Shared Expert cases, each set of 24 comprises two register
controls, two mbarrier waits, two WGMMA GEMMs, four WGMMA waits, two operand
fences, six copies, four storage synchronizations and two proxy fences.
These retain their original source/protocol records. Their event mapping is
pending rather than inventing a whole-domain join or copying complete tile work
into every cell. This limitation must be resolved by the relevant operation or
protocol semantics; the current result must not be advertised as full coverage.

## Case inventory

`Checked` means no additional issue was found within this event-stage audit.
`Local pending` refers to the preceding table. Neither label asserts WS latency
or complete barrier/data dependency coverage.

| Case | Operations | Events | Result |
| --- | ---: | ---: | --- |
| attention-bwd-f16-s8192-h16-kv16 | 58 | 59 | Checked |
| attention-bwd-f16-s8192-h16-kv4 | 58 | 59 | Checked |
| attention-decode-nosplit-f16-k8192 | 66 | 67 | Checked |
| attention-decode-nosplit-rope-f16-k8192 | 83 | 84 | Checked |
| attention-dense-fp8-s8192 | 539 | 542 | Local pending |
| attention-mha-paged-decode-nosplit-k8192 | 79 | 80 | Checked |
| attention-mla-decode-split1-k8192 | 1287 | 1290 | Checked |
| attention-paged-decode-nosplit-k8192 | 76 | 77 | Checked |
| attention-sliding-f16-s8192 | 95 | 96 | Checked |
| attention-sliding-varlen-s8192 | 139 | 140 | Checked |
| bmm-fp8-b1-8192 | 17 | 18 | Checked |
| conv1d_kernel-explicit-f16 | 36 | 37 | Checked |
| conv1d_pointwise_kernel-explicit-f16 | 20 | 21 | Checked |
| conv2d_1x1_kernel-explicit-f16 | 14 | 15 | Checked |
| conv2d_kernel-explicit-f16 | 53 | 54 | Checked |
| conv3d_kernel-explicit-f16 | 74 | 75 | Checked |
| deltanet-decode-fp32-b64-h16-d128 | 11 | 12 | Checked |
| deltanet-decode-native-b64-h16-d128 | 263 | 264 | Checked |
| fp8-lightning-indexer | 44 | 45 | Checked |
| gated_deltanet-decode-fp32-b64-h16-d128 | 12 | 13 | Checked |
| gated_deltanet-decode-native-b64-h16-d128 | 15 | 16 | Checked |
| gemm-w4a16-decode-k8192 | 128 | 129 | Checked |
| gemm-w4a16-dense-k8192 | 524 | 525 | Checked |
| gemm-ws-f16-8192 | 24 | 25 | Checked |
| gla-decode-fp32-b64-h16-d128 | 15 | 16 | Checked |
| gla-decode-native-b64-h16-d128 | 211 | 212 | Checked |
| gqa-ws-f16-s8192-h16-kv4-d128 | 309 | 375 | Local pending |
| group_conv2d_kernel-explicit-f16 | 56 | 57 | Checked |
| group_conv3d_kernel-explicit-f16 | 77 | 78 | Checked |
| moe-grouped-gemm-tight | 264 | 447 | Local pending |
| shared-expert-dense-down | 189 | 892 | Local pending |
| shared-expert-dense-gate-up | 189 | 892 | Local pending |
| unmapped-gqa-wgmma-prefill-8192 | 61 | 62 | Checked |
| unmapped-gqa-ws-persistent-causal-8192 | 476 | 479 | Local pending |
| unmapped-gqa-ws-persistent-noncausal-8192 | 520 | 523 | Local pending |
| unmapped-mha-decode-nosplit-8192 | 63 | 64 | Checked |

## Reproducibility

Frozen artifacts on `tileops-jp`:
`/data/home/ang.gao/development/ws-thread-events-20261029-r2/`.

- `ws-scan/`: all per-case reports, source hashes, coverage and execution state.
- `examples-r1/`: final four-example P1/P2/workload and model snapshots.
- `ws_thread_event_audit.py`, `thread-event-audit.json`: independent serialized-contract checks.
- `former-gqa-bridge-checks.json`: explicit recheck of all nine earlier false paths.

The rejected whole-event candidate remains separately available under
`ws-common-issue-20261029-r1`; it is not the accepted event representation.
The generic scan summary counts ordinary Pipeline scopes separately and may
label WS-only cases `no_pipeline_scope`. This validation explicitly reads
`pipeline_analysis.ws_scopes`, its source endpoints and thread events.
