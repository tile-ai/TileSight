# Representative logical branch validation

Date: 2026-11-05. Plan: [representative-logical-branch-plan.md](representative-logical-branch-plan.md).
Independent plan and implementation reviews approved. Relative to the frozen
logical-boundary-r1 checkout, production changes are limited to
`semantics/branch_selection.py`: eligible representative loop kinds and the
branch report notice. P2, P3 and analyze options are unchanged.

## Tests

The initial focused suite produced 82 passed / 4 failed. One was a new test
incorrectly expecting a branch selection inside a zero-trip loop; the loop is
already inactive and has no selections. Corrected that test assertion; the
complete new test file then passed all 10 cases.

The other three failures reproduce identically on `/tmp/logical-boundary-r1-checkout`:

- `test_coordinate_selection.py::test_data_and_direct_loop_coordinate_preserve_execution_condition`
- `test_coordinate_selection.py::test_data_load_predicate_retains_direct_coordinate_dependency`
- `test_structure_participant_loops.py::test_first_iteration_preserves_thread_filter_and_symbolic_addresses`

The first two expect pre-representative temporal behavior; the third compares
equivalent unsimplified/simplified predicate strings. They were not changed or
reported as passing. `git diff --check` passes.

## Targeted semantic checks

Reports: `/data/home/ang.gao/tmp/representative-logical-r1-targets`.
[Selection and comparison evidence](validation/representative-logical-targets.json).
All four complete with zero requirements and no instance-lineage diagnostics.
Their projected quantities have no unresolved numeric fields.

| Case | Latency (microseconds) | Selected logical domain |
| --- | ---: | ---: |
| AvgPool2D | 5.799851253377997 | 256 |
| AvgPool3D | 7.412580801793081 | 256 |
| MaxPool2D with indices | 173.40508853054998 | 512 |
| Mamba CB | 0.2794999643462786 | 4096 |

Mamba's `ss <= ll` selects then with `ll=ss=0`; the tile remains 64 by 64,
not a triangular exact count. Pooling records minimum `i` and kernel-loop
coordinates. Existing representative-CTA selection remains active (the pooling
records select a legal CTA before P1 reselection); these are not claims about
the path at CTA zero. Final Program ledger contains both initial and P1 branch
selections, including original conditions and representative bindings.

Tests separately verify a false minimum with no else remains empty, nonzero
minima, aliases, mixed physical-thread participation, unknown/zero extent,
repeated selection/CTA rebinding, and WS internal and surrounding exclusions.
Real addresses, loop ranges and work-domain extents remain unspecialized.

## Four examples

Reports: `/data/home/ang.gao/tmp/representative-logical-r1-examples`.
All four complete. Source workload and final Program tables are exactly equal
to `logical-boundary-r1-examples` after excluding per-run `input_identity`.
Latency is also exactly equal: GEMM 1764.8001684481603, GQA 561.4463536699903,
GELU 126.7032036458077, Sum 43.63539435386268 microseconds.

## Full scan: complete, regression requires discussion

Frozen checkout: `/tmp/representative-logical-r1-checkout`.
Output: `/data/home/ang.gao/tmp/representative-logical-r1-full-scan`.
Detached worker PID: 2724998. Completed with exit code zero in 1762.08 seconds.
Four workers, 600-second per-case timeout,
staged route, unchanged persistent/MLA exclusions and backend revision.
Compare against `/data/home/ang.gao/tmp/logical-boundary-r1-full-scan`
(221 latency / 8 requirement cases / 39 failures).
[Case-by-case comparison](validation/representative-logical-full-comparison.json).

| Outcome | Before | After |
| --- | ---: | ---: |
| Cases | 268 | 268 |
| Latency | 221 | 224 |
| Requirement cases | 8 | 5 |
| Requirement records | 103 | 65 |
| Failures | 39 | 39 |

All four targeted cases recover latency. `rope-position-ids` loses latency
(previously 0.21259493181782854 microseconds) and now has two
`global_transfer_bytes_unresolved` records and one
`scalar_operation_count_unresolved`. Its outer `bx*256+i < 16` condition selects
then with representative `i=0`; the inner condition comparing `position_ids[...]`
to its clamped value remains `incomplete_attribution`. One instance reports
`logical_element_predicate_unresolved`. This is a regression to investigate,
not evidence for adding a new fallback without discussion.

The other four requirement cases are unchanged: TopK selector 52, MoE contiguous
aligned scan 7, Grouped GEMM 2, NSA TopK 1. Failed case identities are unchanged:
18 analyze, 15 capture, 6 build.

Four retained latency values change (microseconds):

| Case | Before | After |
| --- | ---: | ---: |
| gdn-merge-bwd-outputs-tl-s8192 | 34.494363069882205 | 47.13310576003873 |
| mamba-decode | 2.9748374052815874 | 3.4827849422792725 |
| fft-c2c-256-batch32 | 0.6288819411201862 | 2.0399552324979577 |
| attention-decode-nosplit-rope-f16-k8192 | 147.5612193339463 | 148.01100437465564 |

These require semantic comparison of the selected paths; no correctness claim
is inferred from successful timing. No scan-driven fixes were made.
