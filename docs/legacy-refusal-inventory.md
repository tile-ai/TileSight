# Legacy Admission and Consumption Inventory

Inspected baseline: `113b992`. The source audit and the completed frozen
full-catalog baseline are recorded separately below.

## Frozen baseline chain

`translate()` first runs `_Walker.walk()`, then constructs `source_input()`,
queue interpretation and ordinary interpretation. Only afterward does
`prepare_program()` normalize the neutral program. Emission builds the official
Program, supplements protocol relations and accounts for ordinary relations.

Consequently, a new recursive interpreter's supported structure does not prove
that the public entry reaches it. Conversely, recording an interpreted relation
does not prove that the emitted Program consumes it.

The current development entry has since moved to `collect_source` using the
recursive interpreter and vocabulary adapter, followed by queue/ordinary
interpretation, recursive program projection, and the common normalizer.
`_Walker.walk()` is no longer the public structural entry. The matrix below
remains the frozen audit inventory; later evidence records individual repairs
and does not imply that every listed consumer gap has been closed.

## Priority matrix

| ID | Location and current condition | Existing information / consumer | Required retirement or integration |
| --- | --- | --- | --- |
| E1 | `analyze._if`: nonconstant non-thread condition raises `BRANCH_UNSUPPORTED` | `dependencies.recursive` already preserves branch alternatives; `domains.partition` resolves bounded domains | Extract branch-qualified products without flattening mutually exclusive work; connect the resulting domain/structure to emission. Removing the raise alone is incorrect |
| E2 | `analyze._for/_trips`: temporal extent must be constant or CTA-only; role changes inside a loop reject | Recursive axes and entry/exit scalar states exist; unresolved axis bounds remain explicit gaps | Separate factual structure retention from supported work-domain projection; preserve the agreed WS topology boundary |
| E3 | `_predicated/_thread_interval`: arithmetic-progression selection and contiguous roles | Recursive participant domains and domain partitions exist | Keep physical participant identity and work multiplicity; do not classify every thread predicate as WS |
| E4 | `_slice/_element_slice/_prove_access`: axis-pick, contiguous image and whole-tile restrictions | Source accesses retain storage, expressions, extents and participant domains | Separate dependency-region interpretation from cache/operation projection constraints. A cache representation gap is not absent read/write semantics |
| E5 | `_evaluate/_check_expr/_interpret_stmt`: unknown operations or unsupported statements stop collection | Source tree, call facts and localized recursive gaps exist | Preserve unknown occurrence and potentially affected state, with no zero-work/no-effect claim; continue unrelated structure |
| P1 | `prepare_program` calls `_structure`, `_mark_carried`, `_ssa` before returning a program | Recursive state-transfer relations exist separately | Identify obsolete version decisions and replace them with the existing resolved relations; retain physical WAR/WAW after value renaming |
| P2 | `ordinary_input._ordinary_basis/aggregate_leaf`: only enumerated synchronous copy/reduce/elementwise products, excluding actor/ring/window/barrier and event effects | Same source products and access facts; explicit gap reasons | Distinguish a true incomplete transfer from a missing aggregation consumer or an alternative protocol consumer; never drop element or thread multiplicity |
| P3 | `ordinary_projection.project_ordinary`: only same-Sequence endpoints without round relations are counted; adds zero edges | Traverses nested Loop sections but does not cross Sequence/section boundaries or enter Pipeline; endpoints must identify unique source products with ordinal zero | Account for nested entry/exit order and emit required loop-carried relations; keep exact source-product/site/round identity |
| P4 | `protocols.verify_effects`: selected recursive barrier/queue paths coexist with legacy gates and fallback | Addressed barriers, generation counters, queue projections and owned relations | Retire legacy admission only where recursive semantics and actual official consumers replace it; retain common data dependencies |
| R1 | `Profile.program` is assigned only after successful `translate` | Walker failure precedes recursive interpretation; prepare failure loses already computed source/queue/ordinary local results | Preserve localized source diagnostics through public result and JSON/HTML/CSV/Perfetto without falsely marking full latency |
| R2 | Ordinary gaps can be reported alongside an otherwise complete backend result | Some relations may already be satisfied by official structure or another consumer | Classify actual missing semantics versus redundant/unneeded projection evidence; do not turn every diagnostic into a new blanket guard |
| P5 | `prepare_program` calls `validate_program_accesses` after `_ssa`, before returning | Source facts and recursive interpretations already exist | Separate unsupported target projection from inconsistent facts; do not retire both indiscriminately |
| R3 | `builder` assigns `Profile.emitted` only after `emit_program` returns | Protocol supplement failure discards already constructed official Program and local protocol facts, and prevents ordinary projection | Preserve stage-specific results and incomplete consumption diagnostics; do not run a falsely complete latency estimate |

Rows identify work to investigate, not permission to remove all associated
conditions. The patch plan for each row must identify the authoritative source
fact, existing interpreter result, actual official consumer and residual gap.

## Explicit retained boundaries

- One WS role containing multiple sequential loops and unequal role trip counts
  remain outside the agreed joint-pipeline projection.
- Multi-device-kernel association and compiler/backend/environment failures are
  not ordinary recursive structure limitations.
- Unknown effects remain a semantic gap. Their operands are not assumed to be
  read-only, write-only or effect-free.

## Baseline execution record

The fixed catalog validates as 273 cases at TileOps
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
TileLang is 0.1.12 and TileSight is the clean
`75428c41b7a1127497151a3db4316a1223d342cf` checkout.
The scan uses four isolated workers, hidden GPUs and a 900-second per-case
timeout. IDs, source hashes, environment and results are retained with the run.

The first preparation attempt used a source archive without Git metadata.
`core.adapter_revision()` therefore failed before profiling; that aborted
attempt is retained separately and is not a parser baseline.
The corrected scan uses a detached checkout of the actual baseline commit.

The corrected scan completed all 273 cases: 130 complete, 137 refused and six
failed. These are baseline outcomes, not outcomes of the retirement work.
The baseline manifest and per-case results remain in the remote run directory
`/tmp/legacy-retirement-baseline-113b992.W4n2MH/results`.

The largest refusal groups are access-region projection (23), index
interpretation (21), nonconstant branch admission (18), device-kernel
association (14), target access predicates (13), and expression domains (9).
These categories are not all obsolete guards. A subsequent refusal after
removing an earlier gate must be tracked against the same case identity.

The 18 branch-admission cases include temporal conditions (`k_idx == 0`,
`0 < ki`), CTA conditions (`by < 4`, `pid < 8`), mixed CTA/temporal conditions,
address arithmetic, and data-dependent loads. A single unconditional branch
flattening would therefore be incorrect.

An early observed E1 instance is `gemm-ws-f16-8192`: the frozen TileOps case
is refused at `0 < ki`, guarding a delayed WGMMA wait and free-barrier arrival.
This is not the primary GEMM example: its kernel and four-stage configuration
must not be conflated with the example's validation.
The recursive barrier and scalar-state consequences of this branch still need
checking after entry extraction; this observation alone does not prove that
removing E1 will produce a complete result.

## Frozen product-test baseline

The same frozen checkout completed its full suite with 1,457 passed, two
skipped and one failed in 3,930.47 seconds. The skipped measured-feedback
adoption tests use an observation compiled by a different TileLang version.
The failure is
`test_queue_coordinates.py::test_real_gqa_producer_full_loop_survives_role_window_shift`:
all coordinate assertions pass, but its last assertion still expects
`not_selected` after the barrier consumer has migrated to `recursive_consumed`.

An independently approved test-only maintenance change updates that one
obsolete stage expectation without accepting both statuses or removing its
coordinate checks. Existing barrier-flip and boundary tests cover the migrated
multi-consumer protocol and negative cases. The corrected test and these
protocol tests passed together: 28 passed in 901.33 seconds on an isolated
baseline checkout. Independent code review approved the test-only change.
The frozen baseline result above remains unchanged in the record.

## Recursive public-entry development scan at `97b34c4`

This run completed with exit code 0 and all 273 original case IDs present.
Preflight compared the full baseline manifest: case order, kernel snapshot and
example hashes, TileLang/TileSight revisions, Python, worker count, timeout and
GPU visibility all match. Among comparable execution inputs, only the adapter
revision changes; candidate bookkeeping also records its purpose and clean
worktree status. Results are at
`/tmp/recursive-cutover-97b34c4.hmSBIh/results`; this is a development scan,
not final acceptance.

| Frozen baseline status | Candidate status | Cases |
| --- | --- | ---: |
| Complete | Complete | 90 |
| Complete | Partial | 40 |
| Refused | Partial | 122 |
| Refused | Refused | 15 |
| Failed | Failed | 6 |

Candidate totals are 90 complete, 162 partial, 15 refused and six failed.
There are **no newly complete cases**. A change from refused to partial means
more diagnostics survived; it is not an increase in complete model coverage.
The 40 lost complete results are regressions to repair, not accepted boundaries.
The four primary examples are a separate validation set and cannot substitute
for this comparison.

### Regression ledger

35 cases stop at `SOURCE_PROJECTION_INCOMPLETE`:

- `ada-layernorm-f16-8192x1024`
- `ada-zero-layernorm-f16-8192x1024`
- `adaptive_avg_pool2d_kernel-explicit-f16`
- `alibi-explicit-67108864`
- `all-edge-f16-2x8192x64`
- `any-edge-f16-2x8192x64`
- `batchnorm-bwd-f16-c256-l8192`
- `bmm-f16-b2-8192`
- `broadcast-generic-mul-f32-65536x16`
- `broadcast-row-eq-staged-bf16-8192x128`
- `broadcast-row-mul-f32-8192x128`
- `clamptensor-explicit-67108864`
- `count_nonzero-edge-f16-2x8192x64`
- `fp8-quant`
- `gdn-prefill-output-o-bthd-tl-s8192`
- `gdn-reduce-dh-recurrence-partials-tl-s8192`
- `geluandmul-explicit-67108864`
- `gelutanhandmul-explicit-67108864`
- `groupnorm-affine-f16-m8192-d256`
- `groupnorm-no-affine-f16-8192x256`
- `inf-norm-f16-8192x8192`
- `instancenorm-affine-f16-8192x1024`
- `instancenorm-no-affine-f16-8192x1024`
- `l1-norm-f16-8192x8192`
- `l2-norm-f16-8192x8192`
- `maskedfilltensorvalue-explicit-67108864`
- `rope-ropeneoxkernel-1d`
- `shared-expert-silu-leaf`
- `siluandmul-explicit-67108864`
- `sinusoidal-explicit-67108864`
- `softplus-explicit-67108864`
- `std-f16-8192x8192`
- `unmapped-gemm-basic-f16-8192`
- `var-f16-8192x8192`
- `var_mean-f16-8192x8192`

The messages separate multi-statement element projection, unconsumed lexical
bindings, non-affine lane images and unknown attribute wrappers. They are not
one interchangeable refusal. The GroupNorm investigation and proposed shared
repair are in `structured-element-projection-plan.md`; it does not claim to
repair every case in this group.

Four cases stop at `ACCESS_REGION_UNSUPPORTED` (on-chip address coverage):
`adaptive_max_pool2d_kernel-explicit-f16`, `engram-decode`,
`gla-fwd-output-s8192`, and `rms_norm-f16-8192x8192`.
`batchnorm-train-f16-c256-l8192` stops at `INDEX_UNSUPPORTED` for
`bx * 8192 + l_tile * 1024 + j`. These five need separate causal inspection;
their checks must not be removed on the assumption that B2 explains them.

The full native r3 test process completed: 1,767 passed, 62 failed and two
skipped in 4,429.57 seconds. Its JUnit report is
`/tmp/public-entry-full-r3.fnSz4C/full-tests.xml` (1,831 collected tests).
It is an earlier cutover candidate, before the fixes committed in `668e6cf`,
`96e54df` and `18b1e76`; it is not the final suite result for `97b34c4` or the
current checkpoint. The failures are being classified against current code.
Do not call all 62 failures obsolete tests or all 62 current regressions.

Initial signatures include unknown structural attributes, missing source-product
ordinals in test wiring, partial protocol diagnostics observed at the former
executable-output boundary, real element/access projection gaps, and queue
identity assumptions. Classification and targeted reruns must preserve the
original semantic assertions. The already verified B2.1 recovery is recorded
in `structured-element-projection-plan.md`; it does not rewrite this historical
scan or suite result.

### Independent classification of the 62 historical test failures

Read-only review against `18b1e76` classified each first failure once:

| Category | Tests | Interpretation |
| --- | ---: | --- |
| Corresponding fix exists; rerun the original assertion | 20 | Nine compiler-scheduled example GEMM/WS-wrapper tests, seven migrated barrier-projection tests, and four GDN multi-product/frontier tests. |
| Fixture or observation-point migration needed | 20 | Five element-product fixtures omit actual source-event inventories; nine inspect incomplete protocol objects at the former executable-output boundary; five hardcode queue event IDs; one uses the old copy-channel fixture before reaching its intended warpgroup counterexample. |
| Production projection still incomplete | 21 | Seventeen compiler-plan tests are blocked by `threadblock_swizzle_pattern`; three guarded-read cases retain unconsumed floating bindings; one GLA case has incomplete on-chip access mapping. |
| Further judgment required | 1 | The after-producer-loop publication test first encounters a replacement `Evaluate(0)` with no consumed semantics, before the intended helper assertion. |

This classification is not a current-HEAD pass/fail count. In particular,
the 17 compiler-plan failures are not explained by the already repaired exact
`kWarpSpecializationScope` wrapper. The captured BMM/basic GEMM IR has a different
swizzle attribute. Its cache/scheduling meaning must be handled explicitly,
not dropped to let a downstream protocol test run.

Migration must retain original semantic assertions: actual source ordinals and
cross-invocation identity, precise unresolved protocol diagnostics, all five
template-prefix counterexamples, and the actual partial-warpgroup input.
An incomplete diagnostic object must not be passed to `analyze` as executable
work. The publication test also requires a meaningful no-op/source-observation
decision rather than merely accepting an earlier error.

First rerun the 20 tests with corresponding fixes on the current isolated
checkpoint. Subsequent bounded groups and the final full suite remain required;
do not launch another full scan solely to reclassify these known signatures.

The original 20 selected failed node IDs were rerun on `18b1e76`: **20 passed**,
no skips, in 97.81 seconds. Evidence:
`/tmp/legacy-limit-fixed20-18b1e76.TKYSwf/fixed20.xml`. No assertion or test input
was changed for this rerun. This confirms this group only; the remaining
20 fixture/observation cases, 21 production-gap cases and one unresolved test
still require their planned work and verification.

### GLA selected-region investigation

An independent read-only native probe of `gla-fwd-output-s8192` on the
compiler-plan binding candidate confirms a real operand-projection gap, not
missing recursive coordinates. The shared `q_s` buffer has shape `(64,128)`;
the read indices are `(i_t,i_k)`. The interpreter retains `i_k` as a temporal
axis over `[0,128)` and `i_t,i_j` as element axes of extent 64 each. The current
`_element_operand` supplies the whole buffer, while `_element_access` requires
whole-buffer on-chip coverage. One column per iteration cannot satisfy that
contract even though its indices and bounds are available.

Keep the following quantities separate:

| Quantity | Elements |
| --- | ---: |
| Unique addresses in one iteration | 64 |
| Scalar reads in one iteration, including broadcast reuse | 4,096 |
| Scalar reads over 128 iterations | 524,288 |
| Union of addresses over those iterations | 8,192 |

The repair needs an actual selected-region operand projection retaining
storage identity, symbolic indices and temporal coordinates, together with
its mapped-operand and dependency consumers. Removing the coverage check or
substituting the cross-iteration union for the per-iteration footprint is not
a repair. Preserve broadcast multiplicity, accumulator recurrence and the
distinct `g_cumsum_s` read mappings. This is a separate production slice from
compiler-plan identity binding and test-observation migration.

The frozen `113b992` result uses a different abstraction: `i_k` is a serial
element lane producing synthetic `A_frag__terms` of shape `(128,64,64)`, followed
by a reduction. Its `414.302348` microsecond estimate is historical evidence,
not an established timing invariant for a temporal-loop projection. Any
replacement must reconcile work, reads, recurrence and official loop/reduction
semantics before interpreting a timing difference. The probe preserved the
original partial result; it changed neither production code nor the kernel.
