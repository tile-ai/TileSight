# Legacy Admission and Consumption Inventory

Inspected baseline: `113b992`. The source audit and the completed frozen
full-catalog baseline are recorded separately below.

## Current chain

`translate()` first runs `_Walker.walk()`, then constructs `source_input()`,
queue interpretation and ordinary interpretation. Only afterward does
`prepare_program()` normalize the neutral program. Emission builds the official
Program, supplements protocol relations and accounts for ordinary relations.

Consequently, a new recursive interpreter's supported structure does not prove
that the public entry reaches it. Conversely, recording an interpreted relation
does not prove that the emitted Program consumes it.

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
