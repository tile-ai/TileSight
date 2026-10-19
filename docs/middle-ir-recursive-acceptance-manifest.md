# Recursive Interpreter Cutover Acceptance Manifest

Revision: 1. Date: 2026-10-19. Status: independently reviewed acceptance scope,
not test results. The reviewer independently verified the five file hashes below.
Companion design: `middle-ir-recursive-interpreter-design.md`.

## Frozen inputs

Reference: dependency rebuild R0 snapshot
`dependency-rebuild-r0-20261019-113119`, base commit
`15455d0e66734a957c65fedc4ac55aa0452219b1` plus the snapshot's recorded dirty
files. A commit alone does not identify that frozen worktree.

Primary example case keys: `gemm`, `gqa`, `gelu`, `sum` in `examples/cases.json`.
Use their exact factory args, specialization, bindings and pass configuration.
Do not substitute `gemm_pipelined` for `gemm` without a reviewed scope change.

| Input | SHA-256 of inspected file |
| --- | --- |
| `examples/cases.json` | `cbab41f180a54e22dd2ba0a2ddee048f6bb025aefa7c69888ab048c34bd20124` |
| `examples/kernels/gemm.py` | `534c696e3362865468041fd8a623f1866e87b3100d11e3c570212420eedd3927` |
| `examples/kernels/gqa.py` | `10eefd60c77ebbc73ad7a0f00db315f95107eab752de7ec12a902cc23ed045ad` |
| `examples/kernels/gelu.py` | `275adb0042546596a2471f502466c9649513e6d0ba914d9157ad0b897ee905a7` |
| `examples/kernels/sum.py` | `80e7ed9e1a1408d8dc386a25ff9d2967ecc2192b407685f4cfde50558d120a50` |

Initial compiler/backend references: TileLang 0.1.12; TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`. Record actual environment and source
hashes with each run. Keep results from different environments separate.

## Required semantic cases

The IDs fix obligations; implementation test function names are added when each
slice is reviewed. These are planned tests, not claims that they already pass.

| ID | Case | Required assertion |
| --- | --- | --- |
| RI01 | `i in [0,8)`, branch `2<=i<5`, access `S[i]` | Effective image `[2,5)`; original parent context unchanged |
| RI02 | Disjoint branch range; zero-lane scalar of rank zero | Empty transfer/work, not an ordinary scalar covering write |
| RI03 | Serial element `A(i); B(i)` and parallel counterpart | Serial `(i,position)` order; no fabricated inter-element order in parallel case |
| RI04 | Ordinary choice with missing else and partial overwrite | Conditional previous definitions preserved outside overwrite |
| RI05 | Loop in branch, branch in loop, sibling loops | Entry/exit states correctly composed; zero/one trips retained |
| RI06 | Writer `S[i]`, reader `S[j-2]`; same-coordinate negative case | Derived distance two; no invented prior-round producer from same-round equality |
| RI07 | Leader thread, strided subset and interval-union complement | Correct participants/work; no automatic WS classification |
| RI08 | `tid<P and k<N-1`; logical element predicate | Joint domain retained; element mask not a physical role |
| RI09 | Repeated role fragments with intervening common operation | Domain-qualified order and exactly-once common work |
| RI10 | Swap cross-role analysis order, including overlapping domains | Identical relations; no premature external read or writer deletion |
| RI11 | Two-slot producer/consumer protocol across >=3 generations | Correct handoff, reuse, initialization and parity wrap |
| RI12 | Multiple barrier groups/arrays and named IDs | Separate addresses/namespaces; no name-only pairing |
| RI13 | Async commit/arrival and nonzero wait-group | Completion only from defined semantics; newer groups remain pending |
| RI14 | Reroll/split retained and folded operations | Complete source/product/iteration maps and correct boundary work |
| RI15 | Target auto-inference and explicit relations together | No unintended distance-zero edge; capacity and workload retained |
| RI16 | Unsupported multiple WS loops / unequal role trips | Preserved source result and explicit target boundary; no false latency success |

## Cutover conditions

Progress record: slice 1 (see `middle-ir-recursive-slice1-plan.md`) independently
passed bounded RI01-03 fixture checks. This is not a cutover result: four-example
new-path migration, state versions, WS and general projection remain pending.

All supported cases above must exercise the new interpreter. Each implementation
slice includes at least its applicable real-emitter/official-analyze tests;
source-only unit tests do not substitute for backend consumption. RI16 checks a
boundary, not numerical success. No product legacy selector is added.

Four examples must generate model results and compatible reused-runtime joint
results with JSON, HTML, CSV and Perfetto. Observations must match the kernel,
configuration and measured scope; unmatched/missing observation is reported as
a validation gap, not replaced by fabricated values or automatically recollected.
No analyzable periodic timeline is a valid explicitly labeled report outcome.

Compare operation work, cache inputs, dependency sets, source attribution,
latency and analysis elapsed time. Explain intended corrections; do not require
equality to known-wrong baseline edges. Final acceptance only measures/reports;
any newly discovered implementation fix returns to a reviewed change stage.
