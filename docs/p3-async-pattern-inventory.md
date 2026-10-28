# P3 asynchronous submission and completion patterns

Current scope: [P3-A/B/C](p3-staged-composition-design.md). Protocol interpretation
belongs to B's single-execution units. C uses ordered completion of whole nodes;
the historical cross-region transfer proposal below is retired. This inventory
remains useful for local protocol coverage, not for designing another C solver.

Status: source-based inventory, 2026-10-27. No P3 protocol implementation or
native protocol probes have run for this inventory. This is a bounded checklist
for [P3 boundary composition](region-composition-plan.md), not a new queue parser.

Update, 2026-10-28: P3 remains unimplemented. P2 has since added non-bulk cp.async
group interpretation, named barriers, collective value descriptions and reviewed
conservative participant ordering. The historical coverage paragraph below
predates those changes; P2 support does not establish P3 support. Protocol
inference belongs to Part B of the current P3 plan, not Part A partitioning.

## Scope and evidence

Inspect the TileLang source used by the model environment on `tileops-jp`:
`/data/home/ang.gao/development/tilesight-migration-20261015/tilelang-source`.
The inspected tree did not provide a Git HEAD through the read-only query; the
source-file hashes below identify the inspected content. Do not substitute an
upstream latest-version claim for this configured source.

The tables distinguish source semantics, current staged adapter coverage, and
future acceptance. Vocabulary registration alone is not protocol interpretation.
Historical `middle-ir-async-handoff-plan.md` contains useful earlier work but is
not proof that the new P1/P2/P3 stage path consumes those results.

## Mechanism inventory

| ID | Submission and commit | Matching object | Completion observation | Boundary consequence |
| --- | --- | --- | --- | --- |
| Q1: non-bulk cp.async | Async global-to-shared copies; `tirx.ptx_commit_group` lowers to `tl::cp_async_commit` | Physical launch, issuing thread domain, non-bulk copy queue, committed group ordinal | `tirx.ptx_wait_group(N)` lowers to `tl::cp_async_wait<N>`; guaranteed completion covers the older committed prefix | Covered copy effects can be completed; groups left pending and uncommitted copies remain outstanding. Collective tile completion requires coverage of its actual issuers |
| Q2: WGMMA | WGMMA atoms; `tl.warpgroup_commit_batch`; a lowered tile GEMM can contain an implicit commit | Launch, issuing warpgroup, WGMMA group ordinal | `tl.warpgroup_wait(N)` / `tl.wait_wgmma(N)` delegate to the same `cute::warpgroup_wait<N>` | Complete covered groups' relevant accumulator/source-use effects. Wait operand is a pending-group limit, not a tile-operation ID |
| B1: TMA load | Global-to-shared TMA transaction associated with mbarrier; expected transaction bytes and arrival operations are separate facts | Barrier declaration plus element address/slot, logical generation, participating domain and transaction ownership | Successful wait for that barrier generation, e.g. `tl.mbarrier_wait_parity` | Complete only transactions bound to that generation. Arrival threshold and transaction bytes both matter; parity alone is not a unique generation |
| Q3a: TMA store source-read wait | Shared-to-global TMA store; `tl.tma_store_arrive` commits a bulk group | Launch, issuing thread domain, bulk store group ordinal | `tl.tma_store_wait(N, read=True)` -> `cp.async.bulk.wait_group.read N` | Covered source reads complete, allowing source reuse under the required participant ordering. Destination-write completion remains pending |
| Q3b: TMA store full wait | Same submission and queue as Q3a | Same bulk group identity; do not create a second queue for the full wait | `tl.tma_store_wait(N, read=False)` -> bulk wait without `.read` | Covered source reads and destination writes complete with the PTX visibility scope; not automatically a global rendezvous with unrelated threads |
| B2: cp.async to mbarrier association | `tl.ptx_cp_async_barrier_noinc` -> `cp.async.mbarrier.arrive.noinc` | Issuer's covered preceding cp.async effects plus addressed mbarrier generation | Observation of matching mbarrier completion | Completion notification is deferred until the covered copies finish; the association call itself is not a blocking wait. `.noinc` arrival accounting must be checked against barrier initialization |

Q1, Q2 and Q3 are separate queue mechanisms. Never let a WGMMA wait complete a
copy queue, or a non-bulk copy wait complete bulk stores. A commit delimits work;
it is not a completion observation. Empty commits can still advance group order.
A wait with N > 0 leaves a suffix potentially outstanding; weaker later waits do
not erase a previously established completion prefix. For bulk stores, maintain
source-read and full-completion progress separately: a read-wait does not advance
the full-completion frontier.

WGMMA commit/wait is a collective protocol for the same warpgroup. An arbitrary
participant subset cannot establish whole-group completion. Missing participation
facts remain a local protocol gap, not a kernel-correctness verdict. B2 covers
the same issuer's preceding cp.async operations, not just already committed
groups; `.noinc` requires its deferred arrival contribution to have been included
in the barrier's expected arrival accounting.

PTX distinguishes bulk source-read completion from full completion. The latter
includes writes visible to the executing thread, not an unrestricted all-thread
visibility claim. See the [bulk wait specification](https://docs.nvidia.com/cuda/archive/12.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group).
The separate copy completion mechanisms are described in the
[CUDA asynchronous-copy guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html).

### Related operations that must not be mistaken for queue completion

| Operation family | Meaning to preserve | What it does not establish |
| --- | --- | --- |
| CTA or named barrier: storage sync, named arrive/sync | Participant rendezvous, barrier identity/count and ordinary memory ordering; arrive-only and arrive-and-wait differ | Generic completion of every asynchronous mechanism |
| `tl.fence_proxy_async` | Ordering/visibility between generic and async proxies, with its memory scope | Completion of pending transactions |
| `tl.warpgroup_arrive` / WGMMA fence and operand fence | WGMMA operand ordering or compiler register-use ordering, according to the specific lowering | A committed WGMMA group has finished; this is not an mbarrier arrival |
| Barrier initialization / expected bytes / ordinary arrive | Initialize or contribute to the matching generation's protocol | The generation already completed, or associated copy bytes were transferred |
| Loop exit, data completion dependency, external Sequence | Control flow, required event ordering, or chosen backend serialization | A matching source wait actually occurred |

TCGEN05/UMMA arrival calls and cluster-barrier forms also exist in the configured
source. They are separately marked future-target mechanisms, not assigned WGMMA
or single-CTA semantics by name. This H200-oriented inventory does not claim
support or observed catalog occurrences for them.

## Implicit completion inside a tile operation

The source has concrete cases where an outer item can include its own commit or
wait. These must be derived from the selected lowering path and attributes, not
from the spelling `copy` or `gemm` alone.

| Source path checked | Observed rule | Implication |
| --- | --- | --- |
| WGMMA macro, lines 282-357 | Emits atoms, one commit, and a wait if `wg_wait >= 0` | `wg_wait=0` drains preceding committed WGMMA groups for the participants; a positive limit may leave groups pending; a negative value omits the wait |
| TMA load in `copy.cc`, lines 2040-2100 | User-managed TMA path emits expected bytes and optional `emit_arrive`, then returns without a wait; the other shown path adds a parity wait | User-managed TMA cannot be treated as an already-completed tile copy merely because lowering can emit an arrival |
| TMA store in `copy.cc`, lines 2030-2037 | Commits the bulk group; the shown non-user-managed path adds `wait(0, read=True)` | This implicit wait establishes source-read completion, not full destination-write completion |

These are conditional rules from the inspected paths, not proof that every
middle-IR tile call selects those paths. Reliable existing mechanism/attribute
facts can support the classification. When the selected mechanism is unknown,
retain that uncertainty rather than rerunning a legacy parser or inferring a
completion from an operation name.

## Structural pattern list for P3

These are semantic sketches, not runnable TileLang examples. `submit`, `commit`
and `wait` refer to one explicitly identified mechanism and issuing domain.

| ID | Shape | Boundary treatment / probe expectation |
| --- | --- | --- |
| S1 | One tile operation internally submits, commits and waits | Export the internally established completion scope; read-only store completion remains distinct from full completion |
| S2 | `submit A; commit; unrelated B; wait(0); consume A` | Preserve queue state across B; bind the wait to A even though they are nonadjacent |
| S3 | `for serial k: submit A[k]; commit; wait(0); consume A[k]` | A matching full wait drains the covered mechanism's committed effects each body execution. A bulk read-only wait still leaves destination writes pending |
| S4 | `for serial k: submit A[k]; commit; wait outside loop` | P3 assumes the executed loop body's effects complete at loop.done and records the original protocol facts. P2 analysis is unchanged; no pending body family is transferred across this modeled exit |
| S5 | `submit/commit repeatedly; wait(N>0)` | Retain the outstanding suffix and relevant ordinal/domain information. A later `wait(0)` may drain it; no new periodic scheduling search in P3 |
| S6 | `submit; conditional or participant-restricted wait` | Preserve which paths/issuers observe completion. A wait by one unrelated thread group cannot complete another queue |
| S7 | Nested block or ordinary-loop boundaries between commit and wait | A lexical block does not reset queues. P3 loop completion closes only that loop's executed body, retaining source records and leaving header/parent protocols untouched |
| S8 | Several mechanisms, barrier slots, or generations interleaved | Match by mechanism plus physical object/issuer and generation; not nearest call, printed buffer name or parity alone |
| S9 | `submit; fence or ordinary CTA sync; use` with no matched async wait | Keep the missing async-completion finding. Ordinary memory rendezvous is not a substitute for the queue/barrier completion protocol |
| S10 | `TMA store; read-wait; overwrite source; later full-wait` | Record source reuse separately; destination effect remains pending until matching full completion is established |

For zero-trip ordinary loops the body creates no submissions, but header/local
once-only effects retain their own execution rules. Unknown counts retain the
`count > 0` condition. P3 applies its independent completion assumption only to
executed bodies. Source protocol records and modeled loop completion remain
separate report fields; P2 is not changed by this P3 rule.

## Current stage coverage and next probes

P2 interprets ordinary full-CTA synchronization and selected non-bulk cp.async
queue and named-barrier patterns through `pipeline_protocols.py`, including
local and cross-round requirements. P3 does not require a whole-loop protocol
transfer: it assumes completion of all executed body operations at loop exit.
P3-B independently models local ordinary rendezvous and implicit copy completion;
unmatched explicit queue operations and other mechanisms inside loop-free
segments remain local diagnostics.
Neither historical implementations nor P2 solvers are automatically reused.

Before accepting a transfer rule, use small native IR/lowering probes for:

1. Q1 same-sequence full wait and S4 wait after a serial loop.
2. Q1 two commits followed by wait(1), then wait(0); retain first observation.
3. WGMMA internal wait 0, positive wait limit and omitted internal wait.
4. TMA load with addressed barrier/expected bytes and explicit matching wait.
5. TMA store read-only versus full wait, including compiler-inserted read-wait.
6. cp.async mbarrier association with initialization/arrival accounting.
7. Negative controls: a different queue/slot/issuer and fence or CTA sync alone.

Native probes establish selected lowering and protocol interpretation; they do
not by themselves prove hardware timing or full catalog coverage. Follow them
with the frozen P3 scan. Report observed occurrences, adopted rules and remaining
pending protocols; do not hotfix after scanning or reject every kernel merely
because an unrelated mechanism remains unsupported.

## Source anchors

Paths below are relative to the inspected TileLang root. Line numbers are for
that content, not a moving upstream branch.

| File | Checked locations | SHA-256 |
| --- | --- | --- |
| `tilelang/language/builtin.py` | TMA store wait 371-387; barrier/warpgroup APIs 458-571; named barrier 964-1001; cp.async mbarrier 1268+ | `ca6ab292c4bd3151129425e767e77fe855f308e447d23f4e0d1c5904cd8f92b7` |
| `src/cuda/op/copy.cc` | TMA store/load paths 2030-2105 | `0c528350d7222e89b6c1757f713f4fcfb194450af7607db4f22f401e9c4a9f88` |
| `tilelang/cuda/intrinsics/macro/wgmma_macro_generator.py` | Implicit commit/wait 282-357 | `82b233901d70cb342dfe09eb98ca9045e304efcdb253e4b47869257acd8d83c5` |
| `src/tl_templates/cuda/intrin.h` | Warpgroup/CUTE delegation 62-78 | `88a8b7ec73c833f94bde974932a515b715138ed155c9702b2d2cb3c02b1203ec` |
| `src/tl_templates/cuda/barrier.h` | cp.async association 150-163; proxy fence and bulk groups 165-183 | `ec5df8a0cb627fdd169256e11bc0b7429d70f97d0859b8f6e11a0b5a6a54bf09` |
| `src/cuda/codegen/codegen_cuda.cc` | cp.async groups 2414-2421; barrier association 2483-2485; bulk/WGMMA calls 2667-2692 | `6ab01b478bf8d10fa6e30f0745d76a000c07998a2b33f7174cd257a1b1ad3f4e` |

Builtin docstrings can be abbreviated or misleading: the WGMMA wait parameter
is described there as an ID, while the generated CUTE wait uses a group limit.
The proxy-fence docstring must likewise not be read as a transaction-completion
guarantee. Follow the actual generated intrinsic and PTX semantics.
