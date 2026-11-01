# WS protocol state and generation analysis

Status: implemented, independently code-reviewed and validated on the targeted
WS suite (2026-10-30). Remaining protocol patterns are listed below.

## Purpose and boundary

Replace the WS P2 barrier solver with a small, inspectable protocol pipeline.
P1 remains the sole semantic input. Workload ownership, ordinary P2 and P3
interfaces retain their current responsibilities. Historical sync-stream code
is a design reference and counterexample source, not an executable dependency.

The previous implementation forms a scope-wide union of contributing thread
cells and compares its weight with the threshold before constructing event
ordinals. It also omits collected actions from reports when generation matching
fails. The replacement must retain the inventory and counters even when a
particular barrier generation cannot be resolved.

## Data flow

1. **Normalize effects.** Consume prepared protocol inputs and P2 thread events.
   Record barrier storage/element or named identity, declaration lifetime,
   threshold, event domain, contribution weight, completion obligation and
   start/done semantics. Preserve unresolved effects with their input reference
   and reason. A transaction and its elected software arrival are separate
   effects; commit-group boundaries are not barrier-arrival credits.
2. **Build source-local streams.** For each barrier and physical participant
   cell, construct ordered arrival and wait cursors from existing finite
   occurrence families. Include incoming one-time events in the cursor offset.
   Source order applies within a strand, not between different role streams.
   Loop coordinates remain symbolic; this is not a global timing simulation.
3. **Resolve generations.** Associate stream positions with barrier generations
   and wait phases, retaining unresolved groups locally. The generation result
   explicitly records participating streams, credits per generation, domain and
   requirements. Stream construction must not depend on count alignment.
4. **Project dependencies.** Emit contribution/completion-to-flip and flip-to-wait
   relations. Check coverage on the requested generation domain. Zero-work flips
   and external work references do not introduce additional operation cost.

## Contracts and files

Replace `ws_dependency/protocols.py` with `ws_dependency/barriers/`:

| File | Responsibility |
|---|---|
| `contracts.py` | Effect, stream and generation result records |
| `normalize.py` | P1 protocol facts to effects and local requirements |
| `streams.py` | Per-strand occurrence ordinals and finite prefix offsets |
| `generations.py` | Generation grouping and phase association |
| `projection.py` | Event relations and contribution coverage |
| `__init__.py` | Ordered orchestration, one public solver |

Move the small scalar-operand lookup and mapped-relation constructor into
`protocol_values.py`; memory, cp.async and WGMMA consumers use these value
helpers, not the barrier parser. `analysis.py` invokes the new barrier solver
once. `reporting.py` exports the normalized effects, ranked streams, generation
plans and requirements separately from the existing projected actions/edges.

An effect retains its P1 operation reference and P2 event identity. A stream
retains the physical cell, channel and symbolic ordinal for every occurrence.
A generation plan retains the original barrier identity, threshold, stream
references, batch size and local status. Role identity never creates a separate
physical barrier. No alternate legacy execution path is retained.

## First implementation rules

The first implementation supports the already validated GEMM/GQA fixed-strand
protocols, incoming one-time contributions, phase offsets and WGMMA/cp.async
completion attachment. All source-local ranks are built before selecting a
generation rule.

- For one arrival per strand per generation, the sum of fixed strand weights
  must match the threshold. This is an explicit supported generation pattern,
  not a scope admission test. Other groups keep their inventory and counters.
- Add repeated contribution batching for a single participating thread: if
  threshold is `C`, arrival ordinal `r` belongs to generation `r // C`.
  The physical participant cell must contain exactly one thread, every arrival
  must belong to that same thread, and each arrival must contribute one credit.
  An elected TMA weight of one over a multi-thread domain does not qualify.
  Decompose affine occurrence families into residue families as necessary;
  retain original operation coordinates and require all `C` credits for a wait.
  Validate each pre-batch strand's raw ordinals as a unique dense interval
  `[0, N_s)` using finite progression intersections. Empty/negative domains,
  duplicates and holes are not filled by a min/max approximation. Complete
  generations occupy `[0, min floor(N_s/C))`. Clip generation and source maps
  using the same index progression. Keep each remaining arrival/transaction
  map as `pending_effects`, with no closed-flip relation for that tail.
  An unawaited incomplete tail is protocol state, not an analysis diagnostic
  or a kernel error. A wait (including named arrive-wait) into the incomplete
  domain still reports missing contributions. An empty complete domain creates
  no flip, but independently satisfied initial-phase waits remain recorded.
  Multi-strand repeated/unequal contributions are recorded as a pending pattern
  rather than extrapolated from this one-thread rule.
- A transaction obligation must have an identified arrival-generation anchor;
  never infer the generation from a source-list position in another role.
- A partially normalized TMA effect retains its transaction intent and missing
  arrival rule in the inventory. It does not silently become a solved obligation.
  An unresolved effect that may change a known barrier/slot's state is attached
  to that generation plan's requirements. Known arrivals reaching the threshold
  do not permit a closed flip while that group's additional effects are unknown.
  An unresolved slot is conservatively associated with all slots of its known
  storage; unrelated barrier objects remain independently analyzable.
- Naming or count changes do not authorize initialization/reset. Multiple
  initialization lifetimes, overlapping strand domains or ambiguous grouping
  remain explicit generation requirements.
- Reuse with more potential credits than one threshold is reported as
  `barrier_generation_partition_pending`, with stream information. In the RoPE
  example, an incoming full-CTA `sync(3, 128)` and later consumer use of ID 3
  do not prove independent fixed cohorts. Do not partition by actor or invent a
  source-global order. No new whole-entry-completion assumption is introduced.

Per-thread repeated batching is deliberately a narrow extension with an exact
counter interpretation. General asynchronous cohort arbitration, nested role
round mapping, FP8 external calls, TMA variant expansion and symbolic data-region
analysis remain separate follow-ups; the new report must make their boundaries
visible without rejecting other resolved barrier groups.

## Retirement and validation

After design review, implement the new package and replace the orchestrator
binding. Remove the old `protocols.py` solver and update imports/tests. Remove
its scope-wide pre-rank count gate; do not wrap it as a fallback. Existing
protocol selection rules may be carried into normalization with their exact
limitations, rather than expanded during this restructuring.

Acceptance requires:

1. Focused counterexamples: entrance offset; repeated contributions from one
   thread; partial tail; incompatible phases; unknown TMA effect retained;
   oversubscribed named reuse retains one physical identity and an explicit
   unresolved generation plan; an elected arrival is not a single-thread stream;
   unresolved transaction/arrival effects cannot be dropped from an otherwise
   count-satisfied group; unawaited unequal strand tails preserve the complete
   prefix and source-coordinate clipping; incomplete single-thread batches
   retain pending effects and initial-phase satisfaction.
2. Existing WS protocol, series, ownership and finite-graph tests pass. Main
   GEMM/GQA pipeline edges and reuse distances remain valid. GELU/Sum retain
   their baseline estimates and workloads.
3. Targeted real cases: GEMM, Sliding Attention, Conv1D, RoPE decode, Shared Expert
   and Persistent GQA. Compare effect inventory, counters and projected relations,
   not only report status. Retained limitations are recorded, not hotfixed.
4. Independent code review before completion. No new full-catalog scan in this
   round; the completed 273-case scan under `ws-wiring-20261030-r1/full-scan` is
   the reference snapshot.

## Validation and remaining coverage

The native regression suite passed **273 tests**. Independent review covered
normalization, unknown effect binding, source-local counters, generation domains,
source-coordinate clipping, pending tails and initial-phase satisfaction.
The retired `protocols.py` is absent from both the local and native checkouts.

Main GEMM and GQA have complete P2 WS products with no local diagnostics and
6 and 11 flip nodes respectively. Their finite event graphs pass acyclicity and
reuse-distance checks. GQA's named barrier 1 closes generations `[0, 64)`;
the last arrival at source round 63 maps to generation 64 and remains a pending,
unawaited tail. It does not produce a false flip or invalidate the complete
prefix. GELU and Sum retain their workloads and latency estimates of
126.7032036458077 and 43.63539435386268 microseconds. Main GEMM/GQA end-to-end
latency remains pending downstream WS projection; P2 validation does not imply
completed Program integration.

Eight catalog WS cases completed the targeted run in 54.02 seconds:

| Case | P2 WS result | Remaining local requirement |
|---|---|---|
| `conv1d_kernel-explicit-f16` | Complete | None; all protocol relations match the previous complete result |
| `attention-sliding-f16-s8192` | Complete | None; all protocol relations match the previous complete result |
| `gemm-ws-f16-8192` | Complete | None; all protocol relations match the previous complete result |
| `attention-bwd-f16-s8192-h16-kv16` | Partial | TMA arrival lowering variant |
| `fp8-lightning-indexer` | Partial | TMA arrival lowering variant |
| `attention-decode-nosplit-rope-f16-k8192` | Partial | Named generation partition and unresolved execution/slot facts |
| `shared-expert-dense-down` | Partial at TMA baseline | Six generic-copy event partitions; barrier groups themselves close |
| `unmapped-gqa-ws-persistent-noncausal-8192` | Partial | Nested role-round mapping, thread/event partition, local address inversion and dependent protocol inputs |

The dedicated product audit verifies known event/stream identities, local
requirements, flip eligibility and mapped-relation endpoints for all eight.
The protocol wiring audit additionally verifies Conv1D's three deferred
128-thread arrivals and nonblocking issue, and Sliding Attention's external
Q transaction/arrival to the consumer's first wait. These checks inspect
semantic products rather than merely checking that report files exist.

Artifacts are under
`/data/home/ang.gao/development/ws-state-20261030-r1/`: `examples/`,
`targeted/`, and the source fingerprint in `targeted/run.json`. The generic scan
summary currently counts ordinary Pipeline scopes only: its `no_pipeline_scope`
label does not mean these cases lack WS. WS acceptance uses
`pipeline_analysis.ws_scopes`, as above. Updating the aggregate WS summary is a
separate reporting follow-up; no full-catalog scan was run in this round.

Reproduce the product audits with:

```sh
python -m tools.validate_ws_barrier_state --scan-dir <targeted> --baseline <previous-full-scan>
python -m tools.validate_ws_protocol_wiring --scan-dir <targeted>
```

## Continuous-region TMA arrival extension

Design independently reviewed on 2026-10-30. The current compiler's
`src/cuda/op/copy_analysis.cc:268` tests shared layout with
`StructuralEqual(existing, MakeLinearLayout(shape))` when selecting 1D bulk
copy. A global region can be contiguous while this comparison is false. This
occurs for Attention backward's lse/delta buffers and FP8 Lightning Indexer's
IndexK buffer. Generated CUDA confirms descriptor loads and elected
`arrive_and_expect_tx`; these are validation observations, not parser inputs.

`src/cuda/op/copy.cc:2068` honors `emit_arrive` on descriptor loads. Its 1D path
at line 2379 does not do so for explicit TMA. A 1D contiguous control kernel
confirms an expect-transaction operation without an implicit software arrival.
Consequently, accepting every `emit_arrive` annotation would be incorrect.

The existing capture observes `LayoutInference` during the same official
lowering and preserves shared-buffer layout facts. There is no second lowering,
device-operation matching or name-based association. Facts follow the data path:

```text
Capture.shared_layout_facts
  -> StructureResult.compiler_layout_facts
  -> selected StructureResult (including representative-CTA reselection)
  -> P1 protocol preparation, including incoming operations
  -> ProtocolInput.arrival_rule
  -> existing P2 contribution/generation solver
```

Only exact Buffer identity can bind a fact. Layout maps keyed by storage Var
are captured only if that Var identifies one Buffer view in the observed module.
Identical repeated annotations are deduplicated; conflicting layouts remain
unresolved. An absent layout is not treated as a linear layout. No new facts
alter structure, workload, participant selection or ordinary dependency parsing.

The new `descriptor_bulk_shared_layout_not_linear` rule means *structurally
unequal to the compiler's linear layout*, not physically noncontiguous. The
existing direction, cluster/gather/scatter and thread-election restrictions
remain. A matching layout therefore supplements the existing global-region
rule without broadening the barrier solver's generation patterns.

Implementation and independent code review are complete. The native suite passed
276 tests; four main examples retain their prior workload/latency results and
main GEMM/GQA P2 graph checks. Supplementary structure/branch tests passed after
updating the expected structure-report schema from 10 to 11. Identity, alias,
linear-layout, conflicting-fact and branch-propagation counterexamples are in
`tests/test_ws_tma_layout_facts.py`.

The eight-case WS rerun under `ws-tma-20261030-r1/targeted` completed in 58.83
seconds: **five complete P2 WS scopes, three partial**. Attention backward now
closes slots 2/3/6/7 for 64 generations each; FP8 Lightning Indexer closes slots
0/1 for eight generations each. Both have no local P2 diagnostics. The focused
audit checks one elected credit per generation, matching transaction/wait
counts, and source coordinate `k = 2 * generation + slot % 2`.

The three previously complete catalog protocol graphs remain unchanged.
RoPE decode, Shared Expert and Persistent GQA retain their other local gaps;
this change does not claim WS Program/latency completion. No full-catalog scan
was run. Native artifacts are under
`/data/home/ang.gao/development/ws-tma-20261030-r1/`: `examples/`, `targeted/`,
`barrier-state-audit.json`, `protocol-wiring-audit.json` and
`tma-arrival-audit.txt`. `targeted/run.json` records the frozen parser source.

## Ordinary tile-copy completion sets

The Shared Expert follow-up separates participant issue identities from tile
completion. An ordinary copy with internally closed completion owns one source
operation and one declared access set. Its participant events retain independent
issue order. A logical ALL-of completion set, expanded directly into dependency
edges, publishes the tile write only after every participant event has completed.
It does not create a shared issue timestamp, duplicate work, or treat a single
participant's completion as completion of the whole tile.

The memory frontier visits the source copy once and updates its version only
after registering the entire set. With no lane-to-element projection, overlapping
role-local tile accesses use all producer completions and record
`tile_copy_access_all_participants_assumed`. Disjoint issue paths remain disjoint;
cross-role handoffs remain the responsibility of the addressed barrier solver.
Explicit asynchronous copy annotations are excluded from this closed-copy rule.
For ordinary copies lowered to TMA stores, TileLang's non-explicit path includes
`store_wait(0)` (`src/cuda/op/copy.cc:2033,2369`). Dependency partitioning does not
allocate tile bytes or timing across participant events.

Validation requires all-of data edges, absence of sibling-copy WAW edges,
absence of artificial cross-participant issue paths, unique source work ownership,
and real Shared Expert protocol checks. This plan was independently reviewed
before implementation. Validation results are recorded after the targeted run.

## Persistent role-loop follow-up

The persistent noncausal GQA input contains three role-local rectangular nests
(`w:8`, `n_idx:64`), not one already prepared flat round axis. P2 currently rejects
nested endpoints before protocol pairing. Removing that check alone is invalid:
occurrence evaluation, memory, finite boundary selection and issue closure all
consume a single coordinate axis.

The next design must normalize role-local occurrences while retaining inverse
source-coordinate maps, outer-loop prefix/suffix events and continuous barrier
generations. P1 also reports unresolved `gi_*` slot/phase expressions after the
WS demanded-state expansion budget is reached. Those expressions must be supplied
by the upstream query path; P2 must not re-read source IR to guess them. The causal
variant requires a separate check of its outer-coordinate-dependent inner counts.
No existing nested-loop diagnostics are removed until these contracts are supplied.

### Shared Expert verification (2026-10-30)

The frozen native run `ws-copy-20261030-r1/targeted` completes Shared Expert P2
with zero diagnostics. Its six source copies each own an eight-event completion
set. Their source work identities remain unique and no copy shard emits a TMA
arrival. Barrier flips and protocol actions match the pre-copy baseline exactly:
90 normalized effects, 84 streams and six closed flips. Eleven conservative
memory assumptions remain visible. This is P2 verification, not end-to-end
latency acceptance. Related tests passed (284); the four example checks retained
their baseline statuses and GELU/Sum timings. An additional focused eight-test
run passed after the address-domain cache-key refinement. The reviewed regression
also narrows the read to the second shard's address to detect the old failure.

### Persistent counter evaluation experiment

A minimal source-derived probe succeeds for one 64-round private counter, but
fails when nested in an eight-round outer loop. Instrumentation records 34 queried
definitions and an active recursion depth of 32: this particular failure is the
recursive frontier limit, not exhaustion of the 4096-definition work budget.
The independently reviewed narrow repair evaluates prior historical definitions
in order for direct, unconditional arithmetic recurrences of the same exact cell.
It reuses the existing resolver memo and changes neither ordinary queries nor
runtime semantics. Conditional joins and cross-element recurrences remain on
the existing demand path. Validation covers symbolic/current coordinates,
nonzero minima and terminal constant overwrites before broader native use.

The real noncausal input remains partial after this foundation change. Its
`gi_q1/gi_q2` phase expressions reduce from eight-arm tables to `w % 2`.
For `gi_k*`, the demanded historical expression still contains nested CTA guards
such as `165 + Div(bx, 4) < 256` and repeated additions, exceeding the expression
budget. Conditional `gi_v*` updates still reach the recursive expansion limit.
The causal input additionally has outer-coordinate-dependent inner extents.
These are upstream query/coordinate issues, separate from P2's single-axis
occurrence contract. The minimal 8-by-64 test passing is not evidence that the
real persistent kernel has passed.

Historical implementation proposal (superseded by the WS persistent template
plan linked below):

1. Establish the representative CTA and historical-coordinate contract inside
   WS queries, and simplify conditional carried states without losing use-site
   or outer-loop identity. Keep genuinely input-dependent results unresolved.
2. Normalize role-local nested occurrence domains for P2, preserving outer
   prefix/suffix execution counts and inverse source-coordinate maps. Fixed
   rectangular and outer-dependent inner counts require separate validation.
3. Feed the normalized occurrences to the existing barrier-generation solver;
   verify contribution totals, phases, source round maps and entry/drain events
   for both persistent GQA cases before claiming P2 completion.

The dependency solver must continue consuming P1 products. Neither a higher
recursion limit nor removal of the nested-loop diagnostic supplies the missing
coordinate contract.

Final native revision `ws-persistent-20261030-r2` passed 46 focused tests after the
integer-width correction and both additional regression cases. The preceding
broader WS/structure/branch run passed 261 tests. All four example baseline checks
passed with unchanged statuses; GEMM/GQA end-to-end WS projection remains pending.
The final three-case targeted run finished in 75.65 seconds: Shared Expert P2 is
complete with zero diagnostics; noncausal and causal Persistent GQA remain partial
(75 and 118 diagnostic records respectively, not independent root-cause counts).
No full-repository scan was run. Code review passed; no commit or push was made
as part of this follow-up.

### Persistent task-template direction (2026-10-31)

The subsequent design separates task execution multiplicities from integer
barrier protocol state. See [WS persistent task templates](ws-persistent-template-plan.md).
The P1 candidate and finite task-domain checkpoints are implemented, independently
reviewed and natively verified. Both GQA variants retain their complete task
hierarchies and operation ownership; the causal fixture's mean inner count is
65/2, with its eight integer task counts retained. This is preparation for
normalization, not completion of Persistent GQA P2. Existing P1/P2 semantics
and primary example baseline results remain unchanged.
