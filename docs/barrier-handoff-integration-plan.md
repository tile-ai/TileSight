# Barrier-Centred Pipeline Handoff

Status: proposed; independent plan review required before implementation.
Baseline: `4f49504` (`refactor/tile-dependency-rebuild-20261019`).

## Scope and decision

The adapter consumes middle IR and emits TileSight Program for `analyze()`.
This change unifies explicit WS barrier handoffs; it does not change occupancy,
timing calibration, the tile vocabulary, or the backend entry point.

In the frozen GEMM and GQA examples, shared-buffer reuse is already controlled
by ready/full and free/empty barriers. Buffer slots identify addresses and
versions, not a second independent scheduling protocol. Derive the resulting
reuse dependencies from barrier generations rather than adding a separate
guessed ring-capacity constraint.

Keep ordinary data dependencies. Keep WGMMA commit/wait queues as queues:
their completion events can precede a barrier arrival, but a queue commit is
not itself an mbarrier arrival. Named barriers share the handoff representation,
but retain their distinct arrive and arrive-and-wait semantics.

## Existing inputs, not a new parser

Use the shared `source_input` recursive tree and original product identities.
Reuse participant domains, slot selection, symbolic stream ordinals, memory
and named-generation associations, transaction-source associations and queue
completion results under `semantics/dependencies/`.

Do not copy these analyses into another barrier parser. In particular, reuse
the identities and coordinate relations already carried by `SyncEventFamily`,
`SyncGenerationAssignment`, `TransactionSourceAssociation` and queue witnesses.
If an existing helper imposes an unnecessary protocol-wide admission condition,
review that condition separately; do not introduce a second implementation to
work around it.

## Neutral handoff contract

One logical flip has identity:

    barrier declaration identity + element slot + epoch + logical generation

The epoch preserves enclosing launch/loop context. Generation remains symbolic
in source iteration coordinates; hardware parity is a projection of generation,
not its unique identity. Object identities must not be replaced by printed names.

A handoff records:

- the barrier key and applicable source domain;
- arrival contributions, with the correct participant weight;
- transaction expectations and completion contributions, in bytes;
- source endpoint references and their issue/completion meaning;
- waits associated with this generation, including initial-state satisfaction;
- local uninterpreted facts and source provenance.

Arrival counts and transaction bytes are separate accounts. Arrival weight is
not multiplied by thread count again. One original TMA transaction referenced
from multiple participant cells is counted once in its whole-source domain.
Deduplicate repeated evidence for the same original effect. An explicit
expectation in the source is an additional operation, not automatically an
alias of a copy's implicit expectation. Only established lowering provenance
can identify two records as the same expectation.

A flip is a zero-work conjunction event: all required arrival contributions
and transaction completions precede it. It does not add compute, bytes or
latency. Its wait successors become eligible after completion. A wait does not
consume a token and several consumers may observe the same completed generation.
An arrive-and-wait contributes as well as waits.

The initial barrier state and pre-loop contributions are explicit input.
An initially satisfied free wait has no fictitious prior tile producer.
Finite startup/drain operations retain their actual source-to-loop mappings.

## Interpretation and projection

1. Collect per-actor ordered events from the recursive structure. Do not impose
   a global actor execution order.
2. Associate arrival, transaction and wait occurrences with a barrier slot and
   generation using the existing symbolic coordinate machinery.
3. Assemble handoffs. Count closure is local bookkeeping, not kernel validation
   or a new whole-kernel refusal guard. Preserve unresolved domains explicitly;
   do not label an unresolved handoff complete or invent missing contributions.
4. Connect operation issue/completion endpoints to arrivals and transaction
   completion, then connect each satisfied wait to its actual following work.
   Reuse queue completion for `wait_wgmma(n)` before an arrival.
5. Project through original source/product identity and actual Builder sites.
   Keep a neutral flip in the analysis records. Prefer eliminating its
   zero-time conjunction into predecessor-to-successor edges if the public
   Program API does not provide a suitable zero-work event. Do not add fake
   tile work or bypass Program with an adapter-owned PeriodicDAG.
6. Emit each actual relation once. Structural/officially inferred dependencies
   may already consume a relation; record that consumption rather than adding
   an independent buffer-capacity constraint.

An arrival after async issue orders the issue, not necessarily completion.
For GQA, named-barrier alternation must preserve this distinction. Ready TMA
handoffs instead include the copy completion obligation. Free handoffs depend
on the queue completion observed before their arrival.

## Frozen-example expectations

### GEMM

For S stages, ready/full joins A(k) and B(k) completion before MMA(k).
Free/empty joins MMA(k) completion before A(k+S) and B(k+S) issue.
The first S writes use initial free state. Both buffers share one barrier
generation; do not allocate one independent generation per copy.

### GQA

K and V have independent slot arrays. Producer arrivals have weight 32.
Free barriers require both consumer warpgroups, with combined weight 256.
Neither consumer can independently release a slot for overwrite.

QK completion observed by `wait_wgmma(1)` releases K; PV completion observed
by `wait_wgmma(0)` releases V. Keep the overlap between PV and softmax.
Q's one-shot ready barrier and the named barriers alternating consumer issue
are separate handoffs. Handle the prologue, body and final PV in the existing
canonical source coordinates, without assuming identical source loop counters.

## Bounded implementation and retirement

Each step has independent plan/code review and a separate commit.

1. Add the minimal neutral handoff contract and pure projection/accounting
   tests. Prove that a zero-work flip can be eliminated without changing
   endpoint meaning, generation distance or multiple-contributor semantics.
2. Feed existing memory-generation and transaction associations into that
   contract. Integrate GEMM full/empty with actual Program consumption.
3. Integrate GQA multi-consumer K/V and Q handoffs, then named handoffs with
   issue-order semantics. Reuse the existing queue and peeled-loop mappings.
4. Retire migrated production consumers, update reports, and run the combined
   four-example acceptance. Do not retain competing old/new production
   implementations or silently fall back to old rules for a migrated handoff.

Retirement inventory:

| Existing consumer | Replacement |
| --- | --- |
| `tma_completion_ready_group`, `matched_ready_buffer_flow` | transaction completion to ready-generation wait |
| `matched_free_slot_lifetime`, `free_arrival_issue_frontier` | observed consumer completion to free-generation wait |
| ring initial-free special handling | explicit initial wait satisfaction |
| `normalized_named_barrier_hint`, `named_finite_boundary_closure` | named-generation handoff with finite source coordinates |

Retire helpers only when no other supported path still uses them. This change
does not claim to retire `_ssa`, `_mark_carried`, ordinary data transfer, or
compiler operand-fence handling; any relationship with these consumers must
be accounted for during integration, not erased by assumption.

## Acceptance

- Distinct barrier objects with equal names remain distinct; independent slots,
  epochs and generations never merge.
- Two copies feeding one ready barrier and two consumers feeding one free
  barrier preserve all contributors without duplicated work.
- Initial free waits, pre-loop priming, parity reuse, partial final iterations
  and repeated non-consuming waits are represented explicitly.
- Issue-order named handoffs do not become completion-order handoffs.
- QK/PV waits release the correct buffer generation; no blanket whole-iteration
  completion requirement is introduced.
- Missing/unknown semantics remain local diagnostics, including in reports.
  No new generic evidence/validity rejection is added.
- Actual Program/analyze integration, not just a sidecar, consumes the
  relations; old consumers cannot mask missing new wiring.
- GEMM, GQA, GELU and Sum all produce model reports. Work and access accounting
  remain unchanged; pipeline relations, startup/drain and expected overlap are
  checked. Whole-kernel latency is recorded, not fitted to measurements.
- No occupancy/residency, calibration, runtime collection or NCU changes.

## Checkpoint

The preceding ordinary Sequence wiring is already committed as `4f49504`.
Unrelated legacy experiments in the main working tree are not part of this
plan. Implement on a clean snapshot/worktree of that commit so review and tests
cannot accidentally consume those experiments.

### Stage 1 projection boundary

The first implementation is a small contraction helper, not a new barrier
resolver. Its inputs are already resolved incoming and outgoing endpoint legs
on one canonical iteration axis, with the original handoff's applicability
retained. All required predecessors connect to all wait successors; distances
are summed only in that shared coordinate system. Preserve `start` versus
`done` exactly. Do not infer arrival weights, bytes, generations or coordinates
from endpoint names.

The helper produces scoped candidate relations with their applicability, not
unconditionally executable periodic edges. The integration layer must consume
finite/conditional applicability correctly before installing any such relation
into Program. A missing coordinate mapping or unresolved contributor remains a
local diagnostic; no arbitrary relation is emitted. An empty predecessor set
is a source seed only when initial-state satisfaction is explicit.

Tests cover all-predecessor/all-successor contraction, independent barriers and
slots, issue/completion preservation, shared canonical axes, finite/conditional
applicability retention, explicit initial satisfaction, unresolved contributors,
and no mutation of upstream associations. Arrival and byte accounting itself
remains in the existing source interpretation until Stage 2.
