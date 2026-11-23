# Experimental S6 dependency analysis

S6 consumes the information-first S1–S5 products. This milestone implements
ordinary forward dependency analysis and WS protocol/data graph construction;
it is not a complete replacement for the
legacy dependency pipeline or an input ready for backend scheduling.

## WS occurrence dependency graph

`WSInputs.graph_analysis` joins the barrier-generation, async-queue and access
frontier products with actor-local launch order, value/control dependencies,
wait release and finite section boundaries. It remains S6 evidence under
`DependencyPlan.preparations`; it is not a second assembly entry and does not
remove `ws_deferred` before common Region projection is complete.

Each domain references a source event, its original role loop and a compact
`first/step/count` occurrence range. A relation records both endpoint domains,
start/done phases, paired source/target coordinates, reasons, proof references
and any conservative assumptions. A once-only endpoint may broadcast across
many periodic occurrences. Source coordinates are not replaced by a guessed
shared loop axis. Domain validation checks endpoint identity, paired counts and
coordinate containment, not numerical address precision.

Independent scalar predicates, address expressions and local-memory operations
have separate graph execution views when their issuers belong to disjoint
actor cells. Their source operation and work-profile references are unchanged.
This prevents a common branch predicate from inadvertently joining the end of
one role to the start of another. Collective, protocol and shared-memory
operations are not split by this rule; no GEMM work is divided or duplicated.

Within one actor, section issue order preserves launch order without claiming
async completion. Memory frontier composition separately emits complete
constraints for possibly touching effects across sections, recording the
`cross_section_access_hull` assumption. It does not evaluate loop-exit values.
Unknown data activation retains a possible instruction and the reason for that
approximation. Exact activation/arithmetic proofs remain necessary for counting
barrier contributions and solving async queue domains.

Directed validation includes the five local examples plus Attention backward,
Sliding Attention and FP8 Lightning Indexer. The source-operation/context/work
audits and ordinary GELU/Sum products are unchanged. The six WS graphs have
valid endpoint coordinates and are acyclic under an independent finite test
expansion; production construction does not expand main-loop events. The
frontend suite passes 495 tests, including independent public-predicate views,
finite prefix/loop/suffix memory, bounded graph size and malformed coordinates.

Specific data witnesses are checked, not just report production:

- GEMM and pipelined GEMM: each input has 128 same-round TMA-to-GEMM RAW
  occurrences and 125 distance-three GEMM-to-TMA buffer-reuse WAR occurrences.
- GQA: K has 126 steady RAW occurrences plus two prefix occurrences. V has
  126 source-coordinate-distance-one RAW occurrences plus two drain occurrences.
  K/V reuse records retain their different coordinate maps and finite endpoints.

Named barriers use a separate input adapter and compact generation ranks. Each
disjoint contributor strand supplies its exact number of participating threads;
the sum must match the barrier threshold. Both `bar.arrive` and the arrival part
of `bar.sync` contribute. Prefix, body and suffix share generation ranks, while
unmatched tail arrivals remain explicit exit state. Unknown activation, partial
warps, overlapping contributors, changing thresholds and incomplete waited
generations retain specific requirements.

A blocking sync has two graph domains referencing the same source operation:
arrival and release. The internal arrival domain owns no workload. Incoming
issue/value/visibility constraints target arrival; matched generation credits
enable release; subsequent instructions wait for release. Two sync contributors
therefore do not acquire a false release-to-release cycle. Named-barrier and
mbarrier relations feed the same memory-handoff consumer, with the protocol
family recorded in each proof. Its tests verify both same-round reads and
next-round reuse through the loop tail/head; removing the cross-actor release
edge breaks the reuse proof.

The GQA example closes 64 generations of each named barrier using two 128-thread
contributors. Barrier 1 retains one 128-thread contribution for generation 64;
it is not merged into generation 0. Its named-barrier requirements are resolved.
Explicit GEMM's register operand fence is bound by storage, dtype and register
range. It preserves compiler register-use order with start constraints, owns no
new work and does not retire asynchronous groups. Invalid bindings remain local
requirements; queue waits remain the only source of async retirement evidence.

Remaining graph work is explicit: general cross-actor hazard coverage and common
periodic Region projection are not yet complete. FP8 Indexer retains unresolved
loop-domain requirements. Acyclicity and the targeted handoff proofs are necessary
but do not establish that every possible cross-actor access pair is covered.

## S6.4 invocation-domain partition

`WSInputs.projection_analysis` records the first projection step as internal S6
evidence. It cuts compact source occurrence domains into prefix, candidate core
and suffix. It does not create a schedulable Region or remove `ws_deferred`.
The source-unit intersection is a candidate only: equal numbers on two role
axes do not certify coordinate alignment or equivalent slot templates.

Each original relation is split by its paired ordinal ranges. Source and target
coordinates, start/done phases and the original relation reference survive the
cut. Once-to-many initialization and many-to-once drain edges retain their
constant endpoint and finite scope. Partition checks establish exact coverage
without duplicated or missing invocation pairs; they never turn a finite edge
into an every-round constraint. Source operations, work profiles, protocol
ledgers and the original graph are unchanged.

Finite events are placed relative to their actor's temporal section. Actors
without a temporal section do not need a fictitious main loop. Their finite
chains use existing graph dependencies to select a side; an independent finite
chain is placed in the serial prefix with an explicit placement basis. A chain
depending on both sides remains unclassified. Successive loops of one actor are
not treated as concurrent role axes and retain a component-partition requirement.

The common pipeline constraint validator now accepts signed integer distances,
as required by the S6 contract: distance is target round minus source round,
not a positive duration. Nonzero distances remain invalid in single-execution
segments. This does not manufacture negative edges or alter ordinary solving.

Tests cover paired residues, broadcasts, negative source-coordinate offsets,
skip-first-round regions, finite-only actors, incompatible successive sections
and constant-size partitioning of a trillion-round domain. The frontend suite
passes 501 tests. Template equivalence, common-coordinate proof and final Region
export remain separate work; S7 must not consume this preparation record.

An expanded audit covers all WS cases identified in the frozen dual-catalog S6
inventory, plus the five local examples: 53 attempted cases (28 baseline,
20 v0.1.0, five examples) complete; five existing scalability deferrals remain
separately listed. This is a WS-focused frontend audit, not a full-catalog or
latency scan. Its 51 WS graphs pass finite endpoint/acyclicity and partition
conservation checks. Neither check proves dependency completeness.

Five cases retain multiple-section projection requirements: baseline DeltaNet
native, GLA native and FP8 Lightning Indexer, plus v0.1.0 DeltaNet and FP8
Lightning Indexer. DeltaNet/GLA have protocol-coupled eight-round role loops
followed by separate 128-round computation and eight-round output loops. These
later loops must not become additional concurrent WS main axes. FP8 also has
upstream unresolved main-loop domains; its surviving finite preprocessing loops
cannot substitute for the missing main domain.

Across the 51 WS cases, 33 have local requirements in at least one analyzed
product: protocol 28, queues zero, named barriers zero, memory nine, graph eight,
partition five (these sets overlap). These numbers exclude the universal
unfinished common Region export. Reports and the frozen code/input manifest are
kept outside the source tree. The remaining work is not justified as complete
merely because every scan worker or every finite graph audit succeeds.

### Protocol-coupled carrier-loop selection

`ws/selection.py` now records `WSInputs.loop_selection` before protocol-domain
normalization. It groups contributor/waiter loops by mbarrier storage and
possible slot-range overlap, or by named-barrier identity, across physical
participant domains. Known disjoint slot ranges exclude coupling. The two
roles' slot expressions are not compared at a falsely shared round: opposite
slots in one round may match in later rounds. Candidate coupling never supplies
a generation release, threshold proof, scheduling edge or cost.

Selection retains every source loop stack and distinguishes coupled carrier
groups, auxiliary top-level serial loops and protocol loops without a resolved
peer. Missing bounds do not disqualify a protocol-bearing main-loop candidate.
Multiple independent components and multiple selected sections on one actor
remain explicit rather than being merged merely because they share a scope.

Projection consumes these candidates instead of treating every loop surviving
graph preparation as a WS main loop. Auxiliary loops keep their complete source
axis, domain references and source structure as serial prefix/suffix sections;
their rounds do not affect the core intersection. DeltaNet/GLA's later compute
and output loops therefore remain separate, without flattening their bodies or
rebinding workload.

Focused verification covers both catalogs' DeltaNet and FP8 Indexer, baseline
GLA and all five examples. Baseline DeltaNet/GLA have exact eight-round carrier
loops; v0.1.0 DeltaNet has exact two-round carrier loops. Their middle-IR extents
are integer literals, not the ordinary while two-round model. Both FP8 cases
now retain the actual unresolved main axes rather than substituting their
four-round preprocessing loops. The 508-test frontend suite passes, and the
focused source/context/work, protocol/queue/memory and graph comparisons retain
the prior results. Final periodic template projection and Region export are
still unfinished.

The follow-up 53-case WS-focused scan completes with the same five explicit
deferrals. Comparison of all 53 cases finds unchanged source facts, work
profiles, ordinary plans, protocol/queue/memory products and dependency graph
relations. Only the intended projection membership/diagnostics change: three
DeltaNet/GLA cases gain their candidate core; both FP8 Indexer cases retain
their actual unresolved main domains. Sliding Varlen also now reports two
unresolved main axes that the previous graph-only inventory omitted. This is
an existing domain limitation exposed at its projection consumer, not an
invented replacement loop. All 51 WS graphs retain valid paired endpoints,
partition conservation and finite-audit acyclicity.

## Stages and ownership

| Stage | Reads | Produces | Must not do |
|---|---|---|---|
| Region selection | Node.kind/children/selected_edge/ws_scope, loop annotations; context axes | Explicit-Pipelined-first candidates, otherwise innermost temporal serial; enclosing tree | Select logical/physical axes as temporal loops, expand the main loop |
| Event preparation | Operation identity/semantics/operands, operand.address, execution_context_ref, participants; effective guards | Events and accesses with source IDs and work profile references | Change source operations, infer workload or split GEMM by actor |
| Within-round analysis | Ordered event stream, access regions, lexical definition alternatives, guard producers | Launch, complete, RAW/WAR/WAW, supported synchronization constraints; memory/value boundary | Treat opposite thread predicates as global mutual exclusion, require numeric work |
| Loop closure | Within-round outgoing access frontier; symbolic loop axis/domain | Distance-labelled constraints, with explicit proof/budget limitations | Expand main-loop events, reselect branches or average work |
| Structure product | Child regions and enclosing source nodes | Region references and outer tree, completion boundaries | Pretend retained branches are sequential, invoke Program/analyze |

`facts.py` reads the new contracts. `solve.py` owns the within-round state;
`recurrence.py` owns loop closure. The legacy parser entry points are never called.
`regions.py` adapts frozen addresses to the existing pure mathematical region
tools (coordinate expressions, images, intersection/subtraction and distance
families). It does not use legacy source projection or dependency state. The
S6-owned `memory_closure.py` consumes the new regional frontiers.
The reference algorithms are the legacy `pipeline_state`, `pipeline_relations`,
`pipeline_recurrence` and `pipeline_selection` modules: forward frontiers, finite
edge deduplication, explicit event endpoints and Pipelined priority.

## Invariants

- `Operation`, `ExecutionContext`, work profiles and source identity are immutable
  across S6. A dependency event references them rather than rebinding them.
- Different allocated storage objects are disjoint; different input pointers
  without a no-alias fact remain possibly aliased.
- A read loses its input requirement only if a preceding write with established activation
  covers that read and its participants. Overlapping writes alone do not suffice.
- A frontier entry is killed only by a proved covering write with sufficient
  participation. Unknown addresses add documented conservative edges.
- Scalar and execution-condition producer completion precedes consumers. Source
  guards removed by representative selection are not reinstated.
- Shared CTA synchronization is recognized by its parameters and participation;
  it does not complete outstanding asynchronous operations.
- Main-loop coordinates remain symbolic. Finite evaluation of a small address
  expression is a proof technique, not event expansion or workload averaging.
- Completion exits retain every event (including its guard/participants). Neither
  launch order nor a conditional consumer silently removes a drain obligation.

## Explicit asynchronous completion contracts

`Event.completion_contract` records S6-owned protocol information derived from
frozen operations and operands; source operations and S5 work stay unchanged.
The ordinary and WS adapters use the same completion meanings:

| Operation | Completion meaning | Consumer |
| --- | --- | --- |
| Explicit WGMMA tile | Asynchronous, one implicit commit per tile call, no implicit wait | Actor-owned WGMMA group queue |
| WGMMA wait N | Complete all but the newest N committed groups | Same mechanism and established participant domain; complete 128-thread groups |
| Explicit TMA load | Asynchronous transaction on the supplied barrier object/slot | Barrier-generation solver; identity alone does not establish release |
| Explicit TMA store | Asynchronous store-group completion | Store-group solver, not an mbarrier load rule |
| Fixed register configuration / empty uniform-bases marker | Immediate control event, no tensor effect or work | Ordinary issue/value ordering |

Queue identity includes **mechanism and actor**. A cp.async wait cannot consume
a WGMMA group, including across regional boundaries. Periodic waits retain
distance-labelled constraints and finite-tail obligations. A single implicit
commit in each loop iteration can be summarized as an ordered run of N groups;
partial waits split that run by occurrence range. This does not expand the
main-loop operation graph or mistake N committed groups for one group.

TMA's bound input retains source/destination operands, resource storage and slot
expressions, annotation facts (including emit-arrive, phase and leader scope),
execution context, participants and guards. Transaction geometry comes from
the transfer operands, never averaged S5 cost. `tma_protocol_inputs` exports
these records from the region. Missing binding fields and unsolved generation
pairing have separate requirements. The WS generation solver consumes these inputs;
registering asynchronous completion must not imply that a transaction is done,
that an arrive threshold is satisfied, or that CTA synchronization drains it.

Vector addresses are sets of lane accesses. Native negative proofs may use a
bounded Ramp/Broadcast hull, with finite-width checks. They must test separation
of all lanes, not only equal-numbered lane pairs. Unsupported vector forms keep
possible overlap; they cannot be cast to scalar addresses or prevent another
known dimension from proving disjointness.

## WS consumption contract

The WS parser belongs to S6. S1-S5 remain the owners of structure, semantic
classification, context/value/address facts, scenario selection and work.
An upstream missing field is not permission to repeat that pass in S6.

| S6 consumer | Exact input members | Context from other records | S6-owned output / precision |
| --- | --- | --- | --- |
| Scope traversal | `Node.kind/children/selected_edge/ws_scope/operation_refs` | `Node.entry_context_ref/exit_context_ref` | Guarded source tree; recursively visits each selected child once, stops only at leaf statements; no loop expansion |
| Event preparation | `Operation.active/source_id/instance_id/semantics/operands` | `execution_context_ref` selects the authoritative `ExecutionContext`; `Operand.address` supplies storage/view/offset/extent | Common `Event` and separate read/write `Access` IDs; unknown address components remain unknown |
| Actor streams | `Operation.participants` | `frame/exact_points/full_cta_when_active`, membership/joint guards and activation remain distinct | Source-ordered event references per physical-domain key, never a global actor order; each event retains its own activation and guards |
| Loop inventory | Temporal node's `axis_id`, empty-domain flag | Matching `ExecutionContext.axes`: kind, lower, extent, step; event's enclosing-loop chain | All temporal loop levels with parent links; symbolic domains allowed; no choice of outermost loop merely because it is outermost |
| Protocol input binding | Event completion contract; semantic opcode; resource and value operands | Resource `storage_ref/view_ref/offsets`; phase/byte-count operand `resolved_value` and `expr_ref`; event context and guards | Typed submit/commit/wait/arrive/expect-tx records; symbolic slot/phase expressions allowed |
| Barrier initialization | `Node.attributes.barrier_initialization` on S1 blocks | Symbol identity joins `Storage.symbol_ref`, independent of printed buffer names | Per-storage, per-slot thresholds with source node; missing initialization does not erase input records |
| Incoming/outgoing protocol references | Active external operations on a referenced barrier object | Original node/context/operand references | External protocol candidates only; source traversal order alone does not prove publication or a matching generation |
| Work attachment | `Operation.work.profile_refs` | Referenced S5 profiles and their original contexts | References only; no numeric-work gate, averaging, GEMM dimension reconstruction or actor-based work split |

S1 `attributes.ws.role_node_refs` and static channel evidence are **hints**, not
an exhaustive inventory of executing statements. A later producer loop can
share an actor with an earlier initialization branch without appearing in
that list. Preparation traverses the complete WS scope and retains public
events exactly once. Containment/overlap between actor domains will be consumed
by protocol solving; it must not duplicate operation workload.

`dependency.ws.prepare` now exports typed `WSInputs` under S6's diagnostic
`DependencyPlan.preparations`. Reference/coverage audits check event inventory,
contexts and work references; they do not reject imprecise addresses or unknown
values. The status is explicitly `prepared_not_solved`; `ws_deferred` remains
until a real dependency result replaces it. These inputs are not accepted by
assembly as a second WS-specific interface.

The next S6 consumers, in order, are:

1. Select coupled role-loop groups from barrier relationships, then validate
   their ordinal coordinate maps. Preserve each source axis, lower bound and
   first/last-round predicate, including skip-round-zero cases.
2. Solve guarded protocol generations by storage + slot + epoch, recording
   contribution counts, transaction completion and wait releases separately.
   Initial contributions and external protocol inputs keep their identities;
   they are not folded into the first steady-state generation by source order.
3. Solve within-round and cross-round memory/value relations using established
   actor/protocol ordering. Its parser can differ from the ordinary adapter,
   but precision requirements and conservative policies are the same.
4. Export the same `Region/Event/Access/Constraint` and boundary contracts as
   the ordinary path. S7 receives solved regions, not `WSInputs`; main loops
   remain periodic and work profiles remain references.

Before proving a generation is released, the solver needs the relevant
threshold, slot/epoch relation and participant contributions. Before proving
two accesses disjoint, one sufficient storage/dimension proof is enough.
Before attaching work, only the existing profile identity is required. There
is no blanket requirement that all fields of an operation be numeric or exact.

### Input preparation validation

The frontend suite passes 440 tests. The WS contract tests cover source
immutability, separate read/write access references, symbolic slots, distinct
loop lower bounds, single ownership of public events, external contributions,
initialization thresholds, cp.async submit/commit/wait and named rendezvous.
Reference audits reject missing or duplicate placements, not unresolved protocol
parameters. A rendezvous record does not imply asynchronous completion.

Real example inspection retains 76 events and four temporal loops for manual
GEMM (two main loops plus two slot-selection loops), 62 events and two temporal
loops for compiler-generated WS GEMM, and 475 events and five temporal loops for
GQA. GQA retains the producer's zero-based loop, the consumers' nonzero starts
and empty tail domains. These are source inventories, not selected pipeline
bodies or an instruction count per runtime iteration. Public participant domains
may form additional streams; stream count is not a claim about the number of
independent roles. GELU and Sum retain the ordinary dependency results.

Preparation alone is not protocol closure or timing. The following incremental
solver consumes these inputs; the complete WS memory/queue graph and periodic
region output remain pending.

### Fixed-strand WS protocol solver

`dependency/ws/normalize.py` consumes resource address views, phase operands,
participant activation guards and each event's enclosing temporal axes. It
preserves the source context and resolves predicates at their defining context,
never under the predicate's own assumed truth. A candidate outer axis is admitted
only when bounded inner domains yield at most one occurrence per source round.
Small inner slot-selection loops are scalar proof domains, not extra pipeline
iterations. Unhandled domains retain specific requirements.

The normalizer produces finite arithmetic progressions of physical slot and
phase effects. A fresh Analyzer proves each residue over its entire ordinal
range. It does not extrapolate from sampled iterations or clone source events.
Source integer widths, barrier view offsets and strides remain part of the
proof. The scalar proof budget is 256; it does not depend on the main loop's
iteration count. Constant bitwise calls are folded explicitly because the
pinned Analyzer can leave even `bitwise_xor(0, 1)` opaque.

`dependency/ws/ledger.py` groups those streams by storage and physical slot.
Within a channel it proves contiguous, nonduplicated arrival strands and sums
their credits **per generation** against the S1 threshold. Explicit thread
arrivals use the participant count; the registered tile TMA emit-arrive supplies
one elected-leader credit. Transactions are matched independently to the same
actor's arrival generations. A release requires both credit closure and every
associated transaction completion. Invalid counts or phases emit no release.

Each relation retains source/target event identities, source/target coordinate
progressions and the matched generation progression. Constant differences are
reported as distances; no distance is forced to one. Initial waits already
satisfied by phase zero initialization are separate boundary facts. Skipped
initial traversals require entry evidence; parity alone cannot recover a lost
generation. Prefix/suffix and external protocol effects retain explicit finite
coordinates; unresolved effects are localized to their known slot when possible.

Only proved cross-actor releases establish coupled loop groups. This avoids
choosing a main loop by nesting depth or a kernel name. Protocol results are
stored in S6 preparation evidence; they are not a second S7 entry, a completed
memory graph, or a scheduled Pipeline. `ws_deferred` remains until that full
result is available. WGMMA/cp.async queues and named rendezvous still retain
their prepared inputs for the next WS solver stage.

Validation passes 451 frontend tests, including an enumerated reference check
of every relation in a 129-round ring, two disjoint contributing actors,
threshold/phase failures, source-overflow rejection and slot-local external
obligations. Increasing the ring from 128 to 8192 rounds retains a bounded
number of stream records and unchanged source-event identities.

Eight directed cases complete with no source-audit or contract errors and no
changes to S1-S5 products or ordinary S6 regions. Manual and compiler WS GEMM
each close six channels with distances 0 and 3. GQA closes four of eight channels
with distances 0, 1 and 2; four retain boundary-epoch requirements. Attention
backward and Sliding close their 16 and 12 interior channels, while respectively
two and one additional protocol activation requirements remain. FP8 Indexer
retains five loop-domain requirements. These are protocol results, not complete
WS dependency coverage, backend timing, or a new full-repository scan.

### Finite entry and drain protocol sequences

`boundaries.py` normalizes once-only protocol effects without inventing a loop
axis. `strands.py` orders each actor's prefix, periodic and suffix sections on
one generation sequence. Loop sections retain arithmetic progressions; neither
main-loop events nor their dependencies are expanded per iteration. Source
order is used within an actor, never as proof of order between WS roles.

The ledger matches waits against these generation sequences. A real prefix
wait and release can anchor a steady loop that skips round zero; a final drain
can consume the last producer generation. Relations with a once-only endpoint
have `distance=None`, explicit `once` coordinates and a boundary or external
location. They must not be lowered as invented periodic distance-zero edges.

External effects require a proved sequential position in the same enclosing
temporal invocation. Different thread arms or separate loop invocations cannot
be treated as an external prefix by lexical order. The exported `boundary_policy`
records the outer Sequence model: an external prefix completes before the WS
scope, and an external suffix runs after it completes. This is a modeling
assumption, not a hardware completion fact inferred from issue order. An internal
WS prefix retains actor/protocol ordering only; an outstanding asynchronous
transaction cannot establish an already-completed barrier phase.

Each closed channel exports `exit_state.next_generation`, phase and wait
frontiers, conditional on all its arrivals and transactions completing. A suffix
contribution can remain in that state without a following wait. An external
suffix cannot release a wait required to complete the preceding WS scope.

Directed GQA evidence now closes all eight periodic channels and one once-only
channel, with 112 compact relations and unchanged 475 source events. Its two
prefix K waits consume producer round zero; its two prefix K releases feed
producer round two. Both consumers' V drains consume producer round 63,
generation 31, and the V-free exit state advances to generation 32. Both GEMM
examples retain six closed channels, 72 relations and distances 0/3. These are
protocol witnesses, not a claim of complete WS memory/queue analysis or timing.

The frontend suite passes 459 tests. All eight directed cases complete without
source-audit or contract errors; S1-S5 node/operation/context/work products and
ordinary S6 regions, structure and asynchronous composition are unchanged.
Attention backward retains two activation requirements and Sliding retains one;
FP8 Indexer retains five loop-domain requirements. Their affected channels also
report incomplete effect inventories. No full-repository scan was run for this
incremental WS change.

### WS commit-group queues

`dependency/ws/domains.py` consumes prepared event placements, enclosing
axis bounds and each event's participant activation facts. It proves a fixed
action template using bounded scalar residue domains, including inner slot
selection. It does not choose a representative WS branch or clone main-loop
events. Multiple executions of one source action per round, nonuniform action
domains and unproved inner-loop order remain explicit queue requirements.

`dependency/ws/queues.py` consumes that template and the registered completion
contract. WGMMA tile calls contribute one implicit commit; explicit cp.async
commits group the recorded open submissions. Empty explicit commits still
advance the group rank. The two mechanisms have separate actor-owned histories.
Unsupported overlapping actor domains or incomplete warpgroups do not produce
completion relations.

Prefix, loop and suffix sections share compact local group ranks. At a wait,
the guaranteed completion frontier is the number of preceding commits minus
the retained depth, bounded below by the previous completed frontier. Increasing
wait depth never revokes an earlier completion. Each newly completed submission
contributes its own `done` constraint; the model does not assume that groups
finish in issue order. Commit ordering uses `start` constraints. Implicit waits
are part of the tile's completion and do not add same-occurrence self edges.

Queue results remain S6 preparation evidence in `WSInputs.queue_analysis`.
Each strand exports its event references, mechanism, group-rank progressions,
wait frontiers, relations and exit state. Relations use source/target coordinate
progressions; a once-only drain may have target step zero while consuming a
whole source range. Entry waits and pending/uncommitted exit groups are retained
for subsequent composition. Local analysis does not assume an empty incoming
queue, fabricate a commit, or use a cp.async wait to complete WGMMA work.

The rank solver is checked against 120 deterministic finite reference traces,
including changing wait depths and consecutive loop sections. Tests cover
8192-round loops, once-only drains, empty explicit groups, implicit-wait self
edges, disjoint actors, partial warpgroups and actual cp.async input contracts.
This stage does not yet provide the complete WS memory dependency graph or the
common solved Region output; `ws_deferred` remains until those are available.

Validation passes 472 frontend tests. Eight directed cases complete with no
source-audit or contract errors. S1-S5 products, ordinary S6 output and the
previous mbarrier analysis remain unchanged. Explicit WS GEMM retires all 128
local groups; GQA keeps two independent consumer queues, each retiring 128
groups, with QK bound to wait depth one and PV to the subsequent depth-zero wait.
Attention backward retires 640 local WGMMA groups. These queue checks do not
resolve its separate barrier activation requirements or FP8 loop-domain gaps.

### WS memory frontiers and proved handoffs

`dependency/ws/memory.py` constructs S6-only occurrence views for memory effects.
Each view refers to the existing source event and carries a main-axis domain,
finite inner bindings and explicit assumptions. It does not modify operation
identity, S3 participant facts or S5 work profiles. The source main loop is never
expanded. Unresolved data activation may retain a possible operation; this
assumption cannot supply a protocol count or erase a definitely reaching write.

Within each temporal section, the parser maintains read/write regional
frontiers and uses the common address algebra for RAW/WAR/WAW and positive-round
closure. Unknown geometry produces a possible-overlap relation when actor order
is established. It is not a blanket admission failure. Atomic read and write
effects retain separate access identities and see pre-operation state. Prefix
and suffix frontiers remain separate across an intervening loop; its effects
must be composed through the exported section boundaries later.

`dependency/ws/handoffs.py` lifts closed barrier releases to memory occurrences.
Synchronous effects before an actor's arrival, directly completed TMA effects,
and WGMMA effects completed by a preceding proved queue wait can supply a
release. The target wait orders following accesses in its participant domain.
Address comparison uses the resulting source/target coordinate mapping, so
opposite slots can remain disjoint even when a protocol relation exists.
Arrival credit and transaction completion can prove the same edge; the output
deduplicates that edge while retaining both proof references.

The memory evidence remains explicitly `partial`. Outstanding work includes
exhaustive cross-actor hazard coverage, composing section frontiers, value/issue
constraints and projection to the common solved Region. Unproved direction is
never filled from source traversal of different roles. These intermediate
products are not another S7 interface and do not retire `ws_deferred`.

Validation passes 480 frontend tests and eight directed cases, with unchanged
S1-S5 products, ordinary S6 output, mbarrier results and queue results. Both GEMM
examples have 128 same-round TMA-to-GEMM RAW occurrences per shared tile and
125 GEMM-to-TMA WAR occurrences at distance three. GQA's V input has 126 mapped
producer-to-next-consumer-round occurrences plus two finite drains. The ring
tests also exclude opposite slots, retain uncertain-address dependencies, and
check that a loop's writes cannot be bypassed by a prefix-to-suffix frontier.
FP8 Indexer has 13 memory-domain findings from its unresolved loop domains;
these are newly consumed obligations, not changes to its upstream facts.

## Explicit limitations of this milestone

Ordinary copy, zero-wait GEMM, fill and reduce have synchronous completion.
This follows TileLang 0.1.12 `language/copy_op.py` and `language/gemm_op.py`:
ordinary copy remains synchronous with TMA preference; ordinary GEMM inserts
its wait. Managed-loop placement alone does not invalidate this contract.
S1 retains annotations; explicit async flags and explicit TMA/WGMMA interfaces
retain their obligations. Layout/cache hints are not async flags.

Activation is read from S3 participants.activation, independently of membership.
Preserved literal-true source guards are not unresolved execution conditions.
Joint thread/loop predicates and unknown activation cannot authorize overwrites
or unconditional rendezvous. Guard provenance and control edges remain intact.

Shared/shared.dyn CTA rendezvous and count-matched named barriers are supported.
Named participation must consist of complete physical warps; hardware ID reuse
across different participant domains remains a generation requirement. Named
publication never escapes that barrier's participant domain. Blocking completion
is carried to the next iteration as well as later operations in this iteration.

Actor-owned cp.async submit/commit/wait queues, including the registered
tile async-copy implicit commit, match by history, not adjacency. Actor keys
use exact participant sets rather than source predicate identity. Overlapping
but unequal queue domains remain requirements. Contiguous loop-free prefix
operations share one region; this coalescing never crosses a temporal loop.
Wait completion propagates across
overlapping participant domains and into the next iteration. Unmatched incoming
queues, conditional queue mutation, and groups crossing region boundaries remain
requirements. CTA synchronization cannot complete an un-waited async copy.
For an ordinary periodic queue with q committed groups per iteration, group g
is discharged by a wait retaining l groups after c commits at distance
max(0, ceil((g+l-c)/q)), with source order checked for distance zero. The main
loop is not expanded. Incoming waits remain explicit boundary inputs. Outstanding
finite-tail occurrences retain source/done and a compact iteration-offset range
relative to the last executed iteration; completion of the last occurrence does
not stand in for earlier occurrences. Constraints outside the finite loop are
not emitted.
RNG's registered per-thread implicit state contributes completion dependencies;
unknown actor intersections remain requirements.

The guard/completion/rendezvous increment passed 317 frontend tests and independent
review. Directed coverage includes ArgMax/ArgMin, Prod, BMM, Group Conv1D,
DeltaNet Output, Cumsum/Cumprod, Varlen, GDN, CausalConv and the GELU/Sum examples.
Explicit async queue entry/cross-region state, TMA/WGMMA ledgers, grid/cluster
protocols and complex named generations are not declared supported by this increment.

The subsequent queue migration restored the baseline GDN recompute case to zero
S6 requirements, with copy completion-to-wait and wait-release constraints
checked explicitly; GELU and Sum remained clear. This is a confirmed migration
gap: its old full-path report had zero requirements and a latency result.
The v0.1.0 CausalConv case was already partial on the old path; its current S6
requirements must be compared individually rather than labelled all-new
regressions. BMM still reports the recurrence search budget limitation.
After this migration, 322 frontend tests passed. Independent review checked
queue distances, prefix grouping and finite-tail occurrence obligations.

WS, unlowered async/named protocols, inner temporal loops under an explicit
Pipeline, unknown loop extents and cross-actor conflicts without an established
order still produce requirements. These are coverage limitations, not permission
to pass an incomplete plan to the backend.

## Regional state and symbolic closure increment

An Access retains its source identity, event, original offsets/extents and an
optional S6-owned residual region. Splitting geometry does not split or modify
the source Operation or its workload. The state exposes incoming reads, first
writes, outgoing writes and outstanding reads. Multiple writes may collectively
cover a read; overwritten pieces alone are removed from prior state.

Exact continuous logical-element images and conservative thread/sparse bounds
are distinct. A bound can prove disjointness or containment by an actual dense
write, but cannot be promoted to a must-write region. Same-view coordinate
algebra requires a checked injective layout; overlapping strides and unresolved
view mappings retain unknown geometry. Finite-width expression proofs use the
actual induction range, including non-unit steps. Unsafe narrowing casts retain
their limitation rather than being erased.

Cross-round analysis obtains symbolic positive distance families and re-queries
residual regions after coverage. It does not search successive iterations up to
64. A read without a related writer terminates as `no_candidate` while keeping
its external input state. Every emitted recurrence records its finite ordinal
domain. The 4096-piece budget counts residual processing rather than loop trips;
unprocessed regions remain in the report on exhaustion. Uncertain positive
distances use the documented distance-one assumption only with established
ordering; that assumption does not establish a covering write.

The mathematical rules apply to ordinary and WS adapters without requiring a
shared parser. `OrderEvidence` represents an already-established done-to-start
relationship in a common ordinal frame, with a valid range and explicit shared
visibility. Regional geometry never invents this evidence. A protocol proof
limited to the first round cannot authorize a whole-cycle overwrite. Publication
also retains the barrier's destination participant range.

WS contract tests supply solved ready/free evidence for a three-slot producer /
consumer ring: same-round RAW and distance-three WAR are established; absent
protocol evidence cannot be replaced by actor visitation order or slot equality.
These tests do not imply that the new S6 WS protocol parser is implemented; WS
source regions remain explicitly deferred.

The increment passed 349 frontend tests, including partial/union coverage,
distance 128, multi-distance broad reads, sparse images, noninjective strides,
unsafe casts, participant-limited publication, finite domains and piece budgets.
Independent review identified and verified fixes to the stride, step and
publication preconditions.

A bounded negative-proof fallback handles frozen scaled-modulo expressions
outside the coordinate grammar. It compares address expressions for at most
16 iterations, without creating operation instances or dependency graphs.
This proof cannot establish coverage or actor order. Unsafe finite-width
expressions remain unresolved; interval endpoints are compared in checked
int64 arithmetic. Only shared enclosing temporal coordinates and, for local
storage, the same physical lane can cancel. Unknown scalar state, inner axes
and independent logical elements cannot be assumed invariant. Independent
review caught and verified fixes for integer wraparound and unproved scalar
invariance; regression tests retain both counterexamples.

The directed migration audit covers 59 suite/case pairs, not the full repository:
27 have no S6 findings, 24 retain requirements, and 8 explicitly defer WS.
The initial batch produced 58 reports; its missing v0.1.0 TopK report was
recovered by an isolated before/after run (168/163 seconds). Both versions
retain 137 requirements. The 13 removed TopK edges all carried a possible-
overlap assumption; the final constraint count changed from 1833 to 1822.
All 28 previously observed recurrence-distance-budget cases completed without
that finding, though other semantic requirements remain in some cases.

BMM retains the same 72 constraints and now has zero requirements. GDN's four
removed exact constraints remain implied by completion-event paths. GELU and
Sum remain clear. CausalConv initially gained three false cross-actor findings
because scaled modulo coordinates lost their disjointness proof; the final
fallback restores the pre-migration 19 requirements (including 12 cross-actor
findings), without weakening actor checks. The audit uses the frozen regional
implementation plus this targeted CausalConv correction; it is not a claim that
all 59 cases were rerun on the final safety-fix snapshot.

Remaining directed findings concern actor ordering/participation, unresolved
loop extents, nested regions, unlowered protocols/completion, and async state
crossing region boundaries. WS source parsing is still deferred. Detailed
per-case artifacts and before/after comparisons live outside the source tree.

## Participant ordering and S4 handoff

S6 consumes exact participant domains after S4 representative-round selection
and S3 rebinding. It does not independently select a round or freeze addresses.
Resolved temporal/thread predicates use that ordinary exact-domain path; they
are not intrinsically an uncertain-participation case.

For genuinely unresolved membership, `participation.py` makes ordering-only
decisions from the retained S3 candidate upper bound. A validated synchronization
event may order a conditional endpoint when its definite participant domain
contains the endpoint's possible issuers. Aliasing local accesses can only
belong to the same physical thread, so uncertain membership does not erase
their conditional order. These decisions retain explicit assumptions on edges.
They do not establish cross-actor shared-memory order, actual barrier arrivals,
queue ownership, workload counts or must-write coverage. Protocol admission
still checks its own activation and participants; the candidate bound never
repairs a missing named-barrier count. Cross-round relations use the same rules.

After the S4 handoff correction, 372 frontend tests pass. Independent review
verified fixed-axis inheritance across factored and nested choices, including
negative tests for contradictory rounds and positive tests for independent
inner axes. A frozen 14-case directed rerun (both TileOps catalogs and all four
examples) adds no upstream findings or contract errors. Cumsum/Cumprod each
drop from eight S6 requirements to zero, contiguous MoE scan from eleven to
zero, baseline TopK from 102 to 10, and v0.1.0 TopK from 137 to 15. CausalConv
drops from nineteen to eight. These totals include the ordering-only fallback
increment as well as S4 specialization; they are not attributed solely to S4.
BMM, GDN recompute, GELU and Sum remain clear. The two WS examples remain
explicitly deferred by S6, with their representative-selection policy unchanged.

The enclosing structure remains a dependency report, not the final S7 assembly.
No latency or legacy coverage-equivalence claim follows from report generation.
Tests must inspect edges, distances, input preservation and negative cases.

## Next increment: consumer-specific evidence

The implementation order is:

1. Give read and write effects distinct access IDs under one operation/event.
   Relate all effects against the incoming memory state, then update the state
   once. Same-event, same-round effects are internal; positive-distance self
   relations remain eligible. Diagnostics retain both access IDs and distance.
2. Preserve independently usable address fields. Extend coordinate parsing for
   bounded binary slot flips. Prove disjointness dimension by dimension before
   requiring a complete intersection/coverage image; use native expressions as
   a negative-proof fallback, with explicit coordinate identity and layout
   premises. Never turn failure to prove equality into inequality, or a negative
   proof into coverage or ordering.
3. Apply the same demand-specific discipline to public element matching and S5
   activation integration. A quantity failure must not poison activation.
   Publication indexing must scope failures to potentially relevant writers.
4. Correct ordinary S4 numerical-role classification from value semantics;
   transitive producer coordinates alone are not participant-selection proof.
   Preserve WS policy and unresolved genuinely mixed coordinate/data predicates.
5. Validate positive and negative contracts, then run the frozen directed cases
   from both catalogs and all four examples. Inspect remaining requirements,
   not just report completion. No backend timing claim follows from this work.

Loop-count approximation, while summaries, input noalias contracts and async
queue composition across regions remain separate following increments. This
change must neither invent any of those facts nor remove their requirements.

### Implemented evidence boundaries

| Consumer / conclusion | Required evidence | Unrelated uncertainty |
| --- | --- | --- |
| Access identity | Operation event, effect operand, read/write mode | Workload and coordinate precision do not change identity. |
| Nonintersection | Distinct allocation, or one separated dimension in a valid common coordinate frame | Other dimensions may remain unresolved. |
| Coverage / state replacement | Complete geometric coverage, occurrence, actor or protocol ordering | A negative nonintersection proof cannot supply these facts. |
| Public element match | Storage/view identity and the coordinates used by the comparison | An unrelated element's unknown index must not invalidate a separated known dimension. |
| Published value | Completed publication and the potentially matching writers | Provably unrelated writers may be skipped; reader/writer thread symbols remain independent. |
| Numerical predicate role | Reaching value payload semantics | Producer address/issuer coordinates are not automatically value coordinates; overwritten definitions are excluded only with element-match evidence. |
| S5 activation | Execution predicate and count domain | Missing per-operation quantity does not prevent activation integration. |

Read/write effects now have separate access IDs under one event. All effects
query the incoming state before any effect updates it. Positive-distance
relations retain those identities; only same-event, same-round scheduling is
excluded. Unresolved ordering records include both accesses, relation kind and
distance, rather than merely naming the target operation.

Binary residue XOR is represented symbolically. Native Analyzer fallback only
proves separation; inability to prove equality is never treated as inequality.
Unknown coordinate transforms remain a real missing premise: for example, a
compressed instance's stored representative address is not its full access
domain. The implementation preserves that distinction from an unrelated
unknown coordinate.

### Validation of this increment

The final frozen snapshot passes 421 frontend and shared region-algebra tests.
The same 14 directed cases from both pinned catalogs and all four examples
complete with no new upstream findings, source-audit errors or contract errors.
Every S6 access has a unique read/write identity within its owning event; no
same-event, same-round scheduling edge or ordering requirement remains.

Baseline TopK's S6 findings fall from 10 to 4 and v0.1.0 TopK's from 15 to 10.
Their constraint counts change from 1238 to 1237 and 2024 to 2022. The three
removed constraints are precisely same-round RAW candidates between the two
opposite binary slots; each previously carried `possible_address_overlap`.
All other directed cases retain their constraint sets. Tests explicitly retain
positive-distance self dependencies, next-round slot reuse, uncertain competing
writers and independent reader/writer lanes.

This does not resolve the six directed loop-extent findings, remaining ordering
requirements, CausalConv's cross-region async state, or S6's deferred WS parser.
In particular, the real v0.1.0 TopK rescan/l_span range still needs its separate
upstream follow-up; the new role-proof fallback is not a claim to have closed
that case. This validation is directed, not a new full-repository scan or a
backend latency validation. Detailed manifests and comparison artifacts remain
outside the source tree.

### S4 numerical counters and finite counted-loop bounds

The follow-up keeps two distinct forms of evidence:

* A missing predecessor on a guarded definition means that path contributes no
  write. It does not erase a numerical payload from an actual reaching writer.
  This is only predicate-role evidence for ordinary S4's recorded first-branch
  model. It proves neither initialization nor publication nor a static value.
  A missing root definition or an unknown writer remains unknown.
* An explicit finite cap can bound a counted loop even when its exact count is
  unavailable. The common query source graph follows only matching, visible
  stores to expose that cap. Its private range expression is not a program
  value. Unknown writers and recurrences remain opaque; possible arithmetic
  overflow prevents the bound model.

S4 records `extent_model` on an ordinary temporal loop, with its source expression,
input context/revision, selected upper bound and `modeled` certainty. Rebinding
retains the original extent as `source_extent` and supplies the model domain to
S5 and S6. Both consumers retain context references to this evidence. The
original loop expression and axis identity are unchanged. In particular, exit
value queries still use the source extent; they must not infer the last write
or recurrence result from an approximate count. WS, symbolic known counts and
unbounded loops do not use this policy.

The follow-up passes 394 frontend tests. All 14 frozen directed cases complete
without source-audit or contract errors. The other 12 cases retain their findings;
the four examples retain their previous status, including the two deferred WS
parsers. Baseline TopK's two scan loops acquire the modeled upper bound 4.
v0.1.0 TopK selects the numerical rescan branch and both scan loops have extent 8.
All four TopK loop-extent findings disappear. S5 findings fall from 364 to 312
and from 892 to 259, respectively.

S6 now checks the previously unavailable cross-round domains. Ordering findings
by owner increase from 2 to 7 and from 8 to 13. The added raw candidates are 13
and 11 respectively, all at distance 1, mostly same-event cross-round accesses.
They remain unresolved actor/protocol evidence, not confirmed program races.
No same-round self edge is introduced. This is directed frontend validation,
not a repository-wide scan or backend timing validation.

### Ordinary while loops: two-round model

The v0.1.0 CausalConv case contains three distinct while patterns:

| Pattern | Source state retained | Count model |
| --- | --- | --- |
| Binary search in `cu_seqlens` | Exit definition of `lo`, then reads feeding `seq/start/end` | Two modeled rounds. |
| Advance `seq` until `end > position` inside the compute loop | Sequence state carried through the enclosing loop | Two rounds per modeled invocation. |
| Traverse sequence starts in the tile and write `conv_state` | Body memory effects and exit definitions | Two modeled rounds. |

S4 records `while_two_rounds` with count 2, modeled certainty and
`is_upper_bound=False`. S3's original unknown extent and source condition remain
available. S5 counts the modeled body twice; S6 can analyze adjacent rounds and
passes the same count in its structure/axis output for later assembly. The body
is not copied or executed. This finite model does not claim to cover longer
distance recurrences or upper-bound the source workload.

The original continuation predicate remains source provenance. Under the
two-round model it no longer masks body activation or supplies a numerical
truth to value queries. The loop body retains its own branches and all memory
effects. Loop exit values remain symbolic: the dependency source relationships
do not require computing the binary search's result. Source queries must never
derive a last value by executing two updates.

Literal-false loops stay empty, unreachable loops do not acquire the model, and
WS retains its existing separate policy. Only the corresponding stale S3 count
finding is retired from the selected model; the source S3 report keeps it.
Unrelated address, participation, exit-value and asynchronous protocol findings
are not suppressed. General while evaluation is outside this policy.

Validation covers source/model separation, unchanged unknown exit values,
known two-round work totals, distance-one self recurrences, literal-false and
unreachable loops, WS exclusion and rejection of an inconsistent count record.
The frontend test suite passes 396 tests. Directed CausalConv analysis records
three two-round models: its three S3 count findings and two S6 count findings
are resolved in the model. Its remaining S6 requirements are two uncommitted
async exits, two groups crossing region boundaries and one unresolved incoming
queue. Its 623 S5 findings remain separate. The four examples retain their
previous findings, including S6 WS deferral for GEMM/GQA. This does not claim a
complete CausalConv timing result or a new full-repository scan.

### WS deferred arrivals and finite activation domains

`ptx_cp_async_barrier_noinc` supplies one initialization credit per participating
thread. It is not an explicit commit and does not block the issuing thread.
S6 retains its source event for issue order and creates a separate, zero-work
completion frontier. Prior cp.async completions constrain that frontier; only
the frontier supplies the arrive completion consumed by a closed generation.
Successive frontiers retain earlier copies without assuming FIFO completion.
Finite prefix/suffix references and main-loop arithmetic progressions remain
compact. Copies after the marker do not belong to its same-round frontier.

At middle IR, parallel copy lowering can still be represented by synchronous
shared stores. Their prior completion is retained separately; this does not
reclassify TMA, WGMMA, or a commit as a cp.async submission. The queue ledger
remains independent: a noinc marker neither commits nor retires a queue group.
Internal completion nodes retain source provenance but have `work_owner=False`.

Protocol activation is proved separately from slot/phase periodicity. A
condition such as `k == 0` need not be constant over an entire residue class.
The normalizer proves finite subintervals, preserving their actual coordinate
and count. Interval subdivision has a bounded scalar-proof budget and never
clones main-loop events. A remaining runtime condition stays unresolved; no
sampled iteration is extrapolated into a WS-wide representative path. Slot and
phase values must still be proved over each accepted interval, with the source
integer overflow checks intact.

These changes are within the WS S6 solver. S1–S5 products, ordinary dependency
products, workload ownership and the eventual common S6 output contract are
unchanged. Periodic Region export and outer composition are separate remaining
steps; a closed protocol ledger alone is not a completed S6 or timing result.

Validation: 513 frontend tests pass. The frozen WS-focused inventory completes
53 runs (51 WS and two ordinary example controls), retaining the five existing
baseline deferrals. All 51 graphs pass endpoint, partition-conservation and
finite acyclicity audits. These checks supplement concrete evidence: noinc
credits equal physical issuers, copy completion does not block marker issue,
later copies do not enter an earlier finite marker, and first-round waits in
Attention retain coordinate 0 and count 1.

Compared with the preceding snapshot, S1–S5 operations, structure, contexts and
work profiles, ordinary dependency outputs, queue/named ledgers and loop
selection are unchanged in all 53 runs. Cases with local WS requirements fall
from 31 to 13; protocol requirements fall from 28 to four cases. Remaining
protocol cases are Sliding Varlen and both FP8 Indexer catalogs (loop domains),
plus the v0.1.0 MLA case (slot/phase). The MLA activation proof exposes one
additional slot/phase requirement; it does not establish protocol closure.
This inventory is not a whole-repository or backend-latency regression.

## Inner serial full/cap16 migration

`analyze_s6` and `analyze_dependencies` accept `inner_loop_mode="cap16"`
(default) or `"full"`, plus an explicit `inner_instance_budget`. The experimental
scan runner exposes `--inner-loop-mode` and records it in its frozen manifest.
This option applies to serial loops **inside** an ordinary Pipeline or a selected
WS carrier loop. Main axes stay symbolic and outer serial loops stay structural.

`dependency/inner_loops.py` owns the common conversion contract. Both adapters
emit common Events referencing the unchanged S1 operation, S3 context and S5 work
profiles. `Event.inner_iterations` records each source loop/axis, original header,
source-domain bound, representative ordinal/count, exact coordinate when present,
and mode. `Event.work_allocation` records exact restrictions, compressed axes and
a rational share of their integrated workload. WS graph views carry the same
allocation record; they are still preparation evidence, not an alternate S7 API.

For N <= 16, cap16 and full bind all N actual coordinates. For larger N, cap16
creates 16 scheduling replicas with **no actual coordinate binding**. Source
addresses, storage allocation, GEMM shapes and protocol generations are never
scaled. Data comparison retains the original coordinate expressions and adds
source-domain may-access bounds. Compressed coordinates on opposite sides are
not asserted equal, and these may-access summaries cannot kill a definite-write
frontier. Result assumptions explicitly record the serial approximation.

Work allocation restricts the frozen S5 integrand at exact inner coordinates;
compressed axes are integrated over their original domain, then divided by the
product of representative counts. This is not a second multiplication by N/16
of an already integrated total. A nonuniform nested header may use a finite
maximum domain to size representatives, but its cost still comes from the
original correlated S5 integration. Header and outer-only operations receive
only their enclosing-loop allocations. `work_quantities` evaluates this recipe;
without a caller main-axis restriction it returns work over the entire retained
main domain, not a per-main-round cost. It does not reparse IR or prepare S5 again.

Protocol interpretation remains separate: scalar slot/phase proofs use original
coordinates under a proof budget, not a hard N <= 16 admission rule. A compressed
inner loop containing synchronization or async protocol effects retains
`inner_protocol_requires_exact_projection`; scaling a cost never proves repeated
barrier contributions or async queue ranks. Full mode does not silently become
cap16 on budget exhaustion. Unresolved domains, nested explicit pipelines and
unproved protocol projection remain explicit requirements.

Tests cover full/cap16 work conservation (including fractional N/16), zero and
nonzero lower bounds, nested correlated counts, outer-only operations, independent
compressed coordinates, bounded representation for a 100000-round inner loop,
and a WS ring with a 64-round serial body whose barrier distances remain 0 and 2.
Neither cap16 nor this migration establishes a universal timing-error bound.

## WS physical issuer bounds and low-bit phase proofs

S3 now supplies `participants.candidate_domain` in WS as well as ordinary
contexts. The physical bound extracts exact conjunctive factors (including
negated disjunctions) without changing WS source branches. Unknown numerical
predicates remain in the effective guards and unresolved membership facts;
candidate points are not an execution count or barrier contribution. S6 issue
ordering consumes the bound while protocol and must-write proofs still require
their own exact participation evidence. Ordinary representative selection is
not applied to WS.

WS protocol proofs recognize the period of constant low-bit masks and expose
scalar `x & (2**n-1)` to the arithmetic analyzer as modulo when the modulus fits
the source integer type. Constant parity expressions are proved symbolically;
source arithmetic overflow checks remain in place and main loops are not
expanded.

Directed validation removes issue-participation diagnostics in both Paged
Attention cases, Sliding Varlen, and new GQA Decode Paged. New MLA slot/phase
diagnostics are resolved, but four `ws_protocol_strand_not_contiguous` records
remain: its actor/channel strands have multiple ordered actions in a source
round, beyond the current one-occurrence lattice contract. These are not
reported as a solved generation ledger. Ordinary-region TMA completion
obligations remain a separate composition issue.

## Ordered protocol occurrences and external completion composition

WS recognition in S1 now proves finite slot images for expressions such as
`ki % 4`, including offsets. It enumerates a proved residue period, not all
main-loop iterations. An unknown image remains a candidate hint; overlapping
interval hulls alone do not confirm barrier coupling. The image proof budget
is independent of the S6 inner-loop full/cap16 policy.

S6 generation rank is the chronological ordinal `(source round, source order)`
on each actor/channel. Multiple arrivals in a source round are distinct
occurrences. Finite endpoints and residue classes yield affine rank pieces;
source coordinates and event identity remain unchanged. `occurrence_count`
counts generations separately from the source-coordinate hull. TMA submits
bind to their own elected credit or the next same-round arrival on that actor,
without crossing a wait or skipping partial arrival coverage. Phase and credit
checks remain necessary; ordinal ranking does not invent contributions.

An ordinary TMA obligation can be discharged by a WS external transaction
completion proof for the identical event and invocation. Composition records
its preparation/relation reference on the ordinary Region boundary. It requires
a closed matching channel and a one-time source completion relation; a mere
external-input registration, an arrival-only edge, an unmatched wait, or a
copy in a different loop invocation is insufficient. No source operation,
workload, or ordinary dependency is rewritten by this connection.

Physical participation and activation both factor Boolean conjunctions in WS
contexts, independently of branch selection. Negated disjunctions factor by
De Morgan's law; positive disjunctions remain intact. Unknown uniform data can
leave an exact conditional thread count with unresolved activation; unknown
thread-local data leaves actual membership unresolved while preserving the
physical candidate bound. Neither case is unconditional execution or barrier
credit. S4 still makes no ordinary representative-path choice inside WS.

Validation covers finite chronological rank oracles, two generations per round,
skip-round-zero ranking, million-round compactness, periodic/disjoint slot
images, cross-invocation TMA rejection, and mixed Boolean/WS workload domains.
Directed Paged Attention and Sliding Varlen now consume the external TMA proof.
The v0.1.0 MLA ledger closes its two ordered generations per source round.
The newly recognized unmarked GEMM WS case still retains local `ps[0]`, queue
activation and proxy-fence gaps; recognizing a WS scope does not imply all its
protocols are solved. Common Region export remains the next milestone.

Accepted snapshot: 574 frontend tests pass. The 54-case WS/example audit
completes all cases, with 52 WS graphs acyclic and all invocation/relation
partitions conserved. Two cases retain local requirements; the five local
examples have none. Five pre-existing full-scan deferrals remain excluded.
These checks validate S6 products, not backend timing or dependency completeness.

The preceding minimum-distance frozen dual-catalog scan completes 451 cases,
retains 26 existing capture/entry failures and five deferrals, with no new
failures. Its 451 source-product comparisons preserve S1-S5 and protocol
relations. That full scan predates the Boolean/slot/strand changes above;
the 54-case audit is the relevant directed validation for those changes.

## Ordinary input-length count bounds

When an ordinary counted loop remains unresolved, S4 may use a bound derived
from adjacent entries of an immutable supplied prefix table. The range query
recognizes correlated `table[j+1] - table[j]`, including lexical aliases; it does
not execute a search to determine `j`. A proved candidate index range narrows
the lookup. Otherwise the model explicitly records `legal_input_table_access`
and uses all legal adjacent pairs. Definite out-of-bounds indices, modified
inputs, incompatible views, malformed/nonmonotone tables, unsupported vector
arithmetic and an overflowing bound calculation do not supply this model.

The result is used only by `finite_loop_upper_bound`: it records the input table,
candidate indices, length range and source expression. S3 source values, search
exit definitions and memory addresses remain unchanged. S5, S6 and assembly
consume the same modeled count; WS and known/empty ordinary domains retain their
existing policies. Machine integer limits alone are not application bounds.

For the fixed GQA/MLA Varlen prefix `[0,1024,3072,5120,8192]`, the maximum adjacent
length is 3072. Their 64-element key-tile formulas therefore use 48 modeled
pipeline rounds. This is a count upper-bound model, not a latency upper-bound
claim and not cap16 compression of the pipeline axis.

## Finite thread-group composition

A retained physical-thread branch whose temporal descendants are exclusively
compiler-unrolled loops is collected into one S6 segment. The existing inner
instance policy handles these loops (exact through 16 iterations, cap16 above
that); scalar replicas reference disjoint restrictions or shares of the frozen
S5 profiles. Logical/vector domains retain their existing aggregated work.
Source operations, physical participant domains and S1-S5 contexts are unchanged.

The segment solver sees both groups together, including cross-group shared
accesses; lexical traversal does not establish an order between disjoint actors.
Its boundary records each branch's source node and event membership. The common
Region placement records `composition=thread_group`, so S7 translates the solved
graph without reading predicates or creating a Sequence between the branches.
Ordinary serial main loops, explicitly pipelined loops and WS scopes do not enter
this finite-unroll composition rule. Their existing loop selection is preserved.

## Variable persistent-task intervals

S5 retains the source operation's total over the original task domain. S6 makes
one average task, then the common serial Loop repeats it for the original task
count. For a source interval `[a(k), b(k))`, its modeled interval is
`[ceil(mean(a)), ceil(mean(b)))`. Shared endpoints therefore remain shared;
independently rounding adjacent lengths is not allowed. A positive source
interval that collapses after rounding remains a local modeling requirement.
The scheduling graph does not contain replicas of every task, and persistent
task averaging does not use the ordinary inner-loop cap16 policy.

Finite waits and carried counters must use the same coordinate frame as those
intervals. S6's private query view projects source-proved aliases of a boundary
(including offsets -1, 0 and 1), whether lowering left a load, a lexical
temporary or an inline formula. Piecewise aliases require a proof over the
whole finite task domain; agreement at one task or of the means is insufficient.
Task-uniform Boolean facts are retained only after the same whole-domain proof.
This keeps source mask variants from changing when just one numeric bound is
replaced. Activation-only substitutions have a separate query cache. Protocol
contribution counts, transaction bytes and S5 workload facts are not averaged
by this coordinate adapter.

Task coordinates and task-only activation predicates retain their source
meaning. In particular, a next-task test cannot inherit an averaged inner bound
merely because both source formulas contain the same `task+1` expression.

An odd modeled task length can change the slot frame of a next-task prefetch.
If the single-task ledger lacks that finite completion, the existing protocol
solver can prove continuation on a symbolic repetition of the average task.
This creates scalar protocol evidence, not scheduling events or workload.
Reports distinguish this `repeated_average_task` proof from a proof on original
source tasks. Only a uniquely mapped next-task prefix operation can be rebased
onto the same operation/storage/inner coordinate of the model prefix, and its
consumer must be in the finite suffix. The explicit
`persistent_finite_task_boundary_serialized` assumption records that scheduling
approximation. Core endpoints, ambiguous variants and nonadjacent task edges
cannot use this rebasing rule. Every retained wait still needs coverage.

The common value-query utility also follows exact lexical operand bindings when
recognizing additive recurrences. Selecting a known first loop coordinate reads
the entry definition directly; neither rule simulates arbitrary loop execution.

S7 keeps a per-assembly cache for integrals of frozen S5 profiles restricted by
S6 allocations. The key includes the profile, coordinate restrictions, stride,
participant frame/points and integration budget. Occurrence shares and enclosing
loop divisors are applied after lookup. This avoids repeating an identical
causal-mask integral for many scheduling events; it introduces no new averaging
or query policy and does not share results between different source modules.
