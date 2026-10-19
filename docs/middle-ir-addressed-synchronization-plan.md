# Addressed Synchronization and Symbolic Generation Closure

Baseline: `9148b04`. Status: D1 plan independently approved; D2/D3 require detailed review. This is checkpoint
D of `middle-ir-participant-state-plan.md`; it does not replace the four-example
end-to-end acceptance gate in `middle-ir-cutover-goal.md`.

## 1. Input and implementation boundary

Use the existing RecursiveNode tree, effective domains, operation owners and
participant-qualified transfers. Decode leaf calls in the existing leaf
vocabulary seam. Do not reconstruct program order from a flattened event list,
reparse printed TIR, or compare against the retired production resolver.
Statement occurrences, opaque allocation Vars, original operands and source
domains remain available through target projection.

This checkpoint has three implementation/review/commit steps:

1. D1: declaration-scoped barrier identities and typed leaf synchronization
   facts, including explicit and tile-call-implied effects. No matched edges yet.
2. D2: symbolic per-slot generation and participant-arrival closure, including
   initial tokens, named barriers and prologue/body/epilogue segments.
3. D3: async-group completion and addressed data handoff/reuse relations,
   producing source-qualified relations for the single target projector.

Each step needs independent plan approval before implementation and independent
code review afterward. Further implementation detail required by a reviewer is
added here before code, not substituted by a kernel-specific rule.

## 2. Pinned source evidence and real examples

Read-only capture on TileLang 0.1.12, using the same frozen requests as the
acceptance manifest, confirms:

| Input | Middle-IR facts required by closure |
| --- | --- |
| GEMM | `ab_full` and `ab_empty`, three slots each, arrival count 128 per slot; two 128-thread roles; two TMA copies and explicit full arrival; full wait then WGMMA/wait(0)/empty arrival; 128 rounds; selected slot `k % 3`, parity `(k % 6) // 3` |
| GQA | `q_bar` count 32; `kready`/`vready` two slots with count 32; `kfree`/`vfree` two slots with count 256; producer 32 threads, two consumer groups of 128; named barriers 1 and 2 with count 256; initial Q/QK, 63 body rounds, final PV; WGMMA waits 1 and 0 |

The actual GQA previous-V reference is normalized as slot `(k + 1) % 2`
and parity `(k + 3) % 4 // 2`. It must remain equivalent to the original
previous-iteration expression; recognizing only the spelling `k - 1` is wrong.
Likewise two different Vars both printed `k` do not establish an iteration map.

Relevant pinned implementation locations (relative to TileLang source):

- `tilelang/language/builtin.py`: mbarrier operands, named arrive and shared
  sync operands; WGMMA wait wrappers. SHA-256
  `ca6ab292c4bd3151129425e767e77fe855f308e447d23f4e0d1c5904cd8f92b7`.
- `tilelang/language/copy_op.py`: `tma_copy` exposes a barrier annotation;
  user-managed loads do not implicitly wait or arrive without the relevant
  annotation. It is not an ordinary synchronous `copy`.
- `src/cuda/op/copy.cc`, around 2030-2105: expected transaction bytes,
  `emit_arrive`, leader election, synchronous versus user-managed load/store
  completion. SHA-256
  `0c528350d7222e89b6c1757f713f4fcfb194450af7607db4f22f401e9c4a9f88`.
- `src/cuda/transform/lower_shared_barrier.cc`: declaration-time expected
  counts and initialization, not tile-work counts.
- `tilelang/cuda/intrinsics/macro/wgmma_macro_generator.py`, `wgmma_ss`/`rs`:
  one tile invocation commits its emitted batch; a nonnegative `wg_wait` adds
  an internal wait. Register operand fences do not drain outstanding groups.
- `src/tl_templates/cuda/intrin.h`, `wait_wgmma`/`warpgroup_wait`: both forward
  the outstanding-group limit to `cute::warpgroup_wait<N>()`. The parameter
  is not a particular GEMM ID.

This is an implementation-derived interpretation of the selected middle IR,
not a device-IR reverse-attribution pass. Record unsupported mechanisms by
source; do not label the kernel invalid or invent a cost/dependency.

## 3. Central typed records (D1)

Keep contracts in `semantics/contracts.py`; put interpretation under
`semantics/dependencies/`, split by responsibility rather than kernel family.

- `SyncIdentity`: declaring scope SourceRef, identity kind (`mbarrier` or
  `named`), opaque allocation Var for mbarriers or numeric identity for named
  barriers. Printed names are display-only.
- `SyncDeclaration`: identity, original buffer/annotation, per-slot expected
  counts and initial phase. Named barriers use the launch/synchronization scope,
  not each caller's branch scope. A use must resolve its lexical declaration.
- `SyncEffect`: source and effect index, call spelling and normalized kind,
  effective domain, owner reference when attached to a tile operation, symbolic
  address/parity/count/bytes/group-limit operands, issue participants and
  contribution rule. A tile copy may create expect/completion/arrival effects
  referencing one work owner; these effects do not create duplicate copy work.
- `SyncInventory`: root reference, declarations and typed occurrence facts plus
  source-local interpretation gaps. Inventory completeness does not mean
  synchronization closure or latency availability.

Keep event endpoints separate: issue, operation completion, arrive, wait release.
Explicit `ptx_arrive_barrier` contributes once per participating thread;
`emit_arrive` contributes once per elected leader. The latter must retain
`leader_scope_threads` or its pinned default, not use the whole role count.
Transaction bytes belong to the referenced copy completion, not the arrival
counter. Multiple copies may attach bytes to the same slot/generation.

D1 does not reduce elected contribution to a constant one. Retain the original
physical axes and intervals, `leader_scope_threads`, and the pinned
`tl_shuffle_elect` rule: canonical warp index modulo ceil(scope/32) is zero,
then elect one active lane. The rule uses the original warp alignment, not an
index rebased to the beginning of the role interval. Explicit scope 32 can
therefore elect multiple leaders inside a 128-thread role. The template's scope
zero variant refers to the first CTA warp; it is not a zero-size participant
set. D1 records this rule without claiming contribution counts; D2 evaluates
it only when the participant coordinates and alignment are interpreted.
Copy's explicit scope annotation still requires a positive multiple of 32;
the general template's zero variant does not make zero a supported copy setting.
Implicit tile effects require a unique original work-owner reference. Missing
or ambiguous ownership retains the event and an explicit owner-binding gap;
explicit empty commits remain valid without a work owner. Source-level owner
binding does not itself certify the operation's cost or access interpretation.

The first handle decoder supports a one-dimensional BufferLoad referencing the
exact lexically declared barrier Buffer, with its original index, stride and
element-offset metadata retained. An alias/view sharing the data Var is not
automatically the same addressed barrier element. Uninterpreted views/offsets,
address_of/pointer handles, multidimensional or remote cluster handles retain
their operands and a source-local gap; they are not merged by printed name or
data Var alone. Named identities are separate from this memory-address space.

Copy transaction facts retain the copy owner, source/destination regions,
payload dtype and conversion rule. D1 need not produce a numeric byte total.
Packed FP4, cluster multicast, descriptor decomposition and uncertain payload
extent must retain their conversion requirement rather than using an unchecked
element-count times storage-byte calculation. Explicit expect_tx bytes retain
their original symbolic operand and are distinct from inferred tile payloads.

Decode initially: mbarrier wait/arrive/expect/arrive-expect; TMA copy annotation;
named arrive and shared storage sync; WGMMA tile commit/internal wait and explicit
wait/commit; operand/proxy fences as separate effect kinds. Unsupported calls
remain named gaps, not guessed reads/writes. Low-level WGMMA fragments are not
new tile work. cp.async/TMA-store group effects must use a separate mechanism key
when implemented; they cannot join WGMMA's outstanding queue.
Only a tile call with an established WGMMA mechanism acquires an implicit
WGMMA commit; a generic GEMM name does not establish that mechanism. Explicit
commits remain typed facts even with no tile group member.

Reuse expression expansion, finite-width checks, interval partitioning and
selector bindings. A decoded symbolic operand remains symbolic. Do not iterate
through all loop rounds, physical threads or CTAs to build these records.
Constants used to choose identities or implicit behavior use the shared safe
resolver on original expressions before simplification. Captured symbolic
slot/parity operands are not yet arithmetic-relation proofs. Share actual leaf
evaluation boundaries with scalar-state interpretation: store indices/value/
predicate, binding value and evaluate value. Embedded synchronization or unknown
non-pure calls retain an unordered-effect gap; a false store predicate does not
execute its index or RHS. Named identities are scoped to their original outer
physical binding, so separate physical scopes cannot alias by numeric ID.

## 4. Generation equations and scope composition (D2)

The barrier table lives at its declaration scope and receives descendants'
summaries. Per-role source order is supplied by the recursive structure, not by
the order in which roles are visited. A summary contains its event families,
per-slot generation advances, incoming requirements and outgoing state.

Within a role, compose sequence summaries; retain coherent branch alternatives;
compose temporal loops symbolically. Prologue/body/epilogue carry the same state.
Participant branches contribute concurrent arrival cohorts. Do not reinterpret
different syntactic loops as equal merely because their counts/names match.

For each addressed slot, number completed arrival cohorts by generation.
An arrival cohort contains disjoint participant contributions and any elected
contribution, reaching the declared expected count, plus attached transaction
completions. Count participant unions without double-counting repeated cell
references. Conflicting/uninterpreted contribution state stays a local diagnostic.

Normalize ring expressions through the existing scalar context to slot and
generation relations. Solve source/target iteration equations and retain exact
effective intervals. Parity alone repeats and must never choose a generation.
Use slot visitation rank, source-local arrival/wait progression and initialized
phase to distinguish equal parity separated by two full cycles. Initial waits
already released by the initialized phase produce initial-token records, not an
invented producer. A free-slot wait for later reuse links to the previous
consumer generation, preserving its positive iteration distance.

Finite boundaries are relations with restricted intervals or constant endpoint
coordinates. They are not forced into a full-period edge. The source-layer
relation stores both original loop axes and the coordinate equation; target
projection later selects periodic body versus boundary representation.

For named barriers, each arrive and blocking sync contributes its participating
threads; only sync waits. The declaration-scope numeric ID and cohort ordinal
identify the rendezvous. A one-sided arrive must not wait for the peer or drain
pending WGMMA. In GQA, the second consumer's initial arrive on barrier 1 changes
the subsequent cohort alignment; discarding it would create the wrong pipeline.
The named-barrier total-thread-count argument is the rendezvous target, not the
number of arrivals contributed by one call site.

## 5. Completion, handoff and slot reuse (D3)

Maintain an outstanding-group summary by issuing participants and mechanism.
Commit fixes group membership; wait(N) completes all except the newest N groups
then outstanding. A preceding wait that already drained the queue matters; do
not resolve wait(1) as simply the second preceding source GEMM. Carry group
state across loop and segment boundaries. Fence effects constrain their operand
or memory-order domain; they are not substituted for waits.
Preserve every committed group ordinal, including explicit empty commits.
The newest-N limit counts committed groups, not only groups with unfinished
tile work. An implicit tile commit followed by an explicit empty commit must
therefore remain different from the tile commit alone.

Connect the completed arrival cohort to wait release, then to the relevant
subsequent role-local operations. Connect a free-slot arrival only to the async
work actually completed before that arrival. Use existing allocation/element
regions to attach RAW and physical WAR/WAW relations. Keep common source work
owners unchanged, and preserve async source reads until their completion.

No global candidate-writer-by-shadow search is introduced. The recursive state
and barrier cohort select the communicating families; region intersection
determines which tile accesses they connect. Preserve unresolved facts and
already interpreted relations separately; a missing rule is not permission to
erase another dependency or synthesize an all-role serial order.

## 6. Acceptance matrix and handoff

D1 tests: two same-named allocations, distinct arrays and slots, lexical scope,
thread-count versus elected arrival, expect bytes versus arrival count, explicit
and implicit tile effects with one work owner, symbolic selectors, unknown calls,
and frozen GEMM/GQA inventory with exact declaration/effect counts.
Include elected-scope 32 over a 128-thread role, nonzero role origins, distinct
views of the same data Var, and unsupported pointer/cluster handles.

D2 tests: three-slot ready/free protocol, two independent barrier arrays,
initial free tokens, equal parity in different generations, two-consumer arrival
count 256, wrong/missing count retained as a diagnostic, named barrier initial
offset, shifted/segmented loops and boundary intervals. A small enumerated
reference is permitted in tests only, to compare symbolic relations.

D3 tests: wait(1) versus wait(0), consecutive waits, explicit and implicit
commits, independent mechanism queues, asynchronous source lifetime, operand
fence versus completion, RAW/WAR/WAW reuse and no cross-role source-order edge.
Check the frozen GEMM/GQA resolved relations against their source protocols;
GELU/Sum must not acquire spurious async or rendezvous relations.

Run all 484 previous tests plus new tests in clean candidates. Each step's
review and elapsed time is recorded before commit. After D, checkpoint E wires
the completed single interpretation into Program/analyze and reports and
retires the replaced mechanisms. Neither typed inventory nor synthetic closure
tests satisfy the four-example numerical/reasonableness gate by themselves.

## 7. D1 validation checkpoint

D1 R4 passed the clean regression suite: 516 tests in 68.46 seconds, with no
skips. Independent review passed 147 focused tests in 37.47 seconds and checked
additional negative probes for embedded effects and unsafe control expressions.
The review approved the typed declaration/effect inventory only. Barrier cohort
matching, arrival contributions, payload-byte conversion, completion closure and
end-to-end latency are not claimed by this checkpoint.

The reviewed implementation retains explicit empty commits, requires an
unambiguous work owner for implicit tile effects, and records the same elected
issuer semantics for TMA loads and stores. Unsupported embedded effects and
unsafe handle/control expressions remain explicit interpretation gaps.

D2 and D3 require their own detailed plan reviews before implementation. The
mandatory four-example end-to-end and numerical acceptance gate remains open.
