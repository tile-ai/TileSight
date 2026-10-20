# Conditional Entry Retirement

Status: independent review approved step 1 target experiments. Subsequent
implementation checkpoints require the detailed contracts listed below.
Parent: `legacy-refusal-retirement-plan.md`, inventory E1.
Preceding checkpoints: source retention `1dbec39`; ordinary structured
consumption `7883b50`. Frozen catalog and baseline remain unchanged.

## Problem and authoritative interpretation

The public chain calls `_Walker.walk()` before `source_input()` and recursive
interpretation. `_Walker._if` therefore rejects ordinary nonconstant conditions
before the existing recursive conditional-domain interpreter can inspect them.
The recursive interpreter already retains choices, domain partitions and
conditional state. This is an entry/consumer mismatch, not evidence that an
arbitrary conditional kernel can already be modeled.

The retirement must leave one owner of structural traversal, condition
resolution and scalar state: the existing recursive interpreter. Reuse the
Walker's operation vocabulary as leaf extraction; do not run a second complete
branch traversal or apply a scalar store twice.

Two current scalar joins differ. Recursive `scalars.merge` only exports equal
branch exits, while the Walker can construct a Select. Preserve the recursive
contract in this slice. Unequal unresolved scalar exits remain explicit local
semantic gaps, not silently selected values.

## First vertical slice

Accept conditions that the existing domain resolver exactly partitions by
coherent CTA coordinates, with ordinary synchronous work in the arms.
Selection is by semantic properties, never by kernel or case name.

1. Verify the official target representation before modifying admission.
   Probe WorkGroup-dependent zero/one serial regions using the fixed upstream
   version. Check actual work multiplicity, dependent work after the choice,
   nested choices, zero-work arms and kernel aggregation. Do not assume that
   `WorkGroup.region_variant` is implemented.
2. Extract the leaf vocabulary callback from the Walker with explicit
   domain/context, participant identity and source occurrence. Inventory state
   mutations before changing ownership. Existing scalar writes have exactly
   one state-transition owner.
3. Retain a source choice record connecting condition, arm, original operation
   owner and exact activation domains. One source occurrence may have several
   disjoint domain references; this does not create multiple unconditional
   copies of its work.
4. Project each supported choice through the target representation verified in
   step 1. If zero/one regions are used, label them target-only selectors with
   activation-domain identity. They are not source temporal loops, barrier
   generations, pipeline stages or additional CTA launches.
5. Teach ordinary consumption to account for the selector's activation domain,
   without fabricating a source axis. Verify conditional reaching writes and
   branch-exit reads before submitting the result to the current SSA lowering.
   Unconditional SSA over concatenated arm lists is not acceptable.
6. Retire the matching `_Walker._if` entry gate only after this complete path
   passes. Other choices retain source structure and a localized unresolved
   projection record; they are not flattened or reported as full latency.

If the target probe cannot consume activation exactly, record that result and
revise the projection plan before implementing it. A report-only partial
result is not acceptance of this vertical slice.

## Boundaries and subsequent slices

- Known scalar/configuration or explicit input conditions use the existing
  resolver; no duplicate condition evaluator or guessed branch probability.
- A temporal branch must preserve each round's `pre → selected arm → post`
  order. Grouping all then work ahead of all else work changes the program.
  A later whole-body interval segmentation requires source-coordinate and
  cross-segment state contracts; it is not part of the first CTA slice.
- Thread-dependent branches retain the existing participant/WS distinction.
  Conditional barrier events retain their original owner, slot, generation
  and execution domain. They must not become unconditional events.
- The agreed WS one-loop-per-role and equal-round-count boundaries remain.
- Unknown data conditions retain predicates and affected-state gaps; they
  are not declared invalid kernels. An unresolved operation is not a
  zero-work or effect-free operation.
- No register-layout model, new dependency solver, kernel edits, new catalog
  cases, backend scheduler changes or latency fitting are introduced.

## Verification and retirement checklist

Each implementation checkpoint requires independent plan and code review.

1. Test no-else and two-arm choices, nested choices, false/true domains and
   disjoint domain unions. Verify exact execution counts, not only node counts.
2. Test RAW/WAR/WAW before and after arms, partial writes, equal/unequal scalar
   exits and repeated references to one source occurrence.
3. Use actual Program/analyze for the target probe and vertical integration;
   inspect work, memory traffic, conditional state and latency composition.
4. Keep temporal, WS asynchronous and unknown-input examples as explicit
   non-consumption checks. Do not count them as newly supported.
5. Rerun the four main examples and all product tests; compare every
   previously complete fixed-catalog case without changing case identity.
6. Rescan the fixed 18 branch-admission cases and record the new earliest
   unresolved stage, recovered complete latency, or regression. Do not count
   `refused → partial` alone as recovered latency.
7. Remove replaced branch interpretation/state-merge machinery only when its
   callers have migrated to the single interpreter. Keep a concrete removed
   call-site list with the implementation review.

Final full-catalog acceptance remains the parent goal's same-version,
same-configuration comparison. This plan does not change its denominator.

## Independent review checkpoints

Before step 2, supply a callback state-ownership table and migrated call-site
list. The callback must not re-enter `_Walker._stmt`, `_if`, `_for` or LoopState
to repeat structure or scalar interpretation. Element aggregation must identify
its consumed axes. Represent case-specialized products separately from the
single source owner; disjoint boxes are not unconditional product duplicates.

Before step 4, specify selector activation domains, exact zero/one counts,
ordinary-coordinate handling and conditional reaching-write/SSA conversion.
Guarded work belongs only in the selector body: zero-trip loops still execute
their prologue and epilogue. No declaration, work or synchronization may leak
out of the guarded body during construction.

## Initial target experiment

The fixed upstream was exercised through actual KernelBuilder/Program/analyze
with one CTA, explicit residency one, a carried fragment, two alternative
zero/one serial regions and a read after both regions. Both selections were
run with fixed trip counts and WorkGroup-dependent trip counts.

- Counts, FLOPs and kernel body time were identical between those two forms.
  Exactly one branch write executed; the other had count and FLOPs zero.
- Both representations retained one launch.
- A separate boundary-work variant confirmed that both prologues and both
  epilogues execute even when their region body has zero trips.

The subsequent native tests in `tests/test_conditional_target_contract.py`
exercise four work instances with the dispatch description
`no, yes1, no, yes0` preserved in the actual Program. This is not an assertion
about physical CTA completion order.
The nested inner selector executes once, the outer true arm twice and the
false arm twice; global load and store each execute four times with 2,048
executed bytes. Per-work-group counts confirm no inner work in an inactive
outer arm. These tests plus ordinary-order tests pass 27 native checks.

The state experiment also identifies an important target distinction: carried
buffers are represented as touches in `reads`, including physical writes;
their `writes` are empty. Serial lowering constructs Phase objects without
read/write declarations and relies on region completion order. Neither those
empty fields nor correct multiplicity proves source reaching-write identity.

The probes establish multiplicity and serial ordering capabilities, not full
conditional state correctness. Partial writes, precise reaching-write
identities and the adapter's SSA/coordinate bridge still require the planned
checks. No E1 admission code has been changed.
