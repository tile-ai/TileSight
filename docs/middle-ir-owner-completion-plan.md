# Collective Tile Completion Requirements

Baseline: `3cbb795`. Status: implemented; independent design and code review passed.
This is the remaining WGMMA owner-joining part of D3a,
not transaction handoff or production cutover.

## 1. Purpose and scope

`QueueGroupCompletion` already relates a source commit occurrence to the first
wait that guarantees its completion, separately for each participant cell.
The next operation preserves those relations and joins the requirements of one
original `OperationOwner`.

This establishes a **condition for collective completion**, not a claim that
every dynamic invocation eventually completes. A missing final drain may leave
a suffix of invocations without an observer. Likewise, one participant cell's
wait cannot establish completion of a tile whose original domain includes
other cells.

No new statement traversal, workload count, timing model, barrier identity,
iteration expansion or global candidate-writer search is introduced.
WGMMA is the only queue mechanism admitted by this step. Addressed TMA
transactions and TMA-store read completion remain separate.

## 2. Inputs and identities

Consume the existing `QueueCompletions`, including its original inventory,
participant transfer, operation owners and queue summaries.

- Select owners referenced by original implicit WGMMA commit effects.
- Match by owner identity, original source occurrence and original effective
  domain; never by printed operation or buffer names.
- Derive required physical cells from the owner's **effective** participant box,
  intersected with the existing source-boundary partition.
- Check that the resulting boxes are contained, disjoint and cover the original
  participant box. Use integer interval geometry and exact volume, not thread
  enumeration or a count of only those cells that happen to have a wait.
- Within each required cell, retain its own original commit and completion
  observers. Different cells need not have the same group ordinal, wait source,
  wait limit or observer iteration.

The original owner remains the sole work owner. A cell or observer is a
reference, not a new operation.

## 3. Coordinate-normalized guarded requirements

Give each owner one canonical tuple of temporal source coordinates. Retain
the original `ExecutionAxis` identities and effective bounds in this binding.
Coherent launch parameters remain shared by identity.

For each per-cell group relation:

1. Freshen the receiving wait's temporal coordinates and any independent group
   coordinate. They are local to that observer alternative, not the owner's
   coordinates, even when the original source and target use the same loop Var.
2. Substitute those bindings into the existing relation condition and source
   coordinate expressions.
3. Add equality between each canonical owner coordinate and the corresponding
   projected source coordinate. Preserve the owner's own applicability domain.
4. Retain the original wait, commit, per-cell relation and local coordinate
   bounds for subsequent endpoint projection and report attribution.

For one dynamic owner invocation, completion requires every required cell;
within a cell, its guarded observer alternatives describe the possible
first-completion endpoints:

```text
original owner
  AND required participant cells
        OR source-qualified observer alternatives
             original owner coordinates = projected source coordinates
             AND original exact relation condition
             AND the corresponding wait-completion endpoint has occurred
```

Keep this as a factored relation. Do not enumerate the Cartesian product of
observer alternatives or collapse it to an unconditional `complete=True`.
Local observer coordinates describe edge instances; they are not substituted
with the owner's same-named variables. This step performs no quantified search
for all possible execution instances.
The local coordinates are independently bound within each alternative.
Satisfying the coordinate condition identifies an edge instance; it does not
mean that its wait has returned. Missing source axes or residual undeclared
variables retain a diagnostic instead of an unconditional alternative.

## 4. Central contracts and downstream boundary

Add central records for an observer alternative, a required participant cell,
an original owner's completion requirements, and the aggregate result.
The records carry original objects, canonical source-coordinate bindings,
local observer-coordinate bindings, exact conditions, and local diagnostics.

Downstream projection continues to consume the original owner-to-wait
relations. The joined record states which participant requirements must be
combined; it does not create a positive-cost join phase or choose one cell's
wait as the completion of the whole tile.

An empty observer list means that no established completion alternative is
available for that cell. Partial dynamic coverage remains visible through
conditions rather than being erased by a whole-owner rejection.
`partition_gaps` separately records incomplete or overlapping physical
coverage. When nonempty, the retained cells are partial records, not a complete
owner AND condition. Local observer diagnostics do not erase other established
alternatives.
Existing unresolved facts remain attached. No new kernel admission flag is
introduced, and this step does not reinterpret unknown instructions.

## 5. Validation and review

Before implementation, independently review coordinate scoping, the factored
relation's downstream usefulness and the distinction between a completion
condition and universal coverage.

Tests must include:

- One original tile split into several physical reference cells, with one
  original work owner and complete physical coverage.
- Missing waits in one cell; different observer sources or group ordinals
  between cells; an earlier completion not reassigned to a later drain.
- Cross-round wait(1), nonzero loop origins, nested source coordinates and a
  final unobserved suffix.
- A drain that covers multiple groups, with exact source coordinates rather
  than requiring a one-group-to-one-wait map.
- Conditional observer alternatives, including conditions false outside their
  source/target domains and opaque axis identity with duplicate printed names.
- Missing, duplicated or overlapping physical reference cells, and independent
  original owners that share printed labels.
- Frozen GEMM/GQA requirements and unchanged owner inventories; GELU/Sum
  acquire no artificial asynchronous owner requirements.
- Test-only concrete evaluation of small coordinate domains, and a symbolic
  billion-round case with output size determined by source structure.

Run the existing 802 parser regressions plus the new suite in the pinned remote
environment. Obtain independent code review before committing. Final
four-example latency/report acceptance remains a later, mandatory gate.

Independent pre-implementation inspection of the frozen examples found:
GEMM has 17 owners, two physical cells and one WGMMA owner; GQA has 103 owners,
four cells and eight WGMMA owners. Each WGMMA owner currently occupies just one
queue cell. GELU and Sum have three and five owners respectively and no WGMMA
requirements. Synthetic multi-cell cases therefore remain essential.

## 6. Implementation and validation

`dependencies/queue_owners.py` implements the factored requirement construction
without modifying the tree interpreter, queue counters or workload ownership.
Central records are `QueueObserverAlternative`, `QueueCellRequirement`,
`QueueOwnerRequirement` and `QueueOwnerRequirements`.

Each observer explicitly carries its original wait-completion endpoint.
Wait/group binders are fresh per alternative; canonical source coordinates
and coherent-axis identity prevent same-name or same-loop-Var aliasing.
The required physical cells come from the full participant partition and
the owner's effective bounds. `partition_gaps` distinguishes incomplete
physical coverage from a dynamically unobserved suffix.

Frozen candidate: `/tmp/queue-owners-r3.Q31CbI`.
The new 20-test suite passed in **23.98 seconds**; independent execution
passed in **26.25 seconds**, with independent code review PASS.
The initial R1 failure was a test helper sending a Python integer to TIR
substitution, corrected without changing the joining algorithm. R3 additionally
records physical-partition diagnostics explicitly and tests one cell's
per-round waits together with another cell's batched drain.

The complete parser regression passed in the same frozen candidate:
**822 passed, no skips, 341.86 seconds** (the previous 802 plus 20 new tests).

These results validate guarded requirements and original owner identity,
not universal completion, transaction handoff or Program/report integration.
