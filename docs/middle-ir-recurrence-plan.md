# Recursive Counter Recurrences and Stage Coordinates

Baseline: `aed170b` plus independently approved B1 and B2a. Status: B2b1 plan
and bounded code independently approved; full focused regression passed.
Parent: `middle-ir-participant-state-plan.md`, checkpoint B.

## 1. Evidence and scope

The frozen explicit-WS GEMM has two private counters, initialized to zero outside
the participant choice. Each role has a serial temporal loop of 128 iterations,
one unconditional `counter = counter + 1` at the end of its body, and stage/parity
aliases derived before that update. Its serial selector over three slots contains
several separate conditional fragments. Their common coordinate is the original
temporal iteration, not the position of a fragment in a flattened list.

Implement this in two separately reviewed slices:

1. **B2b1: recurrence values.** Derive the private counter as an expression of the
   original loop coordinate; carry the exact final scalar value to the parent.
   This makes `stage = k % 3` and `phase = (k // 3) % 2` available without
   enumerating iterations. Preserve unresolved selector predicates explicitly.
2. **B2b2: selector normalization.** Subsequently specify how a finite slot
   selector becomes a dependent coordinate rather than a second pipeline loop.
   Review that representation before implementing it. B2b1 must not flatten the
   selector, erase branches, or claim that its domains are rectangular.

This plan authorizes only B2b1 after approval. Participant/barrier matching and
production Program/report integration remain later checkpoints.

## 2. Recurrence entry contract

Keep ExpressionContext as the value authority and the recursive visitor as the
sole interpreter. Reuse the existing ScalarRecurrence record for internal
candidate identity, the pure write/address inventory, and the same scope-admission
classification. Do not call the legacy LoopState or a second version resolver.

For a serial temporal or serial-element loop with more than one iteration:

- Evaluate bounds from the entry context, as B2a does. Do not apply recurrence
  inference to physical-thread, CTA or parallel-element axes.
- Perform the existing conservative may-effect inventory first. Expose its
  unknown-scope flag alongside affected buffers; an unknown scope prevents
  recurrence restoration. The same flag governs all candidates, not a second
  structural whitelist.
- A candidate is an existing known, single-element local.var int32/int64 buffer.
  Its initial value is a constant after entry bindings, not a value guessed from
  another role. A buffer allocated inside the loop cannot be a carried candidate.
- It has exactly one potential store in the body, and that store is an immediate
  child of the loop's sequence (or the body itself). Do not flatten branches,
  nested loops or wrappers to manufacture unconditional execution.
- The store is enabled, has zero indices, and its RHS is exactly a zero-index
  load of the same allocation plus/minus a typed integer literal. `literal +
  load` is equivalent. A direct identity load is the zero-step form (TIR may
  simplify `load + 0` while constructing the node). No conditional/alias-mediated/multiple-update recurrence
  is inferred in this slice.
  The load and store must reference the same buffer view by opaque identity,
  not merely equal buffer.data or names. Different offsets/strides are not a
  self recurrence. The store predicate must hold throughout the generic domain;
  an initially true counter-dependent predicate is insufficient.
- The buffer address does not escape anywhere in the body, including predicates,
  RHS calls and pointer aliases. The entry lexical aliases participate in that
  inventory. No counter is restored merely because its final store looks affine.

For an admitted candidate, seed the generic body with:

```text
counter(k) = initial + (k - loop_start) * step
```

This is a synthesized control-value summary, not newly executed arithmetic.
Its definition witness is unavailable (`None`); the original update remains
the source occurrence for any actual work accounting. Store/load index and
predicate checks use the generic context after may-effect invalidation, not a
possibly mutable initial scalar used as an index or predicate.
Check the original predicate, indices and source-update arithmetic using the
shared safe resolver before simplification; constant folding is not evidence
that an overflowing source intermediate was safe.

Use safe integer construction and the shared expression checker. Check the entire
counter interval, including the final update and exit, against its declared type;
also check all introduced intermediate arithmetic. Do not infer wraparound
recurrences or silently widen an overflowing source update. When a candidate is
not admitted, retain B2a's unknown scalar marker, not a new kernel-level refusal.

The existing ordered visitor then processes the single generic body normally.
Reads before and after the update therefore see different expressions. Lexical
aliases capture their value at the original definition location. No leaf callback
is run twice and no temporal iteration is materialized.

## 3. Exit contract

At the end of the generic body, check that the candidate's actual scalar exit is
still known and equals `counter(k) + step` in the body context. This check catches
loss of interpretation; it does not replace source effect inventory. Otherwise
do not export a recurrence-derived value, and record a recurrence-preservation
gap on that loop so its already constructed body is not claimed complete.

For an admitted and preserved candidate, export the constant
`initial + trip_count * step`. Do not allow local loop variables to escape. The
computed summary is not a source assignment occurrence; leave its expression
definition witness unavailable rather than inventing a single-update work owner.
Zero and one iteration retain B2a's actual traversal semantics. A subsequent loop
can use the previous loop's summarized counter value as its initial state.

## 4. Verification

- Positive, negative and zero steps; nonzero loop start; update before/after use;
  preserved lexical captures; sequential loop segments; nested loops independent
  of the counter; no dependence on printed variable/buffer names.
- Counter type boundaries and overflow at the final update; safe int64 construction;
  zero/single trips and very large trip counts without unrolling.
- Conditional and multiple writes, nested-loop writes, escaped addresses including
  pointer aliases and condition/RHS calls, unknown wrappers, local allocations,
  and parallel scopes remain unclaimed. Keep unknown scalar diagnostics local.
  Include a store predicated on the initial counter (`s == 0`) and two scalar
  buffer views with the same backing data but different offsets/strides.
- A small concrete execution oracle checks every admitted symbolic entry/use/exit.
- Recapture the exact frozen GEMM. Both role counters resolve relative to their
  own loop Vars; stage/parity aliases preserve modulo/division expressions.
  GQA's 64/63 segment boundaries and GELU/Sum context behavior must not regress.
- Run the B2a 337-test set and the 42 legacy loop-helper compatibility tests,
  updating only assertions intentionally changed from unknown to exact recurrence.
  Record elapsed time and obtain independent code review before B2b2 work.

## 5. Retirement boundary

This is an extension of the new recursive path, not another production option.
No legacy recurrence resolver is copied into the new call chain. Legacy machinery
and its implementation-specific tests retire at the already planned production
cutover; pure shared inventory helpers stay only while actually used.

## 6. B2b1 verification record

Clean candidates contain the approved B1/B2a changes plus only this recurrence
slice. The pinned environment remains TileLang 0.1.12 and TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`. No GPU execution or NCU collection
is needed for these compiler capture and interpreter tests.

- R1: 47 passed, 14 failed in 13.81 seconds. An expression comparison incorrectly
  passed Python's deferred equality wrapper to a helper requiring a TIR PrimExpr;
  using an explicit TIR EQ fixes the comparison contract.
- R2: 58 passed, three failed in 9.68 seconds. These failures shared the zero-step
  identity form produced by TIR construction; the supported pattern now explicitly
  includes a direct same-view scalar load. The exact GEMM counter and stage/parity
  capture test already passed in this run.
- R3: **408 passed in 54.23 seconds, no skips**. This includes the B2a suite,
  legacy pure-helper compatibility and 29 recurrence cases. The new execution
  oracle checks 36 combinations of initial value, step, origin and trip count,
  comparing both pre-update and post-update uses against concrete execution.
- Independent R3 review: **109 passed in 18.95 seconds**. A separate probe also
  verified two counters, a negative outer-loop origin, and nested read-only use.
- R4 adds four tests without implementation changes: two independent allocations
  with identical printed names, positive/negative int64 initial values, and an
  exact leaf-callback count for a million-iteration loop. Independent R4 review:
  **PASS**, with **33 passed in 2.04 seconds**.
- Final R4 full focused regression: **412 passed in 49.02 seconds, no skips**.
  B2b1 is complete within the stated scope. B2b2 remains unimplemented and needs
  its own concrete representation plan and review.

The frozen explicit-WS GEMM now preserves each role's original temporal coordinate:
`counter(k) = k`, `stage(k) = k % 3`, `phase(k) = (k // 3) % 2`. Slot-selector
loops and unresolved nonrectangular predicates are deliberately not erased. This
is not a claim of completed WS dependencies or end-to-end latency/report output.
