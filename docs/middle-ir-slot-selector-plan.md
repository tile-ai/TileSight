# Dependent Slot-Selection Coordinates

Baseline: `59f528d`. Status: implementation and independent code audit passed. Milestone 1 of
`middle-ir-cutover-goal.md`; checkpoint B2b2 of the participant-state plan.

## 1. Source form and meaning

The frozen explicit-WS GEMM contains this form in each participant role:

```text
for k in temporal_iterations:
    slot = counter(k) % 3
    parity = (counter(k) // 3) % 2
    for s in range(3):
        if s == slot: wait(...[s], ...)
        if s == slot: copy_or_compute(...[s], ...)
        if s == slot: arrive(...[s])
    counter += 1
```

For each outer iteration exactly one `s` executes these fragments, in their
original order. The selector does not contribute three temporal iterations or
three copies of the tile work. Its binding is a dependent coordinate `s=slot(k)`.
The source loop and source occurrences remain available for attribution.

## 2. Bounded recognition

Inspect an ordinary non-physical serial loop with a known positive extent.
Its body must be one branch or a sequence consisting only of branches. Each
branch must have an equality gate between that loop's opaque Var and the same
loop-invariant safe integer expression, and no else body. No operation or Bind
outside those gates is erased. Then arms may contain ordinary nested structure;
the existing recursive visitor still interprets it.

Recognition uses the existing expression context and safe resolver. Resolve the
gate in a probe context with potentially modified private scalars invalidated,
and reject this normalization if an uninterpreted scope is present. Thus a
counter changed inside the selector cannot be treated as invariant merely
because its initial value matches. An outer lexical snapshot of the selector
expression remains valid. Do not interpret a remaining data-buffer load in the
gate as invariant if its storage can be modified; this bounded form excludes
such loads before value substitution. A selected expression must not contain the
selector Var and must be proven inside the original half-open loop range over
the complete outer domain. Check finite-width arithmetic before simplification.
After safe simplification, its remaining coordinates may be temporal or coherent
CTA/configuration axes, not varying physical-thread or logical-element axes.
This slice does not turn participant-divergent slot selection into one uniform
tile operation. A singleton participant coordinate may simplify to a constant.

All gates must select the same coordinate. Different gates, nonempty else arms,
unconditional effects, mutable selectors, unknown/out-of-range values, physical
bindings and parallel loops retain their normal loop interpretation. Failure to
recognize this optimization is not a new refusal or a reason to delete a guard.

Do not normalize if nested bindings or loop declarations reuse the selector Var
identity. Names alone are neither identities nor a reason to reject a pattern.

## 3. Representation and interpretation

Add a small centralized immutable SelectorBinding contract containing original
source, Var, start, extent and resolved selected expression. RecursiveNode gains
an optional binding field. The normalized node is kind `selector`, retains the
original StatementNode as syntax, and keeps its original source identity.

Visit the original body once with a private lexical binding `s=selected_value`.
Do not add a temporal/element/thread axis or a serial order coordinate for this
selector. Its original selected coordinate is preserved in SelectorBinding and
leaf lexical contexts; ordinary source sequence order within the body remains.
The existing branch partitioner then sees the exact gate as true and its absent
else as empty. Do not introduce a second branch evaluator or flatten source
operations into a list. The normal leaf callback owns work exactly once.

Export only the existing scalar exit contract, without leaking the lexical `s`.
The independent outer temporal axis remains unchanged. A selected expression
is not executed arithmetic and must not acquire an invented definition work
owner. The scalar/recurrence machinery is reused, not bypassed.

The transfer composer treats this node as a single-body structural wrapper,
not a loop needing iteration closure. Intermediate work/measure and source maps
must reflect one selected execution. Later barrier matching consumes the symbolic
slot expression from the same context; this slice does not match barriers itself.

## 4. Validation and audit

- Positive one-gate and repeated-gate forms, either equality orientation,
  nonzero selector start, constant and modulo-derived slots, and outer lexical
  snapshots. Preserve source order and visit each selected work occurrence once.
- Negative cases: nonempty else, different slots, unconditional work/Bind,
  out-of-range selection, mutated private scalar, data-dependent mutable gate,
  unknown wrapper, unsafe arithmetic, parallel/physical loop, reused Var identity.
- Compare small concrete loop execution with selected source occurrences over
  several outer iterations; do not enumerate time coordinates in production.
- Check scalar effects and post-scope lexical restoration, work cardinality,
  original source mapping and retained symbolic slot/parity values.
- Capture the frozen GEMM: exactly its two slot-selection loops normalize;
  producer/consumer temporal loops remain 128 iterations each. Verify GQA,
  GELU and Sum are not mistakenly transformed.
- Exercise selector wrapper transfer and a small supported Program/analyze case
  using unchanged tile work. This does not substitute for milestone 3's four
  complete model/joint report runs.
- Run the 412-test baseline plus new cases; obtain independent code audit and
  commit the bounded implementation before participant/barrier closure.

## 5. Validation record

TileLang 0.1.12 and TileSight `75428c41b7a1127497151a3db4316a1223d342cf`;
clean candidate built from the baseline plus only this change.

- R1: 35 passed, two failed in 14.72 seconds. Both failures were test assertions:
  counting the GEMM output parallel loops as temporal loops, and indexing the
  official result collection with a non-collection operation key. Corrected the
  assertions; the implementation was unchanged.
- R2: **449 passed in 70.82 seconds, no skips**, including all 412 baseline tests
  and 37 new selector tests. Exactly two slot selectors normalize in the frozen
  GEMM; its two 128-iteration serial loops remain. GQA, GELU and Sum acquire no
  selector normalization. The real Program/analyze test retains 16 FLOPs, positive
  latency, per-operation traffic/work and source mapping without supplied timing.
- Independent code audit: **PASS**. Four independently rerun suites produced
  **134 passed in 27.70 seconds**. A separate scalar execution oracle matched
  100 randomized selector programs across 12 outer coordinates each, including
  shifted modulo, negative/nonzero origins, repeated gates and scalar exits.

This completes only milestone 1. Participant-qualified state, barrier closure,
production cutover and the four-example end-to-end latency/report acceptance
remain required; inventory and the small backend test do not establish them.
