# Dependency conditions and local effects

Date: 2026-10-23. Status: first slice implemented, reviewed and catalog-validated.

## Review boundary

Independent review approved the direction and the first slice: a shared operand
effect contract, constant clear selectors for verified GEMM/reduction schemas,
and their data start/completion events. Geometry remains unique per operand.
Workload and dependency independently query the same selector source location.
Unknown or symbolic selectors retain their possible read and local diagnostic;
this slice does not remove their existing opaque treatment.

Lazy conditions, synchronization separation, invocation-aware cross-loop
conditions, unknown-effect propagation and loop-break semantics require separate
implementation reviews. In particular, condition identifiers must distinguish
P(i) from P(i+d), and unknown external writes must not yield a false unique writer.
The reviewer ran the existing regional/loop-closure tests: 22 passed.

### First-slice implementation and verification

`access_effects.py` owns the verified clear operand schemas. Structure inventory
attaches `AccessEffect` records to the existing output access, without duplicating
its geometry. Each consumer independently resolves the original selector location.
Dependency interprets constant 0/1 selectors; symbolic or unavailable selectors
retain the possible read and the existing conditional-effect diagnostic. Only
verified GEMM/wgmma GEMM (19 operands) and reduction (5 operands) signatures gain
the corresponding data completion/start interpretation. This represents required
data order, not proof of an inserted device synchronization instruction.

Independent code review passed, including the added assertions for destination
read bytes and a retained RAW candidate under unknown clear. Validation on the
frozen remote snapshot completed as follows:

- Dependency and local workload regression: 239 passed in 200.08 seconds.
- Strengthened effect tests rerun: 12 passed in 0.69 seconds.
- Four primary examples plus `gemm_pipelined`: workload operation facts unchanged.
  Full workload records match after sorting the pre-existing unordered definition
  and protected-variable lists; no numerical fields were excluded from comparison.
- Full default model estimates and `source_coverage` records match the preceding
  copy-event snapshot exactly. Kernel body times in microseconds are GEMM
  1399.525954538329, GQA 448.3431869327951, GELU 67.9701942857143, and Sum 36.0492.
  GEMM/GQA's existing model limitations remain; unchanged timing is a regression
  check, not evidence that the new dependency pass feeds the default Program path.
- Staged dependency: GELU remains complete; Sum changes from limited to complete.
  WS examples remain explicitly skipped by this ordinary-stage scan.
- `abs-regcopy-bf16-67108864` elementwise smoke: dependency coverage complete.

The full 273-case dependency scan finished successfully in 780.46 seconds
(worker wall time; coverage timer: 770.94 seconds). It reports 94 complete and
122 limited ordinary cases, 36 explicitly skipped WS cases, and 21 entry/capture
failures. Relative to the preceding full scan with the 98-case copy overlay,
20 cases move from limited to complete, none regress in coverage status, and all
73 conditional-clear diagnostics disappear. All 293 recovered copy candidates
remain emitted, matched by endpoint/access identity, kind, scope and occurrence.
Report generation failures: zero. These are dependency-stage coverage results,
not full-catalog latency acceptance.
The 32 copy/projection native tests are included in the passing regression.
No NCU collection was performed. This validation precedes the checkpoint commit;
no push is part of this milestone.

Remote evidence root:

```text
/data/home/ang.gao/development/opaque-effects-20261023/
  repo/
  regression.xml
  effects-final.xml
  examples-dependency/
  examples-workload/
  examples-workload-before/
  examples-model/
  smoke-abs/
  full-dependency/
```

The ordinary dependency pass should retain structural order when an operation
has conditional accesses or an unprojected synchronization event. Replace the
transitive `NativeSummary.opaque` switch with explicit activation conditions,
access effects and localized interpretation gaps. Do not replace the switch
with another kernel-wide admission rule.

This proposal changes neither branch selection nor the WS routing contract.
Dependency and workload remain independent consumers of selected structure.
The default Program path and scheduler are outside this change.

## Observed behavior

The evidence view combines the 273-case coordinate-selection scan with the
subsequent rerun of its 98 copy-affected cases. It is not a new full scan.
There are 216 ordinary cases; diagnostic categories below overlap.

| Current reason | Cases | Actual source |
| --- | ---: | --- |
| Conditional access effects | 73 | 106 GEMM and 84 reduction endpoints use `conditional_read_write` |
| Operation guards | 63 | All 683 guard records are expression-level `lazy_branch` guards |
| Explicit synchronization not projected | 26 | 74 `tvm_storage_sync` endpoints; one of these cases also has three `ptx_wait_group` endpoints |
| Retained execution conditions | 30 | Loop, CTA, mixed thread coordinates, and incomplete attribution |
| Unknown operation effect | 1 | `tl.loop_break` in `topk-selector`, a control-flow effect |

No ordinary case currently reports `access_effect_unresolved`,
`scope_effect_or_activation_unresolved` or `loop_symbol_identity_unavailable`.
Their code paths still need explicit behavior rather than a blanket switch.

The implementation in `dependency_pass/ordinary.py` uses `opaque` in four ways:

1. `leaf` sets it for synchronization, unknown calls, expression guards and
   conditional accesses. A single flag also suppresses operand-value edges for
   every endpoint in that leaf.
2. `join` discards an otherwise known structural ordering if either summary is
   opaque, and suppresses issue-order edges. The result retains the flag through
   logical OR, so unrelated later statements are affected.
3. `visit` passes uncertainty into descendants of retained execution conditions;
   `union` propagates any opaque child into the parent.
4. `close_loop` receives no ordering when the body is opaque. Reported loop
   carries then also lose the structural order already present in the tree.

Read-only native probes on the copy-event checkpoint reproduced the following:

| Prefix before `B[0] = 1; use(B[0])` | B RAW result |
| --- | --- |
| None | Emitted with ordinary structural order |
| Numerical `if_then_else(p, A[0], A[1])` | Pending, `ordering_unresolved` |
| `tvm_storage_sync("shared")` | Pending, `ordering_unresolved` |

The numerical prefix does not access B. Its unknown numeric result therefore
does not explain the loss of B's order. The synchronization prefix similarly
does not erase the order of subsequent statements.

Two additional probes with reduction `clear=True` and `clear=False` both
produce the same `conditional_read_write` output and diagnostic. The inventory
currently assigns that mode without inspecting the flag. The real Sum case
contains a literal `T.bool(True)` clear operand. In contrast, the workload pass
already distinguishes the destination read using that flag.

## Proposed contracts

### Preserve the current producer and consumer boundaries

The selected structure continues to own sequence, loops, branch policy,
coordinate attribution and issuer participation. Its operation inventory owns
operation kind, operand roles, access geometry and the source locations of
effect selectors. It must not compute numeric accumulation results to describe
their access effects.

Add a small conditional-effect description to this inventory where needed:
an operand location, polarity and affected read or write effect. GEMM's clear
operand and reduction's clear operand should be described centrally, not
independently decoded by workload and dependency. Existing geometry should
remain one operand description, avoiding duplicate byte counts when one operand
has both read and write effects.

Both consumers may resolve the effect selector through the existing
position-aware `ExpressionResolver`, with their own query roots. Dependency must
not import workload results, legacy version inference or another evaluator.

### Distinguish order from activation and version replacement

Structural order applies when the relevant operations execute. An unknown
activation predicate does not make this order unknown. Participant intersection
still limits its applicability; concurrent thread branches are not serialized.

Use the existing regional frontiers and conditional qualification. A conditional
read contributes a read demand under its condition. A conditional write replaces
older versions only in the region, participant domain and condition where it
executes; otherwise older versions remain candidates. A conservative may-access
can add possible conflicts but cannot serve as an unconditional overwrite.

For example, `A=initial; if p: A=update; use(A)` retains `update` under p and
`initial` under not-p. Clearing `opaque` without retaining these conditions would
incorrectly discard `initial`. The existing `Conditions`, `qualify` and
`remainder` machinery already handles same-invocation conditional alternatives;
reuse it rather than building a second reaching-writer algorithm.

### Use position and invocation aware condition identities

A condition reference needs its owning source, contextual occurrence, operand
path, polarity and coordinate dependencies. Do not identify conditions by their
printed expressions or variable names alone.

Same-invocation then/else alternatives remain exclusive. Across iterations,
evaluate the source condition at its ordinal and the target condition at its
ordinal: for a distance d, retain `P(i)` and `Q(i+d)` separately. Do not treat
`P(i)` and `not P(i+d)` as contradictory merely because they refer to the same
source branch. Similarly preserve thread and CTA coordinates for each endpoint.

Retained conditions already known to be symbolic are not failed branch choices.
Examples include Mamba's `ss <= ll` and pooling bounds involving CTA plus element
coordinates. Incompletely attributed conditions keep their expressions and local
gaps; dependency does not select their first arm or simulate tensor values.

### Represent synchronization independently

An explicit synchronization call has a known position and issuer even before its
wait semantics are projected. Retain it in issue order and in a synchronization
inventory; do not turn its mere presence into unknown memory effects.

Existing data constraints before and after it remain analyzable. A full shared
thread rendezvous may add cross-participant ordering only through its own
interpreted scope and participation contract. `ptx_wait_group` requires its queue
and group semantics; it is not interchangeable with a CTA barrier. An unresolved
handoff remains a synchronization-specific gap and is not evidence that
disjoint issuers are ordered.

For this change, separating pending synchronization from ordinary data and issue
order is required. Implementing new wait-group protocols is a separate milestone;
the plan must not claim those diagnostics disappear just because data edges do.

### Keep unknown effects local and visible

Retain records containing source endpoint or scope, effect category, affected
storage/participants when known, and the missing interpretation. These records
describe limitations; they are not new Boolean admission gates.

An unknown access may affect version completeness or alias candidates without
removing known structural order. If an external operation's memory footprint is
unknown, do not invent its operands or claim a unique producer across it.
Preserve the known portion and label the potentially affected relationships.

`tl.loop_break` belongs to loop-exit/control semantics, not an unknown arithmetic
or memory call. Until interpreted, report uncertain continuation and loop-exit
state within that scope. Do not advertise complete loop analysis or reject the
entire kernel. Missing thread-domain facts remain participant-specific gaps.

## Implementation sequence

### 1 Establish effect and condition contracts

Define the minimal inventory extension for conditional operand effects and the
dependency-local condition reference. Keep source identities and geometry stable.
Add focused tests for known flags, symbolic flags, conditional stores, nested
expression guards and untouched unrelated buffers. Review this contract before
implementation; do not begin by deleting `opaque` everywhere.

### 2 Connect ordinary operation effects

For GEMM and reduction, the destination is always written when the operation
executes; its old value is read only when clear is false. Resolve constants and
preserve symbolic selectors. For numerical lazy expressions, retain guarded
reads and def-use edges without making both arms unconditionally execute.
An unconditional enclosing store remains unconditional.

Extend the data-event projection contract to these registered tile operations
using the same separation established for copy: required data completion is not
proof of compiler synchronization. Otherwise removing `opaque` merely exposes
the next generic call-at-boundary check. Keep workload values unchanged and
check that conditional effects are not double counted.

### 3 Separate synchronization and local gaps from structural order

Remove the OR-propagated summary switch. Make sequence composition, issue
frontiers and operand edges consult the relevant conditions/participants rather
than unrelated diagnostics. Preserve pending synchronization and unknown-effect
records in reports. Existing cross-loop shared WAW deferral remains unchanged.
Do not add new WS handling or generalized wait-group interpretation in this slice.

### 4 Consume retained execution conditions across scopes

Qualify same-invocation alternatives and lift their conditions onto relative
iteration coordinates for loop relations. Preserve the structure pass's loop,
CTA and mixed-thread facts. Bound or simplify conditions using existing expression
and range services; do not enumerate all iterations or invent unknown numeric
results. Unresolved activation remains explicit, with conservative may-accesses
and without unconditional version replacement.

Relative event projection has its own existing gap and must be recorded separately
from conditional activation. This milestone may establish conditional candidate
relations without claiming every candidate already has a backend event edge.

### 5 Review and validate the complete slice

Each implementation slice receives plan review and code review before integration.
Run targeted native tests, the four primary examples, an elementwise smoke case,
then the full 273-case dependency scan. Also compare workload reports after any
shared inventory changes. Final acceptance categorizes remaining findings without
post-scan hotfixes.

## Acceptance criteria

- A numerical selection or synchronization involving A cannot erase a later
  established B write/read dependency or its issue order.
- Known clear flags yield exact operand effects; symbolic clear flags preserve
  conditional reads and do not trigger kernel-wide blocking.
- Lazy arms are not serialized, eagerly evaluated or treated as unconditional
  work. Predicate calculations and their value dependencies remain represented.
- A conditional write does not remove the entry version on its inactive path.
- Offset and modulo loop relations retain both endpoint conditions, including
  opposite branch arms in different iterations.
- Shared and private storage preserve their different participant semantics;
  overlapping participant sets do not imply an all-thread rendezvous.
- Explicit waits remain visible even if their extra constraints are not yet
  interpreted; unknown effects remain diagnosable and localized.
- The 293 copy constraints recovered in the preceding slice remain emitted.
- Four example latency outputs and existing semantic-limitations reporting do
  not regress. Separate staged WS skips are not counted as solved dependencies.
- Report conditions and affected-relation diagnostics are machine readable. A
  coverage gain must reflect interpreted relations, not deleted diagnostic names.

## Source and evidence references

Relevant implementation: `semantics/access_descriptions.py`,
`semantics/dependency_pass/ordinary.py`, `regional.py`, `transfer.py`,
`geometry.py`, `loop_closure.py`, `event_projection.py` and `reporting.py`.
Existing regional tests in `tests/test_dependency_transfer.py` already cover
conditional alternatives and guarded version subtraction.

Evidence on `tileops-jp`:

```text
/data/home/ang.gao/development/coordinate-selection-20261023-r4/full-dependency/
/data/home/ang.gao/development/copy-data-events-20261023-TuNoiH/scan-copy98/
```

Copy-event results and versions are recorded in
[Copy data-event coverage](dependency-copy-event-coverage.md). This investigation
used read-only report inspection and native in-memory probes; it did not modify
parser implementation or rerun a full catalog scan. The first slice is now approved;
the broader acceptance criteria remain the final target, not current completion claims.
