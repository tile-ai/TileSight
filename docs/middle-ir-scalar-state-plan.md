# Recursive Control-Scalar State

Date: 2026-10-19. Baseline: `aed170b` plus the independently approved B1 geometry
slice. Status: B2a plan and bounded implementation independently approved.
Parent: `middle-ir-participant-state-plan.md`.

## 1. Observed need

The recursive visitor currently propagates a direct lexical Bind only. A private
scalar store is sent to the leaf vocabulary but its value is not available to
later statements. Consequently GQA's initialized `eff`, `nu`, and `nu_wg1`
cannot determine its loop bounds. GEMM additionally requires recurrence handling:
its counters are initialized to zero, incremented once per temporal iteration,
and used by stage/parity aliases. These are two distinct obligations.

Implement ordered scalar state first, including safe loop entry/exit behavior;
then separately review recurrence and stage-selector normalization. Do not
temporarily reuse a loop's initial counter value for all iterations.

## 2. One recursive return contract

The internal visitor returns a pair: `(RecursiveNode, exit_expression_context)`.
RecursiveNode keeps the existing immutable-by-convention entry domain snapshot.
The internal exit is not a second public semantic tree and is not stored on a
node that later undergoes domain refinement. `interpret` keeps its existing
public return type. The leaf callback remains read-only and cannot own state.

ExpressionContext remains the sole scalar/lexical substitution store. Do not add
a parallel value table or invoke the legacy LoopState/version resolver. Pure
source inventory helpers for potential scalar writes and escaped addresses may
be reused; they identify effects, not producers or execution state.

### Sequence and lexical bindings

Visit children in order with private context snapshots. Import only scalar
values/unknown markers and their definition provenance from each child exit;
never import child ranges, axes, predicates or lexical bindings wholesale.
A direct sequence Bind separately extends that sequence's lexical context as it
does today. A scoped Bind does not leak its Var. Returned scalar expressions
must have lexical aliases expanded before leaving their binding scope.
The import owns only `loads`, `unknown_loads`, `scalar_buffers`, `writes`, and
scalar entries of `definitions`. It does not update an entire context. If an
expanded value retains a child-local axis, lexical Var, or unknown-value witness,
invalidate that scalar instead of exporting a free symbol. Provenance may retain
original source expressions, but is not a license to evaluate them outside scope.

### Private scalar stores

Interpret one-element `local.var` buffers of integer/bool type, excluding declared
runtime data buffers. Reuse ExpressionContext's scalar identity, assignment,
store-predicate/index checks and the existing safe expression resolver. A known
enabled zero-index store updates the outgoing context after the leaf callback
has received the pre-store snapshot. A known disabled store changes no state.
Unresolved indices, predicates, values or unsafe integer evaluation invalidate
that scalar with a source-local explanation; they never preserve a stale value.
Non-control data stores remain vocabulary work, not control-state substitutions.

An address passed to a call (including lexical pointer aliases) invalidates the
corresponding tracked private scalar. Unknown operations remain named vocabulary
gaps; this step does not invent their read/write set or opaque effect model.
This applies to calls in evaluated store operands, lexical values and branch
predicates as well as Evaluate statements. Branch predicate effects are applied
before partitioning, to both arm entries and the continuation; arm bodies are
not eagerly scanned as predicate evaluation.
A statically disabled store does not evaluate its RHS. Pointer-valued Bind retains
its lexical expression in the existing context only for address-escape inventory;
it does not acquire a value/region interpretation. In particular, assigning a new
known scalar value after taking its address does not erase that alias: a later
call through the alias invalidates the newly assigned value too.

### Wrappers and allocation lifetime

Supported wrappers transfer their child scalar exit while restoring the parent's
execution context. Block-local allocations are removed at exit; assignments to
outer allocations may escape. Original block allocation identities are used,
not printed names. Unsupported structure retains its diagnostic subtree and
invalidates existing tracked scalar facts at its outgoing boundary, rather than
letting downstream conditions use pre-scope values as if nothing happened.

### Branch exits

Use the same reachable domain partitions as structural interpretation. A missing
else is the unchanged entry state. Import a scalar only if every reachable exit
has the same expanded value, checked without assuming one arm's narrower range
in the parent. Otherwise retain an unknown marker for that scalar. No Select
state engine or arm-dependent state table is added in B2a.
Do not call ExpressionContext.merge_branches, which creates Select expressions.
Equal-only merging compares values in the parent context. Different branch
definition witnesses remain explicitly unavailable (`None`), even if their
numerical values agree; do not fabricate a single common definition.

Thread choices are not whole-CTA alternatives, but this equal-value merge is
valid for their common continuation too. Different per-participant values remain
unresolved until checkpoint C supplies participant-qualified state. Read-only
facts survive. Do not propagate one role's private value to another role merely
because its branch is visited first.

### Loop exits

Zero-trip loops do not execute or change scalar facts. For one iteration, enter
the original axis and export its exit after substituting that exact coordinate.
For more than one iteration, first invalidate potentially written private scalars
in the generic-body context; existing initial values are not loop invariants.
Read-only scalar inputs remain available. No counter recurrence is asserted in
this slice. If the generic body establishes a final value independent of local
axes, it may be exported; other modified scalars remain unknown at exit.
Evaluate the loop bounds in the entry context before invalidation. Potential
effects include both scalar stores and tracked scalar addresses escaped to calls,
including lexical aliases; store-only inventory is insufficient for this step.
An uninterpreted scope's conservative scalar effects also apply before a generic
loop body. The visitor and the may-effect inventory share one scope-admission
classification. The inventory first removes potentially modified scalar values
before checking that classification; it never uses mutable initial values to
prune dynamic branch/wrapper effects. Only syntactically constant dead arms and
zero-trip loops may be pruned. This is a may-effect scan, not another interpreter.

Parallel element/physical participant scopes do not export different per-lane
values as one common scalar. A value proven uniform and independent of the
closing coordinate may be exported, otherwise invalidate it. In all cases,
loop-local allocation identities and lexical variables do not leak.

## 3. Remaining recurrence and selector work

B2b must derive a recurrence from ordered updates and scope effects, retaining the
original temporal axis: `initial + (k - start) * step`, not a concrete per-iteration
simulation. It must account for update position, zero/one trips, conditional
updates, alias escape, type width and exit value. Repeated GEMM stage fragments
must share that coordinate and symbolic modulo/phase relation. The inner selector
loop is not a new independent pipeline axis. A concrete B2b plan is reviewed
after B2a; this document does not authorize speculative stage rewriting.

## 4. Acceptance

- Initialization, repeated assignment, read-before-write snapshots, scalar-dependent
  loop bounds and conditional expressions; caller and earlier nodes unchanged.
- Nested sequences, scoped Bind, shadowed names, nested blocks, block-local vs
  outer allocation writes, and unknown wrapper exits.
- Constant branch, missing else, equal and unequal branch assignments; thread
  branches with different values must not leak a visited role's value.
- Zero/one/multiple trip loops; initialized counter increments must not become
  a falsely constant stage; unconditional invariant overwrite may survive.
- Parallel-coordinate-dependent stores remain unresolved at common exit.
- Disabled or unresolved scalar-store predicate/index, explicit pointer escape
  and aliased pointer escape, and finite-width overflow cannot retain stale facts.
- Capture the four frozen examples using their actual explicit shape bindings.
  GQA's initialized bounds should allow traversal of producer and consumer loop
  segments. GEMM counter recurrences remain explicitly pending, not misestimated.
- Keep all 299 reviewed tests plus new tests passing in a clean candidate; record
  elapsed time and run independent code review. This remains scalar-context
  acceptance, not complete dependencies/latency or production cutover.

## 5. Validation and review record

Validation uses a clean `aed170b` candidate plus the approved B1 geometry changes,
not unrelated worktree experiments. TileLang is 0.1.12 and TileSight is
`75428c41b7a1127497151a3db4316a1223d342cf`.

- R1: 315 passed, five fixture-construction errors, 37.35 seconds. The pinned
  TIRx uses Bind rather than LetStmt, requires an explicit absent else, and does
  not permit a one-item SeqStmt. These fixture errors were corrected.
- R2: 27 passed, two fixture-expectation failures, 11.11 seconds. SeqStmt flattens
  nested sequences, so the lexical-scope test now uses a block. GEMM has two
  counters; a role's untouched other counter is not its loop recurrence.
- R3: 330 passed in 62.93 seconds. The four frozen source requests capture and
  traverse successfully. GQA's initialized bounds expose `(0,64)` and `(1,63)`
  temporal domains. GEMM's modified counters remain unknown in generic loops.
- Independent review identified two additional state-boundary obligations:
  persistent pointer-alias escape after reassignment, and unknown-scope effects
  before a generic loop body. Both now have explicit implementation and tests;
  R4 passed 334 tests in 64.78 seconds.
- R4 independent verification: 137 passed in 26.56 seconds, plus 100 seeded
  nested sequence/branch/loop execution-oracle cases. All 62 admitted constant
  exits agreed with every reachable concrete execution. Review additionally
  found predicate-expression address escape; the shared evaluation-boundary
  helper now handles exactly the expressions evaluated by each statement.
- R5: **337 passed in 48.12 seconds, no skips**, including the original 299 tests
  and 38 scalar-state tests. The unchanged legacy loop-state suite also passed:
  **42 passed in 0.23 seconds**, checking the extracted pure escape helper's
  compatibility.
- Final R5 independent code review: **PASS**. The reviewer separately ran 138
  tests in 18.06 seconds, including legacy loop-context compatibility. No
  remaining blocking issue was found within B2a's scalar-context boundary.

These results do not establish participant/barrier dependency closure or new
end-to-end latency/report acceptance. Those remain checkpoints C-E.
