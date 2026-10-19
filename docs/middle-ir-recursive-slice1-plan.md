# Recursive Interpreter Slice 1: Effective Domains and Element Order

Date: 2026-10-19. Status: bounded plan and revised slice-1 implementation passed
independent review. No production cutover or broader interpretation approval.
Parent: `middle-ir-recursive-interpreter-design.md`. Acceptance IDs: RI01-03,
with bounded negative cases from RI07-08. No production entry cutover.

## Concrete scope

Add a small recursive interpretation seam consuming the existing StatementNode
tree. It handles sequences, counted serial/parallel element loops, lexical
bindings and conditional domain refinement. A leaf callback supplies existing
Op/access facts; this is an operation-vocabulary seam, not a second TIR parser.
No writer resolver, WS protocol solver, general loop summary or SSA is added.

Central contracts describe a scoped axis (source identity, variable, declared
start/extent and execution kind), an effective-domain snapshot (axes, ranges,
predicates, emptiness), and a structured interpretation node retaining source,
children and callback products. Unknown nodes/conditions retain local reasons.
Do not insert a new public path selector.

## Context ownership

The recursive interpreter alone extends/refines ranges. Range refinement initially
supports conjunctions of integer variable/constant comparisons after lexical
substitution, with exact intersection and explicit emptiness. Complement an
else predicate; if its domain is not one box, retain its predicate without
claiming an exact box. General mixed/correlated predicates remain indexed.
Finite-width unsafe arithmetic is never simplified into a proven condition.

An effective context exposes the existing ExpressionContext as an expression
engine. Rebuild its range bindings on fork/refinement rather than bind a variable
twice to TVM. Its empty flag also handles rank-zero accesses. Original source
guards remain attached. Lexical bindings are scoped; mutable private stores are
outside this slice and remain a recorded limitation.

Region normalize consumes this effective snapshot, uses effective lower bounds
and extents, and does not bind any range. Standalone old region tests explicitly
construct a context at their boundary from facts; move that test setup out of
region algebra. Do not keep a hidden fallback in normalize. Missing domain
information leaves an indexed result with a local reason.

## Structure and order

Interpret counted loops symbolically once. The caller supplies the loop's
semantic execution class where raw serial syntax alone cannot distinguish a
temporal loop from a serial element axis. Keep this classification explicit;
do not infer it from tile-operation names. In this slice unclassified temporal
loops are retained without claiming loop-transfer support.

The result preserves nesting and each leaf's path through sequence positions
and loop axes. A small order-query helper constructs a symbolic ordering
predicate for occurrences in the same structural scope: serial coordinates
precede inner sequence positions; parallel coordinates must agree for inherited
same-participant ordering. It does not turn issue order into completion edges.
Different branches remain mutually conditional; no cross-branch lexical order.
Parallel lanes are never visited one by one to update shared state.

Already aggregated tile leaves are opaque products interpreted once. Their
children are not counted again. Domain cardinality is returned separately from
tile work; no default multiplication by physical-thread count.

## Real consumer tests

Tests construct small actual TIR trees and use extract_structure. A test-only
leaf callback produces ordinary elementwise Op/access records. The new recursive
output supplies active extent, operation products and ordered/parallel structure
to the existing emitter using neutral Program/LoopN. There is no new emitter.

For an eight-element domain narrowed to [2,5), assert three active elements and
the exact region, then official Program/analyze reports work for three elements,
not eight. Empty/disjoint domains contribute no work, including rank-zero access.
For A(i);B(i), exercise both serial and parallel domains through real emission:
serial uses the preserved repeated body, parallel uses aggregated operations;
verify operation work/occurrence order and actual official lowered relations.
No exact timing constants are invented for the cost test. Symbolic order queries
are additionally checked against small explicit traces, including a large extent
that must not expand. Test helpers may enumerate only their oracle traces.

## Validation and boundary

Run new recursive tests, existing region/access/source/provenance tests and four
example access smoke tests in the pinned remote CPU environment. Record elapsed
time and the actual test results. Independent code review must inspect production
functions and real consumer tests, not only test counts. Continue to record the
old region prototype's two known defects until these tests pass.

No claim is made of new TileOps coverage, completed WS parsing, general branch
projection or completed architecture cutover. This slice must not call the old
candidate/shadow solver. Existing production remains unchanged until the fixed
cutover set is covered and superseded mechanisms are deleted.

## Initial validation record (not code acceptance)

Candidate `/tmp/recursive-slice1-r3.F7jsKv` on tileops-jp: 109 tests passed in
27.84 s using the pinned CPU model environment. Suites: recursive domains,
dependency regions, access facts, source events and provenance. This includes
three real emitter/analyze fixtures and four existing-example access smoke
tests; the four examples still use the unchanged production interpreter.
No GPU kernel or new NCU collection was run. Earlier candidate failures were
test API assumptions (`LetStmt` versus sequence-scoped TIRx `Bind`, and target
`name` versus `op_id`); the implementation now propagates actual Bind scope.

Independent review may add counterexamples. This pass count does not imply
production cutover, complete dependency transfer or acceptance of all RI01-03
edge cases. No commit/push has been performed for this slice.

First code review did not pass: a serial-outer/parallel-inner order predicate
could order different parallel participants, and the consumer tests did not
verify source rebasing or the native repeated A/B structure. The revision gates
all order conclusions by common parallel coordinates, adds mixed-nest oracles,
checks every fixture operand's explicit source-to-local rebase through emitted
source-product identities, and inspects the native LoopRegion/Sequence body.
This rebase is a bounded contiguous-fragment test mapping, not general R1b
support or a validation of global-cache address mapping.

Revised candidate `/tmp/recursive-slice1-r4.QVzOBr`: 111 tests passed in 26.42 s.
Independent re-review passed, including an independent 49-test recursive/region
run in 28.29 s. The four production examples are still reference
smokes, not evidence of migration to the new recursive interpreter.

Approved scope is effective domains/empty images, bounded symbolic element
order, and the contiguous-fragment real-consumer seam. Production cutover, full
example migration, WS/state-version interpretation and general R1b mapping are
not included. The next slice needs its own concrete plan review.

Commit-isolation check: staged source tree
`f7e46d84d3996038bbbc44c670402254c6b7c568` was archived without unrelated dirty
worktree files and tested at `/tmp/recursive-commit-check.Ytkuu5`. The two new
suites passed all 49 tests in 19.37 s. Optional test sentinels for the uncommitted
legacy ledger are installed only when that module exists; the new interpreter
does not import or fall back to it. This check validates a standalone commit,
not only the larger experimental worktree. This validation note is the only
addition after that staged-tree test.
