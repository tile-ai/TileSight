# Recursive Interpretation: Conditional Domains and Scope Composition

Date: 2026-10-19. Status: bounded 3C.1 plan and implementation passed independent
review. 3C.2 subsequently passed separate plan/code review as recorded in
`middle-ir-recursive-choice-transfer-plan.md`; 3C.3 still requires concrete review.
Prerequisites: reviewed scope composition and invariant-loop closure (3B).
This is a bounded extension of the existing recursive interpreter, not a new
parser, dependency resolver or public analysis path.

## 1. Responsibility and implementation sequence

An ordinary conditional selects mutually exclusive work. A participant
conditional restricts the threads that issue work; its arms may run concurrently.
Neither becomes a sequence of both arms. The same domain machinery can describe
both, but their scope composition rules must remain distinct.

Deliver in separately reviewed slices:

1. **3C.1: exact conditional-domain interpretation.** Centralize condition
   resolution and exact finite-box partitioning. Integrate single-box conditions
   and explicitly bound input values into the current recursive interpreter.
   Return disjoint alternatives for a non-convex domain without merging them into
   a bounding box or claiming a joined transfer. Preserve unsupported predicates.
2. **3C.2: ordinary choice/loop composition.** Consume those alternatives when
   deriving conditional entry/exit transfers. Conditions on temporal coordinates
   need their exact iteration applicability; different arms must not overwrite
   one another's state. Specify this contract before implementation, including
   source/product identities for split domains and target workload accounting.
3. **3C.3: element/participant domains.** Reuse the same partition result for
   thread/element predicates, but compose ordered work only within the relevant
   participant domain. Add region-image/work accounting and deferred cross-role
   requirements; do not declare WS merely from a thread predicate. Synchronization
   table composition follows the parent architecture.

The immediate implementation request is **3C.1 only**. It closes a concrete
gap: the current recursive condition helper substitutes lexical variables but
does not consume explicitly bound tensor contents, and cannot represent the
two intervals of an equality complement. This is not approval to flatten
arbitrary conditionals or cut over production.

## 2. One conditional-domain contract

Add a central immutable `DomainPartition` record:

```text
domains: tuple[EffectiveDomain, ...]  # pairwise-disjoint exact boxes
unresolved: tuple[EffectiveDomain, ...] # preserved conditional subdomains
complete: derived from absence of unresolved alternatives
```

An empty exact tuple means unreachable, not unknown. An unresolved item retains
its predicate and source context; it is not classified as an empty arm. Exact
and unresolved items collectively describe the requested predicate under the
incoming domain. The result does not decide dependencies, operation costs,
thread counts or version naming. A partial partition cannot be advertised as an
exact union merely because some boxes were found. The initial implementation is
all-or-nothing: if any required component is unresolved, return the original
incoming domain with the complete original predicate, not a partial union.

The sole implementation lives beside the recursive domain interpreter. Its
public internal operation is `partition(domain, predicate)`. The existing
`restrict` compatibility seam uses it when the result is one exact box or empty;
otherwise it preserves the predicate in an unresolved domain rather than
silently broadening its image. No second range-binding engine is added to region
normalization.

## 3. Expression and partition rules

Resolve known values through the existing `ExpressionContext` on a private
snapshot: lexical bindings, explicitly supplied immutable contents and existing
private-value facts. Do not execute a kernel, invent input values or infer a
load from its address alone. Preserve finite-width evaluation checks before
using algebraic simplification. An unresolved private value becomes a local
interpretation result, not a kernel-correctness verdict. Do not catch unrelated
implementation exceptions.

Known-load indices and load predicates are checked before `_content` can
simplify them. The expanded expression is checked again, before algebraic
simplification. Effective-domain predicates use that single checked expansion;
the source tree retains the original predicate. Downstream region and summary
consumers do not independently reinterpret the old BufferLoad expression.

Supported atoms are a bound integer variable compared with an integer constant
using `<`, `<=`, `>`, `>=`, `==`, `!=`, allowing reversed operands. Intersect with
the incoming half-open interval; equality complement yields up to two boxes.
Out-of-range thresholds produce empty/full domains without constructing a
wrapped integer threshold expression. A resolved Boolean constant selects all
or none. Unsupported affine/correlated/modular predicates remain explicit.

Boolean composition is structural:

- `A and B`: partition by A, then B within each A-true domain.
- `A or B`: union A-true with B-true restricted to A-false. This avoids duplicate
  work in overlapping disjuncts.
- `not A`: invert Boolean structure/atom comparisons, not a bounding-box
  subtraction approximation.

Partitioning never enumerates individual loop iterations or thread IDs. Cost
depends on predicate structure and the number of resulting boxes. Parent ranges,
substitutions and predicates remain immutable. Domain axes retain their original
identity; a narrowed range does not change a temporal loop's declared trip count.
Partial partitions must not feed existing complete summary composition.

## 4. Recursive integration boundary

Ordinary branch traversal retains both source arms and their predicates. A
constant or single-box-selected arm uses the refined private context. An absent
else is an identity arm. If a predicate requires multiple boxes, preserve the
original unresolved branch in 3C.1; its exact partition result is available for
3C.2/3C.3, but there is no union-to-sequence conversion in this change.

Apply the same known-value resolution to loop bounds and lexical binding
validation where the current recursive helper already evaluates expressions.
Unknown bounds remain a source-local gap. A zero-trip body remains inactive.
No mutation of ExpressionContext's public behavior or of the old production
walker is required. Existing ordinary selected-arm summaries and loop closure
are reused, including their partial-body limitations.

## 5. Verification and retirement

Required checks before code acceptance:

- Exhaustive small-domain truth-table comparisons for each comparison, reversed
  operands, conjunction, overlapping disjunction, nested negation, equality
  complements and multidimensional boxes. Assert exact coverage and disjointness.
- Constant-false domains including rank-zero accesses; unsupported predicates
  are retained, not empty. Large ranges do not create per-coordinate results.
- Explicit `flags[0]`/configuration bindings select the correct arm; missing
  contents retain a gap. Lexical aliases, caller snapshots and sibling contexts
  remain isolated. Unsafe finite-width expressions are not silently simplified.
- Actual TIR branch-in-loop and loop-in-branch with resolved conditions, partial
  overwrite and post-scope read: verify dependencies and entry/exit frontiers.
- Real public Program/analyze selected-path fixture with genuine cost binding:
  correct work, no inactive-arm operations, effective backend dependencies and
  positive latency. This is a bounded fixture, not four-example cutover.
- All nine previously clean suites, new tests, elapsed time and independent
  code review on an immutable clean candidate.

Retire the old comparison/Boolean refinement implementation in `recursive.py`
when the unified domain helper is installed. Keep only a compatibility wrapper,
not two conditional resolvers. No production legacy engine is retired until
the parent cutover gates are met.

## 6. Implementation and validation record

The implementation uses `dependencies/domains.py` for value resolution,
half-open ranges and exact disjoint box partitioning. `recursive.py` imports
that implementation for conditions, loop bounds and lexical binding validation;
its former comparison/range refinement implementation has been removed. The
central `DomainPartition` contract does not contain transfer or scheduling rules.

Clean candidates extend the previously reviewed 3B.2 overlay of `b0e52cc`, not
the entire experimental working tree. TileLang 0.1.12 and TileSight
`75428c41b7a1127497151a3db4316a1223d342cf` remain the validation environment.

- R1 `/tmp/recursive-slice3c1-r1.hpthzt`: 176 passed, 9 failed, 23.23 s.
  Seven new tests exposed a domain-binding defect: TVM substitutes a singleton
  range's minimum into the variable; an implicit int32 minimum could replace an
  int64 variable. The shared range constructor now preserves the variable dtype
  for its minimum, with a mathematical int64 extent. Two other failures were
  test defects: overwriting instead of unioning multiple dependency fragments,
  and using unavailable `LetStmt` rather than the pinned TIR `Bind` node.
- R2 `/tmp/recursive-slice3c1-r2.T0T1D5`: **185 passed, 24.66 s**, no skips.
- R3 `/tmp/recursive-slice3c1-r3.KhnNBZ`: **185 passed, 26.47 s**, no skips,
  after adding assertions for the entire uint8 domain and actual backend DAG
  dependencies. Ten suites include all nine 3B.2 regression suites plus
  `test_conditional_domains.py`.

The selected-branch real-consumer cases verify partial overwrite provenance,
inactive-arm removal, exact work, genuine bound costs, and the actual
`lower_periodic` dependency set. The input-dependent branch/loop fixture also
checks lexical substitution, once-only body interpretation and cross-round
self-dependencies. Small explicit point enumeration is used only as a test
oracle, never by the implementation.

Independent code review passed the bounded 3C.1 implementation. The reviewer
reran seven recursive suites on R2 (123 passed, 23.99 s) and the R3 conditional
suite (16 passed, 2.53 s). A separate Python Boolean oracle checked 230 random
expressions over full int8/uint8 ranges and two-dimensional int64 domains, with
up to three nested Boolean levels; coverage and pairwise disjointness matched.

The review recommended independent Python expected-value computation rather
than sharing TVM's simplifier with the implementation. That recommendation is
implemented in the conditional test suite. R4 (184 passed, 1 failed, 26.24 s)
exposed only a fixture mismatch: Python's overloaded `!=` produced a delayed
`NotEqualOp` wrapper rather than a TIR node. The fixture now constructs `t.NE`
explicitly. No production change followed the successful R3 code review.

Final R5 `/tmp/recursive-slice3c1-r5.In23qr`: **185 passed in 23.60 s**, no skips
across the same ten suites. The independent reviewer also inspected the test-only
oracle adjustment and confirmed that the code-review PASS remains unchanged.

This result does not implement multi-box choice state composition, physical
participant scheduling, WS or production four-example migration.
