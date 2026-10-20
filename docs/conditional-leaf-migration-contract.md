# Conditional Leaf Migration Contract

Status: store-work checkpoint independently reviewed and implemented; native
regression passed. Later public-entry checkpoints remain unapproved.
Parent: `conditional-entry-retirement-plan.md`, step 2.

## Single interpreter and identity

The existing StatementNode tree remains the structural input. Recursive
interpretation owns sequence order, branch domains, lexical bindings, temporal
axes and scalar state transitions. Operation extraction consumes that context;
it does not visit child statements or select branches.

Preserve three identities separately:

- Source owner: the original statement occurrence, not its printed text.
- Invocation case: the owner's activation domain and scalar-context version.
- Vocabulary product: the operation ordinal within that invocation.

One owner may have different products in different cases. Do not merge them
by SourceRef alone or multiply their work by the number of partition boxes.
The current `source_input` replay bridge cannot be used unchanged for this
entry: it rejects multiple vocabularies at one source. The recursive leaf
result must carry its own invocation/product associations directly.

## State ownership

| State | Authoritative owner | Vocabulary access |
| --- | --- | --- |
| Syntax traversal, sequence/branch/loop ordering | recursive interpreter | No child traversal |
| Lexical/control scalar values, writes, branch exit and escape | recursive/scalars | Scratch context only; no authoritative assignment |
| Effective domain, ranges and physical CTA/thread identity | recursive interpreter | Read identity; scratch simplification may bind temporary lanes |
| Element axes already aggregated | recursive aggregation boundary | Explicit consumed-axis list; no second `_flatten` traversal |
| Tensor/buffer/view declarations, generated product names | vocabulary registry | Explicit registration, not hidden structural interpretation |
| Event reserve/finish, CallFacts, effects, provenance | collection lifecycle | One lifecycle for one invocation case |
| Barrier declarations | block scope hook | Record once with its declaration domain |
| LoopOccurrence and target loop mapping | structure projection | Original source and target selector identities stay distinct |
| Progress/partial diagnostics | public analysis progress | Preserve finalized versus interrupted products |

The current Walker vocabulary mutates `names`, `bufs`, `tensors`, views, split
records, counters and definition-use registries. Its expression substitutions
may record unknown values. Therefore the callback context must be a fork,
not the recursive interpreter's live outgoing state. A fork alone is not a
transaction for shared registries: a failed vocabulary invocation must not
be followed by target emission that treats its partial mutations as complete.
Continuation across such failures requires the later explicit registry
transaction/local-gap checkpoint; do not silently catch and continue here.

## Audited call-site migration

| Existing entry | Retained responsibility | Responsibility moved or retired |
| --- | --- | --- |
| `_stmt` | Leaf validation, facts, stamping, collection lifecycle | Structural dispatch stays out of callback |
| `_evaluate` | Tile operation vocabulary and synchronous marker classification | No recursive child execution |
| `_store` | Store-expression facts and data-work extraction | Control scalar assignment belongs to recursive/scalars |
| `_elementwise` | Existing operation/traffic vocabulary | Runs on scratch context with supplied lanes/predicate |
| `_parallel` / `_flatten` | Work aggregation semantics | Retire second structure visitor after recursive aggregation is wired |
| `_branch`, `_if`, `_predicated` | Existing participant classification facts | Retire branch traversal and independent scalar merge after cutover |
| `_for`, LoopState | Existing operation loop metadata | Recursive traversal/state transition and source-loop ownership |
| `_barrier_declaration` | Declaration record | Called by block hook, not replayed per leaf |
| `_bind_launch` | Capture launch facts | Must not rebind the recursive live context |

No callback may invoke `_stmt`, `_if`, `_for`, `_parallel`, `_flatten` or
LoopState to reinterpret a subtree. Migration includes constant and thread
branches; do not leave a second permanent public parser for ordinary cases.

## First implementation checkpoint: isolate store work

Before changing public admission, separate the store operation vocabulary from
control-scalar state updates:

1. Centralize the existing control-store classification used by `_store` and
   `_element_body`; preserve its current semantics in this mechanical slice.
2. Add a store-work extraction method that emits element/data work only and
   never validates effects or assigns a control scalar. A classified control
   store produces no tile operation here; recursive/scalars remains responsible
   for its state transition.
3. Keep the existing `_store` public traversal wrapper behavior unchanged:
   validate exactly once, apply its existing scalar update when applicable,
   otherwise call the shared work extractor. Remove duplicated scalar/data
   classification expressions from those call sites.
4. Test that direct work extraction does not call scalar assignment or effect
   validation; ordinary data stores still call the existing element vocabulary
   once, while the old wrapper retains its exact validation/state behavior.

This checkpoint is a dependency of the recursive callback, not E1 coverage
acceptance. Its temporary old wrapper will retire at the public entry cutover.
It does not introduce an alternative branch parser or a fallback execution.

## Remaining contracts before public entry cutover

- Supply the callback's complete context: source occurrence, activation domain,
  participants/thread selection, original loops, element lanes, predicates,
  guards and operation-definition use. A bare ExpressionContext is insufficient.
- Unify definition ownership. Walker uses evaluation-scope identities whereas
  recursive scalar updates currently use SourceRef; conversion must preserve
  guarded definition provenance, not swap these identity types implicitly.
- Specify source choice → target selector domains and conditional SSA
  reaching writes. Official carried-buffer touches are not write proofs.
- Replace source replay with direct invocation associations, then migrate
  structural hooks and element aggregation in reviewed checkpoints.
- Remove the old traversal/merge call sites once their consumers migrate;
  test both old successful examples and the fixed refusal cases through the
  single final public entry. Intermediate refactoring alone is not success.

## Store-work checkpoint review

The implementation adds `_control_store` as the unchanged classification and
`_store_work` as the data-work extractor. `_store` keeps its validation and
scalar-update order, and `_element_body` reuses the classification.

Independent static code review passed. Twelve focused tests pass locally;
the local suite reports 217 passed and 457 skipped. Native scalar, definition,
element, loop, target-contract and four-example/report regressions passed
231 tests in 243.93 seconds. The old traversal remains the public entry at this
checkpoint, and no additional catalog case is claimed as complete.
