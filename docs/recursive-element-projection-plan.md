# Recursive Element Projection

Status: independently reviewed; slice A approved for implementation.
Parent: `recursive-vocabulary-adapter-plan.md`, step 2.

## Scope and observed gap

The internal vocabulary adapter already receives interpreted element axes and
emits work through the existing operation vocabulary. A global element store
can emit several products: loads, arithmetic and a store. The current ordinary
projection accepts only a perfect element nest with one leaf and one product.
Its sequence consumer also assigns product ordinal zero unconditionally.

This is a representation and consumption gap, not an unknown source operation.
Removing the single-product check alone would lose operand identity or omit
dependencies. This change must retain all original products and their order.
It must not add another structural interpreter.

## Representation

1. Keep the interpreted recursive tree and source event immutable.
2. Retain the existing `(event_id, product_ordinal)` identity for each emitted
   product. Do not invent source nodes to distinguish products.
3. Represent an element store's emitted products as an ordered operation group
   in the dependency projection. Each projected operation retains its original
   source, invocation domain, product ordinal and original vocabulary product.
4. Record consumed element axes explicitly. Removing an element loop from the
   dependency projection means that its work is already included in each
   product, not that the work should be multiplied again.
5. Keep temporal axes symbolic. Do not consume temporal loops, selected-slot
   coordinates or outer CTA activation as element multiplicity.

The implementation should use one small explicit projection record rather than
synthetic source identities or positional lookup in an unrelated flattened list.
Audit all consumers of `AccessOccurrence.operation_key` and product ordinals
before choosing the final record location.

The identity migration includes `participants._Selection.operation` (currently
selecting `owners[0]`), `AccessOccurrence.operation_key` (currently only source
and product), and `ordinary_projection` (currently requiring a unique source
and ordinal zero). Bind each product to its own owner and original event key;
carry that identity into access occurrences and the final target mapping.
Two invocations of one source are not interchangeable. Keep original source
identity for diagnostics, not as a substitute for an invocation key.

## Dependency and accounting rules

- Project each product's accesses separately and preserve read-before-write
  semantics within that product.
- Compose the product group using the existing sequence/frontier algebra.
  The vocabulary's loads, arithmetic and stores are ordered products of this
  source expression; this does not serialize unrelated WS actors.
- Preserve inter-product RAW, WAR and WAW relations with their exact product
  identity. Hidden intermediate buffers remain real adapter-owned allocations.
- Normalize lane access images only after binding the exact consumed axes.
  Keep original accesses alongside projected images.
- Do not change flops, bytes, scalar operation counts or predicates during
  dependency projection. These were counted by the vocabulary.
- Keep scope and leaf diagnostics when removing element-only wrappers.
  An unresolved image is a localized projection gap, not permission to emit a
  complete dependency result.

## Ordered implementation slices

### A. Multiple products from one interpreted leaf

Support a perfect element nest containing one known synchronous store whose
vocabulary emits several products. Generalize the single-product projection and
its consumer together. Preserve the existing single-product behavior.

This slice does not classify new loops, reinterpret branches, change lexical
bindings, or switch the public entry. It is deliberately small enough to verify
product identity and accounting before broader element bodies are connected.

The new synchronous admission applies only to products actually emitted by
the existing vocabulary for one interpreted store invocation: `ldst` loads and
stores, and `cuda` elementwise work. Validate each product's original event
binding and retain the actor/ring/window/barrier/effects restrictions. It does
not admit arbitrary tile copies inside element loops. Store-derived reductions
are outside slice A and retain a local projection gap; existing standalone
explicit reduction support remains unchanged.

### B. Structured element bodies and lexical definitions

After A, separately review a plan for sequences and branches under element
axes, and definitions shared by multiple stores. Definitions must use the
interpreter's existing witnesses; hydration must not bind them again.

The current recursive binding resolver is specialized for control expressions.
Audit floating-point definitions and data expressions before switching entry
points. Capturing a definition is distinct from proving it usable as a branch
condition or index. Do not silently call the old binder when capture fails.

The existing materialization helpers are not currently the public path.
Connecting them must not be represented as restoring an already-supported
public capability.

### C. Public integration and retirement

After the recursive source-to-target projection supports the required examples
and conditional cases, switch the public entry once and delete the replaced
`_parallel`/`_flatten` traversal and replay call sites. Until then those methods
remain only to preserve the unchanged public entry, not as a new fallback mode.

## Acceptance for slice A

- Real native element store emits load, arithmetic and store products.
- Every product maps to its exact original event and ordinal.
- Internal RAW edges connect load to arithmetic and arithmetic to store;
  subsequent reads/writes connect to the correct product, not ordinal zero.
- Same source in distinct invocations does not merge product identities.
- Actual official Sequence consumption resolves every relation through the
  original invocation/product key. Wrong ordinals, missing target products and
  reversed target order must not be reported as consumed.
- Total workload and access quantities are unchanged before/after projection.
- Nonzero element minima and nested element axes preserve symbolic temporal
  coordinates and count element work exactly once.
- Existing single-product copy, reduction and elementwise tests still pass.
- Scope/leaf gaps are retained; unknown effects do not become an empty success.
- Tests exercise actual vocabulary output and dependency composition, not only
  a handcrafted projection record.
- Independent plan review, native focused regression and independent code
  review precede commit. Four-example regression protects the public path.

No new catalog coverage is claimed from this internal slice. The final frozen
catalog scan measures coverage only after public integration.

## Independent review

The first review required complete invocation/product identity propagation
through participants, access occurrences and target projection, plus a narrowly
defined synchronous-product admission rule. Both requirements are incorporated
above. The revised plan received PASS for slice A only. Slices B/C, public entry
cutover and any new coverage claim require separate review and validation.

## Slice A implementation checkpoint

The dependency projection now creates an ordered sequence of single-product
nodes with the original event/product keys. Each node has its own participant
owner, access identity and target mapping. The source tree and vocabulary work
remain unchanged. Nonzero element minima retain an explicit source-axis to
normalized-lane mapping; no printed-name match is used.

Code review found that validating a contiguous ordinal prefix was insufficient:
it could omit a final store. Projection now checks the complete original event
inventory, including exact object binding, order and count. The correction
received independent static PASS. Native slice acceptance is complete.

Tests also exposed two existing downstream boundaries, neither relaxed here:
CTA case export may retain `case_cover_not_exact`, and a temporal loop with
round-varying global regions retains `varying_loop_region_not_closed` and its
unresolved-state propagation. Tests distinguish complete local product-group
transfers from these incomplete enclosing transfers. They do not claim complete
conditional or varying-loop support. Those boundaries remain on the public
integration work list; preserving them here does not retire them.

The 15 new native tests pass (5.02 seconds), including actual official Sequence
consumption and the same-source/different-event missing-target counterexample.
The first expanded focused run ended with 151 passed and one failed test in
214.25 seconds. That new test incorrectly required complete enclosing
round-varying loop analysis; its replacement verifies complete local group
projection, symbolic temporal coordinates and retained enclosing gaps. No
implementation change removed those gaps. The expanded native regression,
including four examples and reports, passed 521 tests without skips in 441.53
seconds (exit 0), against the final tests and unchanged implementation.
Local tests pass 220 and skip 546 because native dependencies are unavailable.
