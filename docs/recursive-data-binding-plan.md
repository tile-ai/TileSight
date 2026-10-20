# Recursive Data Binding and Single Evaluation

Status: B2.2a independently approved; implementation pending.
Parent: `structured-element-projection-plan.md`, B2.2.
Starting checkpoint: `18b1e76`.

## Purpose and observed boundary

The recursive interpreter already records lexical definitions and their frozen
contexts. The public vocabulary currently registers a binding as a zero-product
event. `consume_bindings` accounts for control/address/effect uses, but not data
evaluation. Consequently, GroupNorm's `v = cast(x[bx, j]) - shift[0]`, used by
both `centered_row[0, j] = v` and `squares[0, j] = v * v`, remains a local gap.
Inlining the expression at both stores would double its evaluation and would
not preserve a captured load across a later write.

This change gives the existing binding invocation its real work products and
connects its consumers. It does not add another structural interpreter, perform
global candidate-writer proofs, or use source names as dynamic identities.

### Reviewed implementation slices

B2.2a implements occurrence/witness identity, event lifecycle, actual computed
values or global loads, literals/aliases, lexical children, and same-coordinate
operand links. The frozen no-affine GroupNorm binding above belongs to this
slice: subtraction naturally produces a captured result. A planned-IR probe
confirmed it is the only lexical binding in that case; only an end-to-end run
can establish that the complete case is recovered.

B2.2b covers a pure on-chip load with no computation that naturally creates a
new value. Its target-version representation requires a separate read-only
probe and reviewed contract before implementation. B2.2a does not claim this
case is supported. B2.3 quotient images remain a separate work item.

## Single chain and internal contracts

1. Interpret the statement tree once, as today.
2. Inspect interpreted invocation snapshots and their `BindingOutput` witnesses
   to classify uses. Inspect expression operands, not control flow again.
3. Hydrate bindings and ordinary leaves in the existing recursive order.
4. Aggregate element coordinates and project source products in that same order.
5. Use the existing ordinary dependency, Program and report consumers.

Use three internal records, colocated with the existing definition contracts:

| Record | Contents and ownership |
| --- | --- |
| Definition occurrence | Invocation token, original variable, immutable definition witness, source, effective domain, data/address/control use roles. |
| Produced value | Occurrence token, typed opaque symbol, logical buffer or inline scalar, producer event/product keys, capture-time access facts. |
| Value use | Consumer event/product key, exact occurrence token and witness, operand slot, coordinate correspondence. |

Assign invocation tokens during an identity-only traversal of the interpreted
tree; do not derive them from `SourceRef`, printed variable names or expression
equality. Event IDs become available during hydration and are attached then.
Repeated invocations of one source variable must retain distinct entries.
Resolution starts from the consumer's captured definition witness. Ambiguous
or missing ownership remains an explicit localized projection gap, not a
whole-function admission test. Do not silently substitute an equal expression.

`DefinitionProjection` becomes the single opaque-operand registry. Replace its
Var-keyed ownership map with occurrence/witness entries; `for_context` resolves
the definition actually present in that context. An original variable alias
with the same parent witness and dtype reuses its parent's logical value.
An address-only integer binding continues through the existing context path.
Mixed data/address uses retain both views: opaque value for work, original
captured expression for addresses. No arithmetic re-evaluation at a data use.

## Event lifecycle and lexical children

Extend hydration with a binding callback alongside the existing leaf callback.
A binding invocation has exactly one event: reserve, validate/extract its
expression, append products, finish, attach to the binding node, then descend
into its children. Do not additionally register it in the zero-product scope
hook; declaration/block hooks remain product-free. An inline scalar or alias
may have no products, but must have an explicit consumed-value record.

Both statement-form bindings and bindings with lexical bodies use this order.
`ordinary_input.element_region` currently rejects a product-owning node with
children. Replace that specific limitation with ordered projection of the
node's own product group followed by its already interpreted children. Preserve
the original node and occurrence identity in source evidence. Do not move the
definition after its body, duplicate the body's products, or erase child gaps.
Extend the ordinary completion vocabulary for synchronous binding-owned
load/compute products; do not relabel binding events as stores.

## Value work and accesses

Refactor the reusable expression materialization code into one invocation-local
engine in `materialization.py`. The existing global operand extraction,
registered operation counting, access validation and target-store/reduction
construction remain shared helpers. The new API consumes a captured expression
context, effective lanes, existing produced operands and the current output
list; it does not inspect ancestor TIR to infer execution again.

Factor the expression side of `_elementwise` so a binding and a store use the
same workload vocabulary. Keep destination mapping/reduction handling in the
store path. Stores with no data-binding references must retain their existing
workload and access outputs. Do not create a second expression counter.

- Determine the produced logical value's shape from its effective evaluation
  coordinates, not from one selected destination buffer.
- Resolve addresses with the original invocation context. Opaque value symbols
  must never enter index normalization or input-content substitution.
- Use `_element_operand` for physical operands, including on-chip reads already
  supported by the vocabulary. Preserve original storage and source address
  identity in capture-time facts. A compute result is a fresh logical value;
  later writes to its inputs do not overwrite it.
- Global loads are emitted at their definition point, once per actual evaluation.
  Do not share their temporary buffer merely because a later load has the same
  printed buffer name. Existing physical-storage WAR/WAW remain visible.
- Existing produced operands are real inputs to subsequent compute/store
  products, not just substitutions that make arithmetic counts look correct.
- Plain aliases have no new evaluation. Literal scalar values may be inlined
  without artificial work. A source load is not a literal, even if supplied
  input contents make its value known.
- Pure on-chip load captures must preserve the captured version. Before coding
  that case, verify whether the existing neutral/official value representation
  can bind a read version without inventing an extra timed move. If it cannot,
  amend this target contract under review; neither alias mutable storage nor
  introduce an arbitrary copy cost.
- Unknown/effectful expressions retain their source-local diagnostics. This
  work does not declare unknown calls pure or omit unaccounted evaluations.

First implement the already representable same-coordinate element domain.
Selected branches use the interpreter's effective domains. Equal shapes alone
do not establish equal activation or coordinate ownership. Cross-domain value
reuse remains in the parent gap inventory until its target mapping is supplied;
it is not a reason to reject unrelated scopes. Temporal axes remain symbolic.

### Definition-time expression domains versus value-use domains

The old `expression_domains.DefinitionConsumers` gate observes definitions from
`_elementwise` and from `_validate_site/_external_definition_use`. It must not
mistake a use of a produced value for another evaluation of its original
expression. The producer performs the original eager/lazy expression-domain
validation and workload accounting at capture time. Consumers validate their
actual value links, effective domains and coordinates without reevaluating the
producer expression.

Replace the old repeated-evaluation observation only for the exact witness
whose producer and use are both accounted for. Do not disable `observe` globally
or exempt other definitions merely because they appear in a registry. Preserve
the existing protections for unmaterialized or unlinked definitions. A narrower
consumer guard cannot rescue an invalid access at definition time. Conversely,
a valid materialized guarded value can have multiple uses without reexecuting
its guarded expression or triggering the old repeated-evaluation restriction.

## Downstream consumption and reports

`recursive_bindings` must account for data bindings using actual producer/use
records, while retaining its existing control/address/effect accounting. A
binding's data products are consumed through the same source product ledger
as stores. An event with products is not automatically evidence that all uses
were linked. Every active use needs either its value link or its existing
structural/address/effect consumer. Inactive uses stay explicitly inactive.

Expose producer and consumer keys in recursive diagnostics, and preserve them
through ordinary dependency projection. Check the real Program operands and
ordinary consumption records. Binding sources remain report provenance; this
does not create a second public report schema or an alternate analysis mode.

## Retirement in the same implementation

The old group preflight/publish materializer is only used by development tests;
the public recursive path does not call it. Replace, do not keep, that route.

- Remove `prepare_materialization` / `publish_materialization` and the old
  whole-group ownership/materialization records once their tests are migrated.
  The existing global-load/compute/alias/diamond/interleaved positive tests are
  B2.2a acceptance obligations. If an existing positive case actually needs
  B2.2b, retain its test and postpone the affected retirement; do not relabel
  the case as a passing gap-only test or silently drop its capability.
- Retire `DefinitionInventory.prove`, group `candidates`, and their private
  whole-function hazard/one-destination admission machinery. Retain only the
  source-use inventory needed by actual invocation consumers.
- Replace `_parallel`-override test harnesses with the real recursive public
  entry. Preserve tests for single evaluation, alias identity, addresses,
  write-after-capture and workload; do not turn positive tests into gap tests.
- Migrate obsolete global-rejection expectations into semantic outcome checks:
  a later global write is not itself a reason to reject a captured value.
- Bulk retirement of the old structural visitor remains separately reviewed;
  no production fallback to its methods is introduced here.

## Verification and commit gate

Native tests, not dependency-skipped local results, must verify:

1. One load/compute definition used by two stores; exact work once at definition.
2. Alias chains and nested lexical bodies; no duplicate events/products.
3. Two physical inputs with structurally equal printed loads remain distinct.
4. A captured value used after a write; source read/write and value dependencies
   retain the actual order and producer. Test RAW, WAR and WAW consumers.
5. Nonzero lane origins, repeated source/Var with distinct witnesses, inactive
   branches, selected activation and temporal symbolic coordinates.
6. Mixed address/data use and explicitly supplied input contents; no lost load.
7. Unknown/effectful expressions and incomplete child scopes retain diagnostics.
   Also verify invalid definition-time reads cannot borrow a consumer guard,
   and a valid produced guarded value is reused without duplicate evaluation.
8. Real Program/analyze for the frozen no-affine GroupNorm, plus the affine
   case as a diagnostic check. Quotient-image work belongs to B2.3 and must not
   be silently implemented here.
9. Four primary examples retain frozen work/protocol/timing and all reports.
10. Migrated ownership/materialization tests and source/ordinary identity tests.

Independent plan approval precedes code. Independent code review and native
verification precede the commit. Report exact recovered frozen cases, not an
inferred new whole-catalog success count. The unchanged final 273-case scan
and full suite remain mandatory for the parent goal.

## Independent plan review

The reviewer accepted the single-chain design in principle, requested the
explicit B2.2a/B2.2b split and the `DefinitionConsumers` migration contract above,
and confirmed the no-affine GroupNorm input does not depend on B2.2b. The second
review approved B2.2a after these amendments. No implementation is approved for
B2.2b or B2.3 by this review.
