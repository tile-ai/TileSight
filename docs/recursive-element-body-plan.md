# Structured Element Bodies and Definition Capture

Status: independently reviewed; B1 approved for implementation.
Parent: `recursive-element-projection-plan.md`, slice B.

## End state

The recursive interpreter owns structure, branch selection and lexical state.
Vocabulary consumes its snapshots. Element projection consumes the resulting
products and domains. Neither stage reparses source control flow.

Remove the old `_flatten`/`_parallel` traversal at public cutover. Do not keep a
per-kernel fallback or use the old traversal as a second semantic authority.
Preserve WS role/round restrictions and localized unknown-operation diagnostics.

## B1: separate definition capture from control interpretation

### Observed mismatch

`recursive.bind` currently calls `domains.resolve`, whose safe-value predicate
is designed for integer/control expressions. Ordinary floating-point lexical
values can therefore be marked uninterpreted before the operation vocabulary
sees them. `ExpressionContext.bind_value` already creates immutable definition
witnesses, preserves parent definitions and retains symbolic temporal values.

### Contract

Introduce one shared definition-capture helper, used by the recursive binder.
It records a value without declaring that value to be a constant, index or
branch selector.

1. Expand existing bindings through the shared evaluation-preserving expansion
   path. Preserve original load-index and load-predicate validation, and
   unknown private-state handling. Do not simplify away unchecked loads.
2. Retain floating-point/data expressions symbolically. Scalar calls must use
   the central `pure_value_call` classification, not a second function list.
   Collective, address, effectful and unknown calls retain a localized binding
   gap and their original expression/effect evidence.
   Inspect the complete original and expanded expression, including aliases,
   load indices/predicates and call annotations; a pure root is not sufficient.
3. Bind once with the original expression as provenance and `scope_for(domain)`.
   The returned `BindingOutput` is the actual stored witness, not a reconstructed
   equivalent. Later hydration never calls `bind_value` again.
4. Keep `resolve`/`constant` unchanged for conditions, loop bounds, addresses
   and other consumers that need a proven value. Successful capture is not
   successful control interpretation or a work-counting claim.
5. Pointer bindings retain the existing explicit escape/provenance boundary;
   this slice does not add alias interpretation.
6. Do not materialize or price a definition here. Existing workload extraction
   and definition-domain validation remain authoritative until B2 is reviewed.

Capture can preserve an arithmetic expression that is not an admissible control
expression. This is intentional: consuming that expression as control still
uses the control resolver. Unknown operations must not gain purity simply
because their return dtype is scalar.

### Native acceptance

- Float literal/arithmetic, floating BufferLoad and registered pure value calls
  receive a real definition witness; aliases retain parent identity.
- Integer/control conditions still use the original safe interpretation rules.
- Unsafe original load indices/predicates and unknown private state do not
  disappear after substitution, including explicitly supplied buffer contents.
- Collective/effectful/unknown calls do not produce an ordinary pure definition.
  Their source and effect diagnostics survive hydration.
- Temporal coordinates remain symbolic, including one-trip axes.
- Actual vocabulary consumes a same-domain definition through the recursive
  source path without entering `_stmt`, `_if`, `_for`, `_flatten` or rebinding.
  This positive workload check is restricted to one terminal consumer, with no
  intervening memory write or effect. Existing expression-local CSE is not a
  whole-definition ownership solution.
- Definition capture itself emits no additional work; source products still
  account for the expression under the existing counting contract.
- Existing definition ownership, scalar recurrence, source, queue/barrier and
  four-example tests remain passing.

B1 is the only slice submitted for implementation approval in this revision.
Repeated consumers and a captured memory value used after a write/effect are
not complete workload/value-version consumers in B1. Tests retain their
capture/witness identity but must not certify their emitted work or reaching
values. These are explicit B2 materialization obligations before public
cutover, not permission to publish a complete result from B1's internal seam.

## B2: project structured element bodies without inventing tile order

The next concrete plan must cover these distinctions before implementation:

- A declared parallel element domain, a serial element reduction domain and a
  temporal loop are not interchangeable. Classification must reuse interpreted
  axis metadata; projection cannot infer it by flattening descendant syntax.
- A sequence of stores may be lifted only with a defined lane/dependency
  contract. Per-lane execution order is not automatically whole-tile completion
  order. Preserve inter-store RAW/WAR/WAW and any carried state.
- A coherent CTA/temporal branch selects execution cases. An element/thread
  predicate selects participating work. Their projections and counting bases
  differ; do not clone full work for each narrowed domain.
- Each removed element wrapper declares consumed axes. Retain source
  definitions, effect-only scopes and local diagnostics when composing children.
- Reused lexical data values require one definition owner and explicit operand
  references. Existing materialization helpers must consume recursive witnesses
  and use records, not run another binding/branch interpreter.

The current `case_cover_not_exact` at physical scope export and
`varying_loop_region_not_closed` at temporal closure remain tracked integration
gaps. Diagnose and review their fixes in the relevant structure/closure slice;
do not hide them to make element projection appear complete.

## B3/C: single public path and retirement

After B2, review the complete recursive-to-neutral mapping, conditional target
selection and reaching-write identities. Then replace `walker.walk` plus
source replay with collection from the recursive result. Delete the replaced
structural visitors and scalar merge/replay call sites.

Acceptance includes actual Program/analyze consumption, four primary examples,
all previously complete frozen-catalog cases and the final full-catalog
comparison. Internal seam tests alone cannot establish public coverage.

## Independent review

B1 received PASS after clarifying that capture does not solve multi-consumer
materialization or memory-value versioning. The positive workload fixture is
restricted to one same-domain terminal consumer without intervening writes or
effects. Complete original/expanded-expression call classification is required.
B2/B3 remain unapproved for implementation.
