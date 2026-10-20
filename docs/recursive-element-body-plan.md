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

## Launch-domain compatibility preflight

The four-example internal intake probe found a common adapter boundary before
operation collection. GEMM declares `threadIdx.x=256`, `threadIdx.y=1` and
`threadIdx.z=1`. The frame currently rejects any non-x thread axis, whereas the
old entry retains its range and uses x as the nontrivial participant interval.

Bounded correction approved by independent plan and code review:

- Allow y/z in the x-interval vocabulary projection only when both the declared
  axis and effective range are exactly `[0, 1)`.
- Preserve all original axes, ranges and launch metadata in the recursive
  domain. Do not delete source dimensions or multiply work again.
- Select the thread-x axis by tag, not by its position among physical axes.
- Retain a local projection gap for a nontrivial y/z axis; do not linearize it
  into guessed x-thread identities.
- Test nested axes in different declaration orders, x-role selection, singleton
  axis uses in indices, and the nontrivial-y counterexample.
- Rerun the four internal intake probes and record the next boundary honestly;
  successful intake alone is not public end-to-end acceptance.

This preflight does not add an alternative parser, change launch occupancy,
relax WS role/round boundaries or implement B2/B3.

## Implementation checkpoint

B1 and the launch-domain preflight have independent static code-review PASS.
During B1 review, an added counterexample exposed an annotation alias whose
unknown call was not visited by TileLang substitution. Capture now expands and
checks annotation expressions through the same shared expression path, without
creating another definition or changing the control resolver.

Native checks on the pinned TileLang environment:

- B1, recursive definition identity and source scopes: 43 passed.
- B1 plus launch-domain preflight: 22 passed.
- The earlier B1 focused bundle passed 360 tests before the annotation-alias
  correction; it is not acceptance evidence for the final correction.
- Expanded joint native regression, including examples and report tests:
  543 passed in 525.07 seconds, exit code 0, no skips. The five changed
  production/test files have matching SHA-256 hashes locally and remotely.
  Local dependency-limited results are 220 passed and 568 skipped; skipped
  tests are not native validation.

The four-example probe uses default loop classification and only collects
internal vocabulary. It does not invoke the final Program projection or
establish public end-to-end coverage.

| Example | Internal intake result | Next question |
| --- | --- | --- |
| GEMM | Stops at ring-index recognition after 25 events | The slot expression contains an int32/int64 cast chain; establish value-preserving coordinate normalization without discarding arbitrary casts. |
| GQA | Collects 65 products in 167 events | Validate structured projection, protocol relationships and target consumption. |
| GELU | Collects 3 products in 14 events | Validate element projection and target consumption. |
| Sum | Stops at shared-buffer address coverage after 13 events | Inspect serial element-loop classification before attributing the failure to access semantics. |

The public entry still uses the existing traversal. These observations guide
the next reviewed migration slice, not a claim that public coverage increased.

### Follow-up diagnostic results

The actual GEMM numerator is
`Cast("int32", Cast("int64", ki))`, with `ki: int32` and range `[0,128)`.
The existing `dependencies.temporal._affine` returns `(1, 0)` after checking
finite-width arithmetic through `regions._safe`. The vocabulary's older
syntactic `_affine` rejects the casts. Keep the symbolic source expression and
connect the shared value-preserving interpretation; do not strip arbitrary casts
or use range simplification to replace an active iteration variable.

For Sum, a diagnostic-only probe reused the old collector's source-identity
loop classifications: outer `i` is `serial_element`, inner `j` is
`parallel_element`, and the later output loop is `parallel_element`.
With those classifications, recursive intake collected 5 products in 17 events.
This isolates the missing classification hookup. The old collector must not
become a production fallback or a second semantic authority. Production
classification and structured target consumption still require the B2 plan.
