# Ring Coordinate Interpretation

Status: independently reviewed; approved for implementation.

## Observed integration gap

Recursive GEMM intake retains the slot expression
`Cast(int32, Cast(int64, ki)) % 3`, where `ki` has range `[0,128)`.
The operation vocabulary's syntactic affine parser rejects it. The existing
`dependencies.temporal._affine` returns `(1,0)` using the shared finite-width
arithmetic checks. The relation is available but not consumed.

## Bounded change

Connect `_Walker._on_chip` ring-slot coefficient extraction to that shared
single-coordinate interpretation. Keep the existing slot modulus, innermost
temporal-axis identity and unit-coefficient contract. No kernel-name special
case, cast removal, new arithmetic solver or source traversal is introduced.

- Check all original integer intermediates through the existing helper.
  Do not check only a candidate after symbolic simplification has potentially
  removed an intermediate conversion or overflow. Preserve and validate the
  original alias-expanded expression before accepting normalized coefficients.
- Preserve the original AccessFact expressions and variable identities.
- Do not change `ExpressionContext.symbolic` or substitute an active temporal
  coordinate with its range minimum, including singleton loops.
- Do not change unrelated multi-variable uses of the old vocabulary affine
  helper in this slice.
- A noninterpretable slot retains its diagnostic. This slice does not claim
  support for arbitrary ring mappings or change barrier/queue dependencies.
- With no active temporal axis, retain a diagnostic instead of indexing an
  empty loop stack.

## Verification

Use actual operation-vocabulary copy operands through the recursive intake:
plain and safely widened/narrowed coordinates, constant slot offsets, singleton
active loops, and wrong-axis/nonunit-coefficient counterexamples. Test unsafe
narrowing, signedness, floating conversion and unavailable bounds without
declaring the input kernel invalid. Existing supported slot forms must retain
their operation count and ring offset.

Repeat GEMM internal intake and record the next actual boundary; intake success
does not establish Program/analyze acceptance. Run queue/barrier, recurrence,
expression-domain and four-example regressions, then independent code review
before commit.

Serial element-loop classification and structured element-body projection
remain separate B2 work under `recursive-element-body-plan.md`.
