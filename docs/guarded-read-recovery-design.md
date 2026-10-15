# Guarded Global Read Recovery (R1a)

Status: corrective ownership plan, implementation and second frozen results
independently approved for the scoped R1a stage. The first frozen run remains
unaccepted. Byte-exact generated-source comparison is not an acceptance claim.

## Scope and disposition of R0

This is a narrow implementation gate under the semantic coverage recovery plan.
It addresses lazy expression guards on global reads, not arbitrary branches,
partial shared updates or selected shared reads. R0's state/update investigations
remain open for R2. Selected on-chip reads require a separate R1b design: scalar
definition-site participation and explicit transfer costs are not yet proved.

Primary unchanged catalog targets are `all-edge-f16-2x8192x64`,
`any-edge-f16-2x8192x64`, and `count_nonzero-edge-f16-2x8192x64`.
The original TIR and a newly captured `all-edge` planned TIR initialize 256 lanes and, for each of two leading positions,
evaluates `if_then_else(j < 64, cast(x[lead, bx, j]), identity)`.
The load and cast execute on 64 lanes; the surrounding comparison/selection and
final reduction retain their own domains. No kernel-name dispatch is introduced.
The planned all-edge module-script digest (not the saved PrimFunc-script digest) is
`1fd6ebc93b952a44b450019e281e7cef94e34a28f25a57b26eb82df157ec9970`.
Saved catalog `kernel.tir.txt` files are original PrimFuncs, not planned snapshots;
the other cases must also be checked against the actual captured analysis input.

## Normalized interpretation

Add an expression-domain helper under `semantics/`, with central occurrence and
interval records in `contracts.py`. Walk expression occurrences before merging
identical BufferLoads. Lazy `tirx.if_then_else` evaluates its condition in the
parent domain, then its arms under the condition and its negation. `Select`
retains eager operand evaluation; it must not supply bounds proof for its arms.
Definition-time substitution remains owned by ExpressionContext. Occurrences
must be inspected before simplification can erase eager operands. Add an explicit
evaluation-preserving substitution option, retaining unsimplified binding/scalar
definitions in the existing state maps; normal scalar consumers still request
the existing simplification. Do not introduce a second variable table. Expand
the captured expression with evaluation structure retained, validate its loads,
and use the same occurrence identity for work weights. A constant eager Select
must not hide an invalid read; a constant lazy arm may be pruned.

Binding provenance is a mandatory gate, not an inferred optimization. Each
captured binding/scalar definition retains an immutable witness: its expanded
evaluation-preserving expression, definition-time ranges, temporal-loop and
physical actor/thread/predicate scope, and referenced parent
definition witnesses. This is provenance attached to the existing context, not
another value resolver. For an activated expression, follow only reachable
definition witnesses, following references before lazy-arm pruning. A definition
referenced only in a dead arm still executed at its definition site; an empty
use-domain union must fail comparison with a nonempty definition domain.
Prove that every read and arithmetic subexpression from
each definition has the same execution-domain union in the consuming expression
and the same relevant lane ranges and execution scope. A definition outside a
temporal loop cannot be charged once per loop iteration. Missing nonzero-work
definition scope is refused. Otherwise refuse the conversion. In
particular, `let t = x[j]` or `let t = j*2` outside a lazy guard cannot be moved
inside it by substitution. Zero-work literal/variable aliases do not introduce
work. Missing definition provenance for a substituted data/work expression is
not permission to assume use-site execution. Branch merges or invalidation
which cannot preserve a unique witness mark it unavailable for this gate.

The first admitted domain is a finite interval of one existing zero-based
logical lane. Guards may be constant, a lane compared with an integer constant,
negation or conjunction of such comparisons. Intersections and unions preserve
exact integer endpoints. Repeated uses of one expression use the union of their
execution domains, not the sum. Do not enumerate individual lanes or CTAs.
Independent guards on multiple lane axes, unresolved data-dependent operation
domains and non-interval conditions remain unsupported in this new path.

To avoid broadening this change to existing conditional programs, activate the
new domain-aware conversion only when a global read cannot be proved in bounds
on the original domain and is protected by a lazy expression guard. Previously
supported expressions retain their existing cost path. The raw occurrence
validation must reject an eager invalid read even when later simplification
would remove it; this is an intentional safety correction, not a coverage gain.
All reachable reads in an
activated expression must still pass validation; an unguarded or eager invalid
read is not rescued by another guarded occurrence of the same buffer.

## Read projection

For an admitted global read:

1. Prove the active read domain is a nonempty zero-origin prefix of a logical
   lane. Suffix/interior slices are not supported by this first target mapping.
2. Use a fresh expression context with that lane range narrowed. Preserve all
   other bindings; never modify the enclosing statement's lane range.
   Rebuild the analyzer with final range overrides rather than rebinding a
   range already installed by `fork()`; add a tested context-fork interface for
   this operation.
3. Run existing address bounds, contiguous footprint and tensor-slice proofs on
   that active domain. Failure remains a refusal, even if the guard is known.
4. Create a compact synthetic register tile containing only the valid loaded
   values. The official copy uses its actual shape (64 here), not a padded
   256-element transfer with only useful bytes reduced.
5. Preserve the guard and active participation in the source AccessFact and
   ValueProjection. Keep different guarded occurrences distinct until their
   equivalence has been proved. Existing source/storage identities are retained.
6. The arithmetic output retains the original full lane shape. Its mapped
   operand records the compact source projection and guard; it must not imply
   the compact source is valid outside the guard. Input mapping is not used as
   proof of bounds or initialization; those proofs are adapter-owned.

No synthetic fill operation is added merely to initialize a compact input.
The source conditional already defines the output value on inactive lanes, and
its select/comparison operations remain counted. Source expression semantics
must establish that initialization; TileSight is not a numerical evaluator.
Any non-global BufferLoad with a non-full expression execution domain is refused
in R1a, even if its storage is fully initialized. This keeps selected/guarded
on-chip traffic and participation out of this gate. Full-domain existing reads
continue through the established contracts.

Independently approved code-review amendment: the actual targets flatten the two
serial leading positions together with 256 logical lanes. This invokes an
implicit min/max/add accumulation before the explicit final tile reduction.
Support only a top-level binary add/min/max (including the verified min_nan and
max_nan spellings), with one exact target read at the store indices and a
target-free other operand. Extraction returns the existing other operand, not
a reconstructed expression. After validating original reads and definition
domains, construct a terms-only occurrence graph and prove that every retained
subexpression has the same evaluation-domain union. Its inputs exclude the
accumulator; the reduction retains the accumulator read and update.
Conditional combiners that synthesize new expressions remain refused in R1a.

Explicit BufferLoad predicates require their own evaluation proof. In this
gate only absent or literal-true predicates are accepted; do not simplify a
predicate to true before inspecting it, since doing so can erase data reads.

## Work counting

Reuse the existing arithmetic vocabulary and unique-expression graph. Add an
optional execution-weight lookup to `_count_ops`; default behavior is unchanged.
Within the admitted expression, each unique operation is weighted by its exact
domain cardinality divided by the enclosing output lane count. For example,
the guarded cast has count 64/256 per output element, while an unconditional
select has count 1. Distinct operation classes are not scaled together.

Common-subexpression reuse is based on the union of execution intervals.
Multiply/add fusion is allowed only when their execution weights agree and the
existing single-use rule holds; remove the fused multiply's weighted count,
not an unconditional unit. An operation in an unsupported conditional domain
causes refusal rather than an unproved workload estimate. Constants and reads
do not themselves add arithmetic work.

## Target consumption and reporting

The emitted path remains KernelBuilder/Program/analyze. A compact global copy
must produce the expected payload/executed bytes; arithmetic specs must contain
the weighted cast and full-domain outer work; reduction width remains 256.
The source load must remain attributed to the original tensor and statement.
No cache coefficient, latency coefficient, scheduler or runtime identity change.
Source references identify the owning normalized element store, as in the
existing pipeline; they do not newly identify the precise binding statement
from which an expanded subexpression originated. Definition witnesses preserve
evaluation scope and parent relationships for validation, not cross-layer IDs.

Report access predicates, active lanes and projection through the existing
AccessFact payload. Verify mapped input cardinality does not silently propagate
a reduced valid range to the full conditional output. Interpret traffic through
its knownness API: a numeric zero in a field marked unknown is not zero traffic.

## Verification and rejection boundaries

- Positive source tests: prefix guard, nested guards, constant arm, cast inside
  the guard, repeated expression both guarded and unguarded but in bounds.
- Negative controls: eager Select with out-of-bounds arm; one guarded and one
  unguarded invalid load; data-dependent bounds; unsupported multidimensional
  guard; interior/suffix access; unsupported index relation; parent-context leak.
- Definition-site negatives: a load/cast or multiply defined before a protecting
  guard but used inside it, including a private-scalar assignment. Positive:
  the guard is inside the definition and consumption preserves its domain.
- Count checks: 64 loads/casts versus 256 outer comparisons/selects and reduction
  lanes; deduplicated expressions use domain union; FMA weighting is preserved.
  CSE/weight tests include a separate guarded-OOB read so that they activate this
  path: overlapping [0,32)/[0,64) uses have union 64, and guarded/unconditional
  valid reuse has union 256. Test distinct maps from the same source separately.
- Official target tests: inspect bytes, operation specs, reader/writer identity,
  serial ordering and periodic dependency behavior for the generic mapping.
- End-to-end: the three fixed cases must complete and their source facts and
  consumed costs must agree. A later blocker is recorded, not silently fixed
  outside this design. Review any required scope expansion first.
- Run full product tests, five example report bundles, synthetic joint tests,
  and the full fixed 273-case scan. Preserve the 127 baseline successes and
  independently review any numerical/semantic differences before acceptance.
- Independent code and results review after implementation. Freeze the accepted
  stage before beginning R1b. No commit or push is included in this request.

## Expected files

`semantics/contracts.py`: expression occurrences and finite-domain records.
`semantics/expression_domains.py`: occurrence traversal and interval proofs.
`semantics/analyze.py`: guarded global read integration and context isolation.
`semantics/operations.py`: optional domain-aware arithmetic weights.
`semantics/context.py`: evaluation-preserving substitution and fresh range overrides.
It also preserves immutable definition witnesses and invalidates unavailable
witnesses on state merge. Definition-domain mismatch remains a refusal; no
hoisting/reordering or general definition-site operation emission is added.
Tests: focused expression-domain, access-projection and target-consumption tests;
extend existing suites rather than introducing a parallel semantic pipeline.
Only adjust access validators if the existing projection contract cannot express
the proved compact producer; such adjustment requires explicit review.

## Implementation review

Independent review found and resolved four defects before source freeze:
explicit load predicates could lose reads during simplification; scalar branch
merges could discard nonzero-work definition witnesses; dead lazy edges could
affect FMA use counts; and accumulator extraction reused the wrong expression
graph. Predicate checks also precede private-scalar/known-content substitution;
known-content substitution requires original bounds proof. Lexical scopes
preserve absent witness entries rather than manufacturing missing definitions.

The corrected focused suite has 34 passing tests, including all three unchanged
catalog cases. The reviewer independently ran 31 focused tests (the three
catalog tests excluded) and approved code freeze. Full product, example and
catalog results require a separate read-only acceptance review.

### Definition ownership corrective gate

The first frozen run recovered the three catalog targets but failed result
review: a guarded binding shared by two normalized stores was emitted twice.
Its frozen source and results are retained without repair. This counterexample
is independent of the three single-consumer target cases.

A separately reviewed correction records consumers of immutable nonzero-work
definition witnesses, including transitive parents. If guarded conversion uses
a witness also consumed by another element statement or by call/control/address/
predicate expressions, analysis refuses in either ordering. Repeated use inside
one element statement remains eligible for expression-level CSE. Binding aliases
are parent links, not consumers. Legacy-only uses are recorded without new
domain parsing or refusals. Strong references prevent witness identity reuse.
This deliberately excludes shared-definition emission; it does not implement
cross-statement CSE or duplicate loads as a substitute for shared ownership.

The corrected suite has 47 passing focused tests, including the three catalog
cases. Independent code re-review ran 44 focused tests with the three catalog
tests excluded. A new frozen full acceptance is required.

## Second frozen result review

The required second run completed on 2026-10-15 and passed independent scoped
result review: 396 tests passed, two historical observation-version checks
skipped, all five examples completed, and the fixed catalog reached 130
complete / 137 refused / six construction failures. Exactly the three intended
cases recovered; all 127 prior successful estimates remained unchanged.

All 406 frozen file hashes remained unchanged. Strict successful-report
comparison retained one generated CUDA digest mismatch, explained independently
for that exact pair by identical-address scratch-pointer naming. It is not
silently waived for runtime observation matching. See [validation](validation.md)
for timing, identities, comparison limits and joint-test scope. This closes R1a,
not the remaining R1b selected-read or R2 partial-state design gates.
