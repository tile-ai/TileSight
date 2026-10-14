# Structured semantic analysis plan

Status: Steps 1 and 2a accepted after independent review and catalog comparison.
This plan separates structural extraction, contextual interpretation,
and TileSight emission while retaining one semantic analysis implementation.

## Baseline and scope

Development starts from adapter commit
`f49143189804f8c1864e506fee53d7037b10078d` on branch
`refactor/structured-semantics`, with TileSight pinned to
`75428c41b7a1127497151a3db4316a1223d342cf`.
The input remains the IR captured after TileLang `PipelinePlanning`.
The output remains the official `KernelBuilder` / `Program` representation,
consumed by `analyze()`. Device launch facts continue through the existing
capture interface. This work does not restore a high-IR path, introduce a
second parser, or replace Program analysis with a custom scheduler.

The fixed TileOPs catalog contains 273 cases at TileOPs commit
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`. The baseline scan using TileLang
0.1.12 completed with 148 latency results, 119 refusals, and 6 build failures.
These are case counts, not counts of supported operators. The baseline receipt,
per-case results, and environment identity must accompany comparisons; results
from different compiler environments must not be presented as regressions.

The immediate scope is the common interpretation of structure, conditions,
indices, thread participation, accesses, and tile operations. Refactor related
code as part of this work, rather than adding more independent special cases.
The scan identifies the following first blockers for planning:

| Category | Cases | Treatment |
|---|---:|---|
| Index and access representation | 45 | Shared context and access contracts |
| Conditional structure | 22 | Structured branches and scoped state |
| Parallel and thread participation | 10 | Explicit execution domains |
| Operation and math semantics | 12 | Central rules with explicit effects |
| Layout and type conversion | 9 | Preserve facts and check target support |
| Symbolic and context-dependent workload | 4 | Separate follow-up fixes |
| Device kernel ownership | 14 | Outside this refactor |
| Failures surfaced by backend analysis | 2 | Separate diagnosis and fixes |
| Lowering and construction failures | 7 | Outside this refactor |

The first five categories total 98 cases. They guide test selection, not a
promise that all 98 will become supported. Removing one blocker may expose
another, including limits of the official Program interface. Known kernel
errors remain failures; do not replace their configurations to inflate coverage.

## Analysis stages

```text
Planned TIR
  -> structural tree with expressions and source references
  -> recursive contextual interpretation
  -> semantic operations, accesses, workload, and state relations
  -> target capability checks and Program emission
  -> official TileSight analysis and existing report paths
```

### Structural extraction

Represent sequences, loops, branches, and operation sites explicitly. Retain
declarations, lexical bindings, attributes, and thread bindings in their scopes.
Preserve loop bounds, conditions, and index expressions without prematurely
selecting branches or compressing accesses into rectangular tiles.

Each node has a deterministic identity within the captured function and a
source reference to its TIR location. Python spans are supplementary when
available. These identifiers provide traceability within a snapshot; they do
not claim cross-lowering correspondence. An operation site records its call or
store syntax; its effects and workload are interpreted in the next stage.

### Contextual interpretation

Use one expression and context service for conditions, indices, and workload.
The context distinguishes scalar bindings, CTA coordinates, temporal loop
domains, logical element domains, physical thread domains, path predicates,
buffer aliases, and state versions. Do not infer these roles from variable or
kernel names.

Process outer scopes before their children, with explicit exit-state handling:

| Structure | Interpretation and exit |
|---|---|
| Sequence | Visit in source order; each child receives the preceding exit state. Source order alone does not impose completion order on asynchronous operations. |
| Loop | Resolve bounds under the parent context, bind its domain, visit the body, and summarize iteration-carried state and exits. Preserve symbolic recurrences when exact evaluation is unnecessary. |
| Branch | Fork contexts using parent predicate intersected with the condition or its negation; merge exits conditionally without leaking assignments between arms. |
| Operation | Resolve inputs, access relations, participation, workload, and state effects under the accumulated context. |

Nested thread predicates intersect the current thread domain, not the full CTA.
A thread-dependent branch is not automatically warp specialization: retain its
participation semantics first, and infer roles only from supported structure.
Logical element iterations and physical threads must not be counted twice.

Do not rebuild graphs per thread, loop iteration, or CTA. Preserve symbolic
domains and use the existing work-group mechanisms where supported. Do not
expand the separate context-dependent workload project under this refactor.

Unknown tensor contents matter only when required to determine structure,
workload, relevant accesses, or dependencies. Accept explicit input bindings
through the existing interface. If necessary facts remain unresolved, refuse
with the expression and missing inputs; do not silently assume a branch or a
workload. A finite domain with unsupported target representation is a different
failure from an unknown value.

### Access and operation contracts

Keep source buffer identity, storage scope, alias relation, index mapping,
execution domain, access predicate, dtype, access mode, and value version
together. Conditional writes preserve the old value on the unselected path.
Track RAW, WAR, WAW, and iteration-carried relations as justified by these facts;
do not manufacture dependencies from spelling or discard them to satisfy the
backend.

Distinguish executed access count, unique footprint, cache reuse identity, and
useful versus executed arithmetic. A masked operation does not justify scaling
all resource costs by the same fraction. Noncontiguous or overlapping views
must not silently become independent tensors with invented cache identities.

Operation rules declare supported syntax, operand roles, effects, workload
rules, and rejection conditions. Retain the existing supported operations first;
add new families only with their own semantic and target-support tests. Unknown
calls with possible effects must not disappear as empty synchronization fences.

### Program emission and inference ownership

The normalized semantic result is the only input to target reduction. The
emitter must not reinterpret raw TIR or maintain a second branch evaluator.
TileSight remains responsible for timing, cache analysis, and scheduling.

The normalized relation contract must retain the following information across
`program.py` and `emit.py`, rather than reducing every relation to an untyped
`(source, target, distance)` tuple:

| Field | Required meaning |
|---|---|
| Endpoints | Stable source and target operation IDs, with issue/start or completion event kinds |
| Iteration | Owning loop scope and iteration distance; reject unsupported cross-scope relations |
| Delay | Required lag, its units and evidence, or an explicit default-completion rule; never invent a cost |
| Kind | RAW, WAR, WAW, carried state, issue order, synchronization, or storage reuse |
| Applicability | Owning structural scope, path predicate and participation domain |
| Ownership | Proven by the adapter, represented by declarations for official inference, or explicitly emitted |
| Provenance | Source node references and the rule that established the relation |

Event kinds are semantic distinctions, not new timing estimates. Preserve them
until a documented target transformation can express them. If the official
interface cannot represent the required event, condition, lag, or scope, return
a target-capability refusal. Tests must inspect the emitted relation, not only
its existence. Step 1 moves the existing tuple representation unchanged; later
steps replace it with this contract, with no claim that the move alone fixes
its expressiveness.

Before emitting additional relations, classify them as supplied explicitly,
represented by buffer/state declarations, or inferred by TileSight. Explicit
constraints supplement rather than disable official inference. Test the
combined graph for representative cases; do not assume duplicate constraints
or a new buffer name resolves a semantic conflict.

| Relation | Adapter proof | Official inference and explicit supplementation | Conflict exit |
|---|---|---|---|
| Same-iteration value flow | Resolve read/write identities, overlap and unique reaching writer | Use official ordinary-buffer flow only where its writer assumptions hold; add only independently justified missing constraints | Refuse if ordinary-buffer inference would select the wrong writer |
| Carried state and multiple writes | Identify versions, initial state and loop distance for register or shared storage | Use supported carried declarations and explicit relations where representable; retain physical storage identity separately | Do not use `window_offset` as a data-dependence substitute; refuse unsupported versioning |
| Shared slots and multiple consumers | Establish acquisition, reuse distance and all consumers that must release a slot | Use official lifetime/slot rules only after proving they cover every consumer; supplement supported release constraints | Refuse if safe reuse cannot be expressed without changing the storage contract |
| Actor issue order | Prove the participating thread domain and required issue sequence | Delegate supported actor issue ordering; emit completion order only when source semantics require it | Do not turn issue order into completion order or group incompatible roles |
| Engine resource order | Resolve each operation's engine and the resulting actor resource usage | Account for the engine-induced fixed ordering generated by the official builder | Refuse incompatible actor/resource declarations; do not assume an explicit edge removes automatic order |
| Explicit synchronization | Prove participants, events, generations and scope | Emit supported event relations in addition to applicable inferred flow | Refuse unrepresentable synchronization; never delete conflicting automatic edges to obtain a result |

Different logical versions are not automatically different physical buffers or
cache objects. Explicit edges cannot remove incorrect automatic edges. A
conflict requires a faithful declaration change or a refusal, not a weaker graph.

Move copy-mechanism selection currently performed in `emit._engine()` into the
semantic/target-normalization stage. Record evidence and any retained inference
there. The emitter consumes a resolved mechanism; it must not independently
guess a per-copy mechanism from kernel-wide instruction families. Preserve the
current behavior during Step 1 and test any later mechanism changes explicitly.

The current official access interface has representational limits. A known
gather or strided relation does not automatically become a supported Program
access. Preserve the semantic result and issue a target-capability refusal
when it cannot be represented faithfully. Do not fork or patch TileSight in
this work.

## Proposed module boundaries

Keep the public `translate()` entry point as a thin orchestrator. Move related
implementation into a small `semantics/` package under `tilesight_for_tilelang`:

| File | Responsibility |
|---|---|
| `contracts.py` | Tree, context, access, effect, and normalized result definitions |
| `structure.py` | TIR traversal and source references without semantic flattening |
| `context.py` | Shared expression evaluation, domains, scoped state and joins |
| `operations.py` | Operation mapping and effect/workload rules |
| `analyze.py` | Recursive interpretation and normalized semantic result |
| `program.py` | Reduction to the neutral tile representation consumed by `emit.py` |

Move existing neutral dataclasses into the central contracts module rather than
duplicating them. Avoid a configurable plugin framework or generic compiler
infrastructure. Update imports without changing public profile APIs. Reports,
diagnoses, and joint analysis must consume the same emitted Program and its
provenance, not run an alternative translation.

## Implementation and review gates

| Step | Deliverable | Gate before proceeding |
|---|---|---|
| 0 | Independent review of this plan; fixed baseline receipt and test results | Resolve design blockers; record known baseline failures separately |
| 1 | Central contracts and behavior-preserving module extraction | Existing supported cases retain results; import and API tests pass |
| 2 | Structural tree and shared scoped context | Nested sequence/loop/branch tests; stable source references; no branch-state leakage |
| 3 | Unified accesses, participation and existing operation rules | Index, mask, alias, counting, state and effect tests; no silent dropping of calls |
| 4 | Program reduction and integration | Official inference/explicit relation tests; model, joint and reports consume one result |
| 5 | Targeted case recovery and full fixed-catalog scan | Per-case comparison, explained numerical changes, final independent review |

Each step receives an independent implementation review before the next step.
During migration, replace one responsibility at a time; do not keep the old
parser callable as a permanent oracle. Compare with frozen baseline artifacts
and independent expected semantics. Any broadened scope requires an explicit
plan update and review.

Step 2 is split into two reviewable batches. Step 2a extracts the structural
tree, routes recursive traversal through it, and centralizes the existing
expression evaluator without changing interpretation. Step 2b introduces scoped
branch state, thread-domain intersection and loop exit handling. Complete the
Step 2a parity checks before changing these semantics. Source references must
subsequently propagate to normalized operations; collecting them on tree nodes
alone does not complete provenance integration.

## Validation and acceptance

Permanent tests must cover nested thread predicates, branch-local assignments
and merges, loop-local bindings, carried values, overlapping accesses, repeated
reads, masked writes, logical-versus-physical participation, effectful calls,
and unsupported Program representations. Test properties and expected facts,
not only final latency or equality to the old parser.

Include the observed shared-state recurrence (initialize shared state outside
the loop, read it, then update it for the next iteration) in storage-neutral
carried-state contract tests. Its end-to-end kernel repair remains a separate
case-level task; its location among backend-surfaced failures must not cause
the new semantic contract to recognize only register-carried state.

For GEMM, GQA, GELU, and Sum, verify the model entry point and generated JSON,
HTML, CSV, and Perfetto outputs supported by the current release. Verify the
joint path with valid existing observations and its rejection of mismatched
observations. Reuse observations only when capture identity still matches; an
unavailable valid observation is an outstanding validation item, not a pass.
Do not collect GPU measurements merely to test this structural refactor.

Run `python -m pytest tests` and the fixed catalog through
`python -m tools.tileops_cases.run coverage` in the recorded environment.
Compare all 273 statuses and all previously successful cases. No unexplained
loss of coverage, dependency, workload, provenance, or report fields is
acceptable. Numerical corrections require semantic evidence and a documented
reason before expectations change. Performance checks record parser time on
the same inputs and environment, including checks against iteration-sized
graph expansion.

Separate refactor regressions from baseline failures. Baseline failures do not
become passing tests by deletion, broad exception handling, or relaxed checks.
Publish one current validation summary with the fixed versions and test scope;
keep detailed run artifacts outside the design documentation.

## Temporary development guards

Follow the `dev_guard` convention in [Development](../CONTRIBUTING.md#temporary-development-guards).
Temporary snapshot parity checks belong in `tests/dev_guards/`, use
`test_dev_guard_*` functions and `dev_guard_*` helpers, and declare purpose,
protected step, and removal or promotion criteria. Permanent semantic tests
belong in the regular suite. Production validation is not disposable.

Before release, review every `dev_guard` occurrence and remove obsolete checks
or promote useful ones. This is a reviewed cleanup, not a bulk deletion rule.

## Completion status

- Design re-review approved Step 0/1 after the relation contract and inference
  responsibilities were clarified.
- Step 0 baseline tests: 32 passed and 2 skipped on TileLang 0.1.12. The fixed
  catalog baseline remains 148 complete, 119 refused, and 6 build failures.
- Step 1 moves the seven existing neutral contract classes into
  `semantics/contracts.py`, retaining import aliases in `translate.py`.
  `api.py` and `emit.py` now import the central definitions directly. No class
  fields or analysis rules change. Temporary source-parity guards and permanent
  basic contract tests were added.
- Step 1 tests: 37 passed and 2 skipped in 24.48 seconds on the same remote
  environment; 17 passed and 22 dependency-related skips on Windows. The remote
  baseline took 24.29 seconds; these suite times are not a parser benchmark.
- Independent implementation review passed: all seven moved class definitions
  are identical to the baseline, and compatibility imports reference the same
  objects. Import-path checks must select this checkout's `src`, not an
  independently installed distribution.
- The two remote skips are joint-adoption tests whose recorded observation uses
  another TileLang version. They do not constitute successful joint validation.
- Step 1 catalog comparison completed: all 273 case identities, statuses,
  refusal categories and residency values match. Of the 148 complete cases,
  147 latencies match exactly. Adaptive average pooling changed from
  0.5280804477064078 to 0.5280775303936007 microseconds (approximately 0.00055%).
  The user accepted this numerical difference as non-blocking; its cause has
  not been established. Step 1 is accepted.
- Step 2a adds `SourceRef` and `StatementNode`, a structure extractor and the
  shared `ExpressionContext`. The main statement recursion and elementwise
  flattening now consume tree children. Independent code review passed; it
  confirmed that the expression evaluator is unchanged apart from its name.
  Remote tests passed with 45 passed and 2 observation-version skips in 24.25
  seconds. Windows tests passed with 22 passed and 25 dependency-related skips.
- Step 2a retains existing interpretation in helper recognizers, block init and
  block predicates. Branch state merging, nested thread-domain intersection,
  loop exits and propagation of source references to output operations remain
  pending. This batch does not claim new kernel coverage or completed context
  semantics. Full-catalog comparison completed: all 273 case identities,
  statuses, refusal categories and residency values match Step 1; all 148
  successful latency values match Step 1 exactly. Step 2a is accepted.
- Steps 2b through 5 have not started. No existing numerical expectations have
  been changed.
