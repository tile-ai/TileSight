# S6 model authority and assembly contract

Status: independent design review passed; implementation and acceptance in progress.

## Frozen baseline and objective

The frozen baseline is `e9412f3` on the experimental frontend branch. The
484-case dual-library audit has 5/5 examples, 204/206 new-library and 248/273
old-library latency results. The old library retains 19 entry failures, five
deferred cases and one named-barrier requirement. Both new persistent GQA
variants stop on two `131 - cta` address operations absent from the selected
average-task event inventory. The previous condition-policy change has removed
the causal variant's eight condition-only work requirements. Preserve the
baseline reports outside the repository under the dated audit directory.

S6 may abstract S5 into a new execution model. That model, including its own
operation inventory, addresses, participants, work and repetition basis, is the
authority for S7 and scheduling. Differences from the source inventory are
diagnostic evidence, not an instruction to reconstruct discarded source work.
This is not permission to emit a model with unbound retained work or broken
dependency endpoints.

## Current boundary violations

1. `ws/averaging.py` binds outer task coordinates to their first values, changes
   inner loop intervals, rebuilds participants and addresses, but retains the
   original S5 work table. `finish()` then demands source-inventory coverage.
2. `ws/finite_work.py` resurrects some missing source work in serial boundaries.
   Its source-total repair policy must be separated from legitimate modeled
   prefix/drain operations already produced by protocol projection.
3. `assembly/work.py` integrates S5 expressions, applies allocation and actor
   restrictions, and chooses averaging denominators during S7.
4. `assembly/operations.py` and `special_work.py` retrieve S5 source operations
   and profiles rather than a closed S6 operation/work description. Consequently
   S7 can use source operands after S6 has projected different model addresses.

## Ownership

| Product | Owner and consumption |
| --- | --- |
| S1-S5 nodes, definitions, source operands and quantitative profiles | Immutable inputs to S6; preserve for diagnostics |
| Representative task frame and ordinary task-path decisions | S6 abstraction; explicit scoped decisions, shared by model work and operand projection |
| Averaging domains and modeled inner intervals | S6; retain task variables in work-domain formulas, not a blanket `task=0` substitution |
| Slot/phase, contributions and completion evidence | Existing S6 protocol solvers; no arithmetic averaging of identities or credits |
| Model events, edges, boundaries and repetition tree | S6; same public model for ordinary, WS, persistent and coarse paths |
| Model operation descriptors and per-occurrence quantities | S6; sealed before S7 |
| Backend primitive translation and cost mapping | S7; direct consumption, no source-work integration or path decisions |
| Launch-wide hardware/compile facts | Existing immutable launch contract; independent of source-work authority |
| Source-to-model differences | S6 diagnostic ledger; S7 can relay it but cannot use it to repair the model |

## S6 output additions

Add a model payload to `DependencyPlan`, with an explicit version. Retain
`Event.operation_ref`, `source_operation_ref` and `work_profile_refs` as origin
identities; their existence in S5 is not a scheduling coverage obligation.

The proposed model payload contains:

* `operations`: model operation descriptors keyed by a model reference. Each
  descriptor carries the opcode/semantic contract, result types, frozen operand
  values and model addresses, work disposition and explicit retained issues.
  Identical descriptors may be shared across event replicas. Do not copy an
  entire S5 module or every operand once per one of 60,000 scheduling events.
* `event_facts`: event ID to operation descriptor and model-work record.
* `work`: closed per-event quantities with quantity metadata, scalar amount,
  component identity, normalization basis, issues and optional source-profile
  origin. No caller must look up a source profile to understand a quantity.
* `decisions`: scoped abstraction decisions and coordinate/interval mappings.
* `source_differences`: represented, projected, dependency-only and discarded
  source facts, with a reason and abstraction reference. Unknown omissions must
  be recorded honestly; missing data needed by retained operations remains a
  model requirement.
* Stable storage/symbol/cache-geometry inputs needed for primitive translation.
  Launch-wide cache geometry remains distinct from representative model
  addresses; unsupported projected geometry keeps the existing cache fallback.

The output must not contain a live Query or a back-reference to the whole S5
module. S6's internal builder may use immutable inputs while closing work;
those working views are not part of the S7 contract.

## Internal pass sequence

### Scoped decisions and neutral S5 metadata

Each decision records `decision_ref`, `source_guard_ref`, `source_context_ref`,
`definition_view`, `selected_polarity`, affected operation/definition identities,
and a role (`representative_task_path` or `protocol_activation`). Matching uses
these identities and scope, never expression spelling or global Boolean subtree
replacement. Identically written conditions in different scopes are independent.

S5 adds readonly `activation_terms` and `work_value_expr` to its profile contract.
The terms are exactly those entering the final activation predicate after
covered-axis and election handling; each retains guard identity, context,
polarity, resolved expression and provenance. `work_value_expr` includes any
election cardinality multiplication. Existing S5 integrands and totals do not
change. S6 rebuilds activation from these terms and its scoped decisions.
Path-derived Select values or domains may be projected only when their versioned
definition lineage belongs to that decision.

Quantity construction additionally freezes `work_formula`: a typed expression
template and operand-value/address-extent slots captured before folding. A
source-only predicate is captured before its false arm can collapse the amount
to zero. S6 rebinds these slots through the scoped query view; it never reruns
work-rule discovery. Shared native inputs retain every source alias, all of
which must agree after rebinding. Rules with inventory choices outside a formula
(currently warp-MMA accumulator reads controlled by scale-out) expose
`rule_choice_inputs`; an altered unsupported choice is a local model requirement,
not silent reuse of the old inventory. Identity choices preserve existing costs.

The scoped query removes arithmetic facts inherited from an absorbed path
predicate. Choosing `task < 2` as a model path does not assert that inequality
over every averaged task: an amount `min(task, 2)` must keep its numerical meaning.
Derived activation guards, quantity inputs and loop domains all use this view.
Request-local writer/recurrence bindings remain intact.

A task-only predicate decidable at the representative task and used for ordinary
scalar/address selection may be frozen. Synchronization, async submission or
completion, and values flowing into slot/phase/threshold/transaction/queue
parameters are protocol-sensitive. Build their transitive use classification
once from versioned definitions (including guarded merges), not by tracing each
event independently. This includes definitions made in a branch and used by a
barrier outside it. Include the lower/extent expressions of every loop enclosing
a protocol event: they control its contribution/wait population even without an
explicit guard on the instruction. Their full task-dependent formulas remain
protocol inputs before mean-interval projection; an ordinary path decision must
not independently change a producer's protocol population. Inner/main-axis conditions and next-task prefetch keep their
existing protocol policies. A path-dependent loop extent must use the same
scoped definition view for model intervals and work domains.

### S6-A: establish abstraction plans

Traverse the selected structural tree, then each WS preparation's task/loop
inventory. Existing ordinary loop selection, full inner expansion/cap16 and
persistent single-average-task policies remain available. This pass records
which source axes supply work-domain variation, which axes are fixed model
coordinates, and which branch selections affect the represented operation set.

Do not move all task bindings into S4 or S5. In particular, fixing a task for
address projection must not turn a variable causal loop count into the first
task's loop count. An ordinary task-path selection is an explicit abstraction
decision, not an accidental side effect of a general Query binding.

Protocol-sensitive activation (slot alternation, first/drain rounds, next-task
prefetch) remains under the existing WS protocol/boundary policies. It must not
be globally treated as an ordinary first-task branch. Record that distinction
using operation/effect/protocol facts, never kernel names or source spellings.

### S6-B: form consistent model facts

Build the model coordinate and operation view using S6-A. Ordinary task-path
decisions apply to both model membership and workload activation. A discarded
branch contributes no model operation or model work. For retained operations,
freeze the chosen path but preserve the task variables needed for averaging
quantity and loop-domain formulas. Replace selected Boolean decisions, not all
occurrences of a loop variable.

If a selected path affects an inner-domain expression, derive its mean interval
from the same projected formula. Adjacent intervals retain shared cuts. Keep
original formulas as evidence; do not mix an original-domain denominator with
a changed model numerator. Model addresses and barrier identities are projected
in their respective coordinate frames, never numerically averaged.

The existing source-domain protocol proof may be read to establish model
boundary edges. Such proof is evidence for the model; it is not another source
of executable operations that S7 must silently append.

### S6-C: solve dependencies and export Regions

Reuse current memory, queue, mbarrier/named-barrier and boundary solvers. They
operate on S6-B facts. Preserve explicit minimum-possible-distance policies,
elect cardinality and visibility assumptions. Do not introduce a new scheduler,
simulate arbitrary runtime state, tune windows, or change TileSight.

Export ordinary and WS Regions through one contract, including serial finite
regions and modeled periodic regions. No pipeline nesting. Persistent uses one
average task with a common serial repetition; no persistent cap16 expansion.

### S6-D: close model work and seal output

After the complete Region tree is known, close per-occurrence work using its
actual enclosing repetitions. Move existing allocation/integration machinery
from `assembly/work.py` to S6, preserving ordinary/full-expansion/cap16 arithmetic
and caches. Closure consumes frozen S5 quantities/formulas plus explicit S6
transformations; it does not rerun work-rule discovery or S3/S4 branch selection.

Use one pure Region/placement layout index for event ownership and enclosing
repetitions, shared by S6 closure and S7 translation. S6 must not invoke backend
translation, and S7 must not recalculate an independent normalization basis.
Every exit, including coarse, receives sealed model records.

Each transformed profile has a `model_profile_ref` and model basis/revision.
Changes to activation or domains invalidate its source total: calculate a model
total before taking any unchanged-domain fast path. Integration cache keys
include this model identity. Only an identity projection may reuse the S5 total.
Descriptors explicitly separate frozen `launch_access` geometry from projected
model operand addresses; existing unsupported-geometry fallback remains intact.

For the persistent operation set, drop the source-coverage gate and stop
resurrecting absent source operations merely to preserve the old total. Retain
legitimate modeled prefix/drain events and their explicit boundary allocations.
The ledger must distinguish deliberate task-path discards from finite-boundary
projection and from unresolved retained work.

Require a work record (possibly dependency-only or unresolved with a concrete
reason) for each retained event. Check dependency endpoints and model refs, not
whether every original source operation appears. Keep source profiles immutable.

### S7: translate the sealed model

Change `operations.bind`, `special_work` and cache-input plumbing to read S6
descriptors and closed quantities. Remove source integration and implicit S5
fallbacks from production assembly. S7 may validate the shape of the S6 payload
and translate costs; it cannot query source conditions, repair work ownership,
or compare source/model totals. Model-work diagnostics remain visible through
the existing requirements/report channel.

Launch facts continue to use the established launch interface; they are not
deduced from a representative CTA's model addresses. Ordinary and coarse output
must also be sealed by S6, so there is no second source-work path in S7.

## Migration and retired paths

1. Introduce model contracts, closure and focused contract tests. Move the
   allocation evaluator with behavior-preserving ordinary tests.
2. Wire all S6 exits, including coarse, to model sealing. Populate identity
   views for unabstracted regions and explicit projected views for persistent.
3. Migrate every S7 work/operand consumer; old helper imports in tests move to
   the S6 evaluator or model-contract fixtures. Do not leave a runtime fallback
   that reads S5 when a model record is absent.
4. Replace persistent source-coverage repair with model decisions and diagnostic
   differences. Add scoped work-domain projection; preserve protocol evidence.
5. Remove obsolete source-work access/validation paths and document the final
   contract. Report approximation decisions without suppressing retained-work
   failures. No NCU replay or cost calibration is part of this refactor.

## Validation and acceptance

Before broad scans, require independent design review and resolve its blocking
findings. Independent implementation review follows the focused tests.

Focused obligations:

* S5 source facts remain unchanged; S7 cannot access source operations or work
  profiles in a test with those source tables deliberately unavailable after S6.
* Ordinary, cap16, explicit expansion, actor partition and collective quantities
  retain their baseline arithmetic. Synthetic/elected helper events do not own
  duplicate work.
* An odd-only address operation is deliberately absent from a first/even model,
  recorded as an abstraction difference and does not block output.
* Selected-path work is not clipped again by the original task guard. Include
  both first/even and nonzero/odd representative coordinates and mixed data-use
  expressions. A variable inner extent must still be averaged over task axes.
* Slot alternation, first/drain rounds, adjacent interval cuts, sparse waits and
  next-task prefetch retain protocol semantics and common entry/exit contracts.
* A genuinely unresolved retained quantity or missing model event ref remains
  a local requirement. Removing a source-coverage gate must not hide that error.
* Validate the reporting path as well as S6 snapshots; no source/model mismatch
  is silently erased from diagnostic evidence.
* Test identical Boolean expressions in separate scopes, task-selected values
  used by later protocol operations, and changed activation with unchanged
  domains (which must not reuse a source total). The short-task-only boundary
  store becomes `averaged_activation_discarded`, without synthetic serial work;
  source totals remain intact and legitimate modeled prefix/drain events remain.

Directed acceptance: run all five examples, both new-library persistent GQA
cases (S8192 D128), GroupConv3D and representative ordinary/collective/coarse
cases. Persistent must reach Program/analyze and output latency through the
event-timeline backend before launching the full audit. Keep S4 timeout 300 s;
allow the established longer persistent worker budget and retain stage timings.

Then run the same 484-case dual-library manifest with the five existing old
deferred cases unchanged. Compare against `e9412f3`: entry failures remain a
separate category; enumerate every new requirement, missing latency, structural
change and quantity change. Ordinary cases should retain latency; persistent
differences must follow documented model decisions. Reuse NCU observations when
identity association permits; do not claim a fresh GPU measurement.

Completion means: reviewed plan and implementation, directed persistent latency,
completed full regression with no unexplained new failures, and an explicit
account of intentional model changes. Starting a scan is not completion.
