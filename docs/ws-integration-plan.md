# Warp-specialized integration into the staged model

Status: staged implementation authorized; each pass requires example validation
and independent code review before the next pass starts.
Baseline: `b4908a7`, published as `feature/staged-model-binding-20261028`.

## Current sequencing decision (2026-10-30)

The latest accepted checkpoint is `9fe47d3`. The frozen 273-case scan preserves
216 ordinary reports, the 21 entry failures and all four example results. The
36 WS cases pass event-layer invariants. Grouped Tight's prefix/wave queries are
now resolved; five binary-search/derived-row queries remain in each of structure
and selection. This is not a WS latency acceptance result. Historical stage
records below describe their respective snapshots.

Proceed to the remaining P2 WS solver and downstream P3/Program wiring milestones,
using the main GEMM and GQA examples for end-to-end acceptance and GELU/Sum for
ordinary-path regression checks. Do not require all four remaining P1 cases to
be resolved before downstream integration. Preserve their local diagnostics;
missing control values must not become fabricated loop counts or barrier states.

The remaining Grouped Tight state queries are explicitly deferred until WS
wiring is complete; the implemented shared-value capabilities are not being
deferred or removed. External FP8 semantics and the remaining persistent/nested
WS limitations are also outside this first wiring milestone. The observed gaps
and resumption boundaries are recorded in
[WS preparation open questions](ws-operand-condition-plan.md#open-question-demanded-memory-values-and-loop-element-provenance).
Neither item authorizes a general structure-parser rewrite during WS wiring.
Independent plan and code reviews remain required for the next milestone.

### Wiring readiness and order

The reviewed P2 implementation now executes event inventory, role issue,
round issue closure, local data and barrier-generation analysis. Each stage
reports its own local requirements. Supported scopes carry
`backend_readiness = ready_for_ws_projection`; other scopes remain pending.
The standalone GEMM/GQA examples passed finite event-graph and recurrence
audits. The full 273-case scan retained 35 partial WS cases out of 36; its
specific gaps must be discussed before another repair round. See the
[P2 validation snapshot](ws-p2-dependency-plan.md#reviewed-validation-snapshot).
P3-A still retains `ws_scope` as a deferred boundary. P2 completion is not
Program emission or WS latency acceptance.

1. The P2 protocol/data/round stage implementation is reviewed, using only prepared P1 products
   and the [reviewed dependency contract](ws-p2-dependency-plan.md). Preserve
   independent thread-event identities, source-work ownership, multiple
   contributors and actual wait depth. Validate GEMM's three-slot handoff and
   GQA's startup, two-consumer release and wait-one behavior. Explicitly resolve
   the event mapping for required cross-cell non-per-thread calls, including
   GQA's `set_max_nreg` / `event_call_partition_pending`; the three pending solver
   stages do not automatically resolve this event-granularity question. P3 must
   not merge independent event times to make a whole-event endpoint. Local
   unresolved cases retain their reports and do not block supported scopes.
2. Define and review the exact backend projection of recurrent and finite
   startup/drain endpoints before changing P3. A common `Loop(Pipeline)` cannot
   silently discard guarded finite endpoints or serialize role-local startup
   ahead of all producer work. Check the installed TileSight API; do not revive
   the legacy PeriodicDAG route or guess an unsupported encoding.
3. Wire P3-A to carry a solved WS loop as one item, P3-B to retain its existing
   loop completion boundary, and P3-C to emit the closed Program table. Preserve
   local WS findings even for a pending scope. Workload owns source costs; P2
   owns typed zero-cost synchronization endpoints; neither is inferred in C.
4. Bind the table through the official Program/analyze route. Check GEMM
   primitives, source/event cost projection and cache coordinates. Split scalar
   events must not duplicate collective tile work. Run GEMM/GQA end to end and
   compare GELU/Sum, including JSON, HTML, CSV and Perfetto.

Keep the current fixed-residency comparison setting. Review each milestone before
advancing, and scan the complete catalog after integration. Classify scan
findings before further fixes. No new fixtures or source-kernel changes are part
of this wiring milestone.

Readiness is scope-local availability of the products required for projection,
including explicitly recorded conservative assumptions where the agreed policy
applies. It is not a new requirement to clear every diagnostic or support every
catalog kernel before producing latency for the supported examples.

## Ownership and scope

Structure owns WS recognition and representation. Workload uses the existing
operation rules. P1 prepares a WS scheduling scope. A separate P2 WS solver emits
a typed WSDependencyPlan for reviewed projection into P3. P3 and Program binding do not infer
WS protocols or inspect source IR. Existing ordinary-structure solvers remain
separate from the WS solver.

The first supported recurrent form has at most one active handoff loop per role
in each supported group. Original role minima/extents remain distinct: GQA's
producer has 64 rounds, recurrent consumers have 63 plus finite startup/drain.
P2 derives their generation correspondence; equal loop counts are not an
admission requirement and no padding/truncation makes them equal. Other forms
retain their source representation and a specific limitation; they are not
silently concatenated or given an invented execution order.

## Original implementation facts at `b4908a7` (historical)

- `structure_pass.py` produces `ws_groups` alongside the contextual tree. It does
  not yet produce an executable WS node with role and loop ownership.
- `branch_selection.py` rebuilds from `raw_root`. Merely adding a WS node to the
  normalized tree would not preserve it through this pass.
- P1 defers both marked WS scopes and thread partitions containing barrier calls.
  A thread partition containing a barrier is only a candidate, not sufficient
  evidence that all of its loops form one WS protocol.
- Workload operation rules are reusable, but domain binding currently leaves
  logical element domains with partial participants unresolved.
- Historical barrier code includes useful identity, generation and contribution
  concepts, but its projection depends on the old emitted Program and buffer-slot
  representation. It must not be called as a second legacy analysis route.
- The staged primitive binder currently lacks GEMM construction. Removing WS
  exclusion alone therefore does not deliver GEMM/GQA latency.

## Stage contracts

| Owner | Input and output responsibilities |
| --- | --- |
| Structure | Create a WS node with stable scope identity, role subtrees, participant/issuer domains, original loop headers, source operation IDs, declarations and explicit synchronization sites. Preserve source order within each role. Do not solve barrier generations here. |
| Branch selection | Preserve the complete normalized WS subtree and its query/occurrence identities. Select ordinary branches outside WS. Replace the current raw-tree reconstruction behavior at WS boundaries with an explicit preservation contract. |
| Workload | Traverse operations under role subtrees using existing operation rules. Bind collective work once per tile invocation, logical element work to its logical domain, and per-thread work to the issuer domain. Do not multiply collective tile work by participating threads. |
| P1 | Recognize WS nodes, retain original role coordinates and local symbolic ordinals, physical slot expressions, and per-role instances with explicit ordered execution structure. Consume structure-owned thread domains; preserve guarded slot/parity choices rather than choosing a fixed slot. Produce a WSPreparedScope. Do not solve barrier generations or emit dependencies. |
| P2 WS | Solve per-role issue/data relations and inter-role barrier handoffs. Emit a typed WSDependencyPlan retaining independent thread events, guarded recurrence distances, finite boundary domains, zero-cost flip endpoints and diagnostics. Backend projection is a separate reviewed step. |
| P3 | Consume the analyzed WS scope as an opaque pipeline loop. Compose enclosing loops/sequences using the existing A/B/C rules. Join declared synthetic control endpoints without deriving workload or synchronization. |
| Program binding | Bind the common scheduling product, GEMM primitives and explicitly declared zero-cost control endpoints. Retain actor identities, loop/cache references and assumptions. No WS-specific re-interpretation. |

Skipping WS in ordinary branch selection does not mean ignoring its internal
conditions. P1 prepares their expressions using shared query infrastructure and
existing structure facts; P2 interprets slot/parity and synchronization relations.

### Ordered preparation contract

An instance inventory is not an issue sequence. WSPreparedScope retains each
role's ordered execution tree, including one-shot code, recurrent body, guarded
alternatives, thread subdomains and explicit synchronization sites. Every instance
references its source occurrence and position in that tree. Role round mappings
retain original induction variables and offsets while keeping common k symbolic.
P2 consumes this product alone to derive launch/completion relations; it must not
recover order from inventory tuple order, actor names or original IR. Different
roles have no implied order merely because they appear next to each other.

### Original structure-to-P1 goal and acceptance gates (completed)

This goal ends at P1 preparation; P2 protocol solving and P3 integration are later
milestones. Implement and review four passes in order: structure, branch selection,
workload, P1. Structure produces canonical WS nodes with role references and one
owner per operation occurrence. Branch selection preserves those nodes, workload
uses the operation/domain contracts, and P1 produces ordered prepared scopes.

After each pass, run GEMM, GQA, GELU and Sum on the frozen environment and compare
against b4908a7: existing numeric results must not regress, WS source identities
and work must not disappear or duplicate, and each completed pass exports a WS
report. GEMM/GQA were pending downstream WS support at baseline, so preserving
that downstream status is not a claim of successful end-to-end latency. Stage
reports distinguish completed WS preparation from later unexecuted solvers.
WS presence is classification, never a diagnostic. Missing role ownership,
unresolved participant domains, unsupported loop arrangement or unresolved work
remain specific local diagnostics. Each code review must pass before advancing.

## Proposed WS node content

The contextual node carries a typed `ws` payload; its existing structural kind,
children and occurrence paths are retained. Reports expose `semantic_kind=ws_scope`.
The payload is the WS contract, not a second owning tree. This lets ordinary
inventory visitors retain all original locations while WS consumers dispatch
explicitly on the payload.

Role IDs are scope-local physical-domain identities, not per-branch issuer IDs.
Exact equal domains may share a role with multiple ordered fragment references.
Subdomains retain their own participation facts inside those fragments. Broader
resource-control operations outside established role fragments remain common;
inside an explicit broader role they keep their actual operation participation.
Neither case changes a narrower copy issuer. Unknown membership is reported
locally, not silently merged.
Proper contained domains are fragments of the maximal established role domain;
they do not introduce a second owner for nested operations. Incomparable domains
with ambiguous ownership produce a local ownership issue. Manual recognition is
bounded by the nearest compiler WS marker and enclosing temporal epoch.

For unmarked input, recognition requires recurrent code in at least two disjoint
exact thread domains using a shared addressed mbarrier storage identity. The
smallest common structural scope containing those roles is annotated; the ordered
fragments include startup/drain code in the same role arms. Named collective
barriers alone do not identify WS. Recognition does not pair waits and arrivals.
Compiler-marked scopes remain explicit even when their role facts are incomplete.

Raw loop counts are not an admission condition at structure stage. GQA retains
producer 0..63, consumer 1..63 and startup outside the counted loop. P1 must keep
that correspondence available rather than reject the raw 64/63 counts.

The node contains `scope_id`, source/occurrence provenance, and a list of roles.
Each role retains its issuer/participant domain, ordered subtree, temporal-loop
identity/header, operation inventory and explicit synchronization references.
Initialization and non-recurrent operations remain represented at their actual
locations. Barrier storage and element-address expressions are preserved for P2.
Only one node owns each operation occurrence; inventories reference these nodes
rather than copying their work.

Compiler WS markers and existing participant facts are the primary recognition
inputs. A fallback candidate is promoted only after its role, loop and protocol
scope are established. Normal reductions with thread predicates and barriers
must not be reclassified as WS solely because those constructs occur together.

## Barrier-centered P2 WS analysis

Maintain a barrier table keyed by declaration/storage identity and element address.
Within each family retain the physical slot, generation and parity; parity alone
is not a generation identifier. Role loop variables map to one logical round `k`
without replacing that round by a representative integer.

Process each role in its own program order. Register the operations that own an
asynchronous completion, their arrivals/commits, transaction expectations and
waits. Aggregate all contributions belonging to the same barrier generation,
including contributions from multiple consumers. Arrival counts and transaction
byte counts use separate counters and their own units. A threshold is checked per
generation, not against the sum of contributions over the whole loop.

Represent a completed generation by a typed zero-cost flip endpoint. Contributor
events constrain that flip; its completion constrains the operations released by
the matching wait. Initializations and pre-loop contributions seed the entry
state. Derive relative-round distances from normalized source rounds, slot and
generation relations. Do not infer cross-role order from traversal order.

Deduplicate edges by source endpoint/event, target endpoint/event and round
distance. Keep data/issue relations within each role. Inter-role handoff and slot
reuse follow the barrier protocol rather than a global sequential writer order.
The GQA free-barrier case must aggregate two 128-participant contributions to its
256 threshold; a single-producer/single-consumer shortcut is not acceptable.

The new solver consumes only prepared P1 WS facts. Historical implementations
serve as design/test references; their old emitted-Program projection is retired
from the new route. No global simulated execution or dependency-graph fixed point
is needed to pair these finite protocol families.

## Boundaries that must remain explicit

- Ordinary setup/teardown outside a WS scope stays in the outer program. P2 may
  consume its synchronization entry facts without executing or charging it twice.
- Role-local startup waits cannot automatically be lifted into a global sequence
  before all role loops. Preparation records their actual ownership; unsupported
  startup forms remain visible until their boundary mapping is designed.
- Synthetic flip endpoints have a separate P2-owned inventory and explicit zero
  work. They must not appear as missing workload rows for source operations.
- WS GEMM and GQA cache mappings retain the existing public-API limitations and
  declared approximations. New WS support does not claim exact cache or residency
  prediction.

## Implementation milestones

1. **Structure and branch preservation:** design/code review, inspect GEMM and
   GQA role trees and source ownership, and scan structure/selection reports.
   Confirm ordinary thread-partitioned reductions remain ordinary.
2. **Workload and P1 WS preparation:** validate per-role work totals, participant
   domains, aligned round headers and symbolic slot/parity expressions. Keep
   workload and dependency responsibilities separate.
3. **P2 WS solver:** design/code review, then test initialization, multiple barrier
   arrays, slot wraparound, multiple consumers, completion versus issue edges,
   relative-round distance and edge deduplication. Inspect GEMM/GQA protocol
   reports before scheduling them.
4. **P3 and backend binding:** project the typed WSDependencyPlan into the closed Program table, add typed
   synthetic endpoints and missing GEMM primitive binding. Run all four examples
   through latency, JSON, HTML, CSV and Perfetto. Review source-work accounting and
   barrier schedules, not only successful report generation.

Each milestone produces its own report and undergoes independent review before
the next implementation step. Full-catalog validation records remaining gaps;
it does not authorize unrelated fixes during acceptance. Fixed 1 CTA/SM remains
the comparison baseline so occupancy changes do not obscure scheduling changes.

## Structure-stage validation (2026-10-28)

The first-stage plan passed independent review. The implementation adds a typed
WS payload without changing the owning contextual tree or operation identities.
Native validation after review corrections: 45 tests passed (9.52 s). Four-example source workload
reports are identical to the frozen b4908a7 snapshot. GELU remains
126.7032036458077 us and Sum remains 43.63539435386268 us; GEMM/GQA retain their
baseline pending downstream status without an execution failure.

Structure reports identify one scope with two roles for GEMM and one scope with
three roles for GQA, with no WS structure issues. GQA's producer has four ordered
fragments; consumers retain startup, the 63-round loop and zero-length tail.
GELU and Sum have no WS scopes. Full reports and comparison snapshots are stored
at `/data/home/ang.gao/development/ws-stages-20261028/` in `baseline-examples/`
and `structure-examples/`. Independent code review passed after fixing nested
subdomain ownership and cross-marker scope isolation. The structure milestone
is complete; branch selection is next.

## Next pass: WS-preserving branch selection

The selection-stage design passed independent review. Structure-owned WS
boundaries remain authoritative even when outer selections make internal loops
zero-trip. Rebind them by source identity to the selected occurrence tree;
do not depend on rediscovering active recurrent patterns.

Recontextualization must still apply outer scalar choices and representative CTA
bindings, and register scenario/query occurrences. It must not apply first-arm
assumptions or delete branches inside a retained WS scope. Keep internal inactive
arms identifiable with their source headers and role ownership, without demanding
dead tensor values. An entire WS in an unselected outer ordinary branch may be
excluded; that is different from an inactive arm inside a retained WS.

Control-selection reporting excludes preserved WS conditions from the count of
unfinished ordinary branches. Concrete expression, participant and ownership
issues remain visible. Validation must cover external scalar updates to an inner
loop bound, source-to-selected occurrence rebinding, zero-trip manual WS,
inactive inner arms, unselected outer WS and unchanged ordinary selection.
The operation inventory must retain the provenance of condition evaluation and
distinguish local per-invocation work from inactive execution; no cost may silently
disappear due to changing the representation of a condition.

### Selection implementation and validation

Only scope anchors are transported. Their correspondence uses source identity,
physical participation domains and enclosing temporal-epoch provenance. The
single structure ownership builder refreshes all roles inside those authoritative
boundaries; it never transports old role lists by source-only matching. An
ambiguous origin is recorded locally instead of overwriting a template.

Inactive projection preserves normalized structure and declaration domains while
setting effective participation empty. It clears old evaluated values and query
references, and marks retained expressions `inactive_retained`. Role reports
separate declaration participation from active participation. Internal WS
conditions retain their value-use sites but do not receive ordinary first-arm
choices. The selection report schema is now version 4.

Native validation: 79 tests passed in 46.40 s, including disjoint occurrences of
one source arm, repeated source scopes, partial role resolution, zero-trip loops,
whole inactive WS scopes, ordinary selection and the four example stage reports.
The staged four-example comparison preserves all existing source work records
and both existing latency results. GQA additionally retains 100 inactive source
records; all 205 preexisting records are unchanged. Validation admits additions
only when the selected tree proves their contexts empty. Results are in
`/data/home/ang.gao/development/ws-stages-20261028/selection-examples/`.
Independent code re-review passed. Scope provenance, role refresh, inactive
participation, query clearing and report identity have no remaining blockers.
The workload pass may proceed.


### Workload-stage design

Consume the selected contextual tree and its typed WS ownership only. Preserve
one source-work identity per operation occurrence. Attach scope/role ownership
and activation to source facts; export per-scope/role reference lists and local
issues without reporting WS presence as an unsupported feature. This is a
per-invocation inventory, not a summed estimate over mutually exclusive guards.

Inactive occurrences retain operation identity and declaration provenance but do
not query workload parameters. Their local facts are explicitly inactive and
carry no executable quantities. They must not be revived by instance projection.

Collective tile quantities remain per invocation and are never multiplied by
role size. Physical scalar quantities use actual participant counts. A logical
element iteration owned by an exact WS role may use its logical extent once
when its operation participation equals the participation at that logical
iteration's entry and the role domain. A narrower or unresolved inner thread
subset remains a specific counting gap. Do not infer a fractional logical tile
from a thread-count ratio. Ordinary counting stays unchanged.

Instance projection must preserve that established logical-domain basis when
its supplied participation matches it; a different domain retains a local gap.
No changes to P1/P2/P3 parsing are included in this stage. Validate counting,
inactive query isolation, unique ownership, partial-domain diagnostics and four
example source-work/model comparisons before independent code review.


Workload code review passed after closing widened-domain projection and
unresolved physical-count reporting findings. Native validation: 30 passed in
1.16 s; all four example comparisons passed. GEMM resolves 3 role-local logical
work records and GQA resolves 88; 100 retained inactive GQA records no longer
query or carry executable quantities. GEMM/GQA WS workload reports are complete.
GELU/Sum source quantities and latency remain identical. Reports:
`/data/home/ang.gao/development/ws-stages-20261028/workload-examples/`.


### P1 WS preparation design

Add `scheduling_plan/ws/{contracts,conditions,prepare,reporting}.py`. Dispatch on the typed
selected WS node before ordinary participant/loop processing. Do not rediscover
WS from barrier names. The result has a `ws_scope` execution boundary and a
complete `WSPreparedScope` side product; ordinary loop selection cannot enter it.

The prepared scope contains one ordered contextual execution tree. Role records
reference their ordered fragments in this tree; operations have unique role or
common ownership. Sequence child order is issue-order evidence. Participant and
guarded alternatives remain explicitly labelled; expression inventories do not
become serial issue lists. Each operation retains source/work reference, actual
participants, issuer, guards, loop coordinates and source position. Initialization,
common condition evaluation and startup/drain stay at their original positions.

Choose outermost temporal loops within each role as recurrent candidates. Keep
zero-trip loops as inactive headers and inner loops under the selected main loop
as local preparation. More than one active top-level temporal loop for a role is
a concrete local unsupported shape, not a refusal of the whole WS scope.
Preserve every role's original minimum, extent and source variable. A round map
records `source_variable = minimum + role_ordinal` using a fresh symbolic ordinal;
this is a coordinate map, not proof that equal ordinals in different roles share
a barrier generation. In particular GQA producer 0..63 and consumer 1..63 remain
different, and consumer startup at source round zero remains outside its loop.
P2 must derive inter-role generation offsets from synchronization facts.

Normalize role-internal temporal loops with the configured full/cap16 helper.
Actual expansion coordinates may simplify conditions; representative indices
must never become addresses. Keep primary role-loop variables symbolic. Keep
conditional slot/parity expressions and both reachable arms when symbolic;
never apply ordinary first-arm assumptions. Unknown loop headers/conditions and
missing participant metadata retain localized diagnostics. Slot/address facts
come from captured operation access descriptions and addressed-barrier operands;
there is no matching, phase flip or dependency edge in P1.

The P1 report exports the prepared tree, roles, original headers, round maps,
instances, synchronization operands and concrete local issues. WS presence is
normal classification. Since the P2 WS solver is outside this goal, the existing
ordinary backend receives an explicit opaque pending-solver boundary, retaining
all source instances. This readiness adapter must not reclassify P1 preparation
as a diagnostic or allow ordinary P2/P3 to schedule WS as serial statements.
It contains no WS solving or new dependency policy.

Validation: two-role GEMM and three-role GQA, separate role fragments, startup and
zero-tail headers, symbolic slot/parity, actor subdomains, unique operation
ownership, no cross-role serial order, exact/full versus cap16 coordinates,
inactive and unresolved local records. Four-example model/source-work comparison
must pass; normal WS P1 reporting must not include conversion-deferred warnings.
Independent code review precedes completion of this goal.


### P1 implementation validation

P1 uses typed WS dispatch and exports an ordered prepared scope. The old
participant-plus-barrier candidate gate has been retired. The ordinary solver
sees only an opaque pending-WS-solver boundary. Source and role identities include
incoming expansion/segment context. Inactive WS containers remain reportable.
Original role headers and effective headers are separate; actual outer bindings
and known-false inherited guards determine inactivity. Symbolic primary loop
coordinates and cap16 representatives are never replaced with invented addresses.

Native regression: 100 tests passed in 4.84 s, including ordinary P1/P2 inventory,
P3 reduction/composition, workload counting, WS structure/selection/preparation,
outer expansion identity, effective zero-trip headers, inherited guards and
unresolved inner-loop weights. Four-example comparison passed. GELU remains
126.7032036458077 microseconds and Sum remains 43.63539435386268 microseconds,
with one CTA per SM. GEMM/GQA remain pending the later WS solver, as at baseline.

GEMM preparation has two roles, 77 operation instances, 20 synchronization sites,
two inner selector expansions and original 128-round headers. GQA has three
roles, 309 retained operation instances, 59 synchronization sites, producer
minimum/extent 0/64, two consumer headers 1/63 and two inactive tails 64/0.
These are inventories, not unconditional executed-work totals. Both P1 WS
reports are complete without local diagnostics. Every prepared operation's
source-work reference resolves to the workload report.

Reports for all four stages and examples are stored at
`/data/home/ang.gao/development/ws-stages-20261028/p1-examples/`.
Independent final P1 code review passed. Its final contract check required
explicit operand-guard preparation: indexed WorkGuard locations now produce
contextual and actual-binding-specialized expressions, polarity and preparation
status. Inactive operations do not query these values. A missing expression is
reported locally as `ws_operand_guard_unresolved`; it is not hidden by the
pending downstream solver boundary.

### Explicit preparation limitations

- A WS scope under an unresolved outer condition can retain the condition but
  lack exact physical role domains in the structure product. This is reported as
  `ws_role_domains_unresolved`, not as a generic WS rejection. It is outside the
  four validated example shapes.
- More than one active top-level recurrent loop per role remains a local shape
  diagnostic. Inner temporal loops with unresolved bounds keep their headers and
  unavailable multiplicity; no unit-weight assumption is made.
- Nested WS scopes are retained with a specific preparation diagnostic. No roles
  or protocols are silently merged.
- P2 barrier matching, generation offsets, dependency emission, WS Program
  binding and final WS latency are not implemented by this goal.


The structure-to-P1 goal is complete: each pass passed independent review and
four-example regression before advancing. The final review approved explicit
operand-guard preparation and the full WS preparation contract. No P2 WS solver
or final WS latency is claimed by this milestone.
