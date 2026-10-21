# Recursive Analysis: Capability Contracts and Legacy Admission Retirement

Date: 2026-10-21

Current work sequence: [Middle-IR pass architecture, section 6.1](middle-ir-pass-architecture.md#61-immediate-milestone-entry-and-recursive-structure).
First organize and wire the entry and recursive structure layer, publish its
stage reports, and reconcile the fixed catalog at that boundary. Operation/work,
dependency and Program migration are deferred until this checkpoint is accepted.
The historical stages below must not restart parallel per-case fixes.

Current admission implementation: [Consumer Gate Replacement](consumer-gate-replacement.md).
That reviewed, bounded design governs the new model/joint entry points. Diagnostic
coverage qualifies output; it is not an all-gaps admission condition. The broader
recovery proposals in this historical planning document do not expand that scope.

Scope update (2026-10-21): the user deferred unknown-semantic recovery and
transaction/rollback work. It is not a prerequisite for removing obsolete gates
or displaying gaps. The immediate follow-up to B1 is the bounded
[interpretation diagnostics reporting slice](interpretation-diagnostics-reporting.md).
The B2 recovery/atomic-publication proposals below remain deferred, not approved
implementation requirements for this round.

Status: replacement overall plan and stage-A boundaries independently reviewed;
user approved the direction on 2026-10-21. Clean `ea43e70` full-suite verification
finished with 2013 passed, 18 failed and 2 skipped; it is a checkpoint, not the
new implementation's acceptance result. Temporary capability gaps and restriction removal conditions
are tracked in [the gap ledger](recursive-capability-gaps.md).
Concrete implementation stages require their own review. This supersedes the admission and refusal-test migration policies
in `legacy-refusal-retirement-plan.md`, `recursive-public-entry-plan.md`, and
`obsolete-visitor-retirement-plan.md`. Retain those documents as historical records.

## 1. Decision

Retire the old semantic admission mechanism as a whole. Do not translate its
rejection codes into a new gate. Define behavior from the recursive parser's
semantic responsibilities, not from the old list of accepted patterns.

Ordinary sequence, branch, loop and data-dependency analysis does not need a
separate kernel-wide validator. Unknown semantics are local analysis gaps, not
kernel-validity verdicts. Continue collecting other facts. Never invent effects,
delete dependencies to obtain latency, or label an incomplete total as complete.

Keep the agreed WS joint-pipeline boundary: at most one temporal loop per role,
with matching normalized trip counts. An unsupported WS composition retains its
interpretable operations and surrounding structure, without claiming a joint
pipeline for that scope.

Use one recursive parser and the official Program/analyze path. No high-IR
fallback, second proof engine, alternative admission mode, new lowering-rule
interpreter, or kernel-name exceptions. Residency estimation is outside this work.

## 2. Checkpoints and preservation

- Implementation checkpoint: `ea43e70`, `refactor/barrier-handoff-20261020`.
- Historical baseline: `113b9927c2df5505b985d197e015bcea5f013188`.
- TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`; unchanged 273-case catalog.
- Native environment: TileLang 0.1.12, TileSight
  `75428c41b7a1127497151a3db4316a1223d342cf`. Record actual revisions, interpreter,
  catalog hash and configuration with each scan.

Suspend the uncommitted protocol-observation test migration. Preserve its edits
as comparison material until useful assertions have been assigned to the new
contracts; do not finish or commit it as a prerequisite for this plan.

Historical scan: 130 complete, 137 refused, 6 failed. Earlier recursive cutover:
90 complete, 162 partial, 15 refused, 6 failed. Neither is a current scan of
`ea43e70`. Its new clean scan completed with 108 complete, 144 partial, 15 refused
and 6 failed in 930 seconds. Full-suite verification is pending. Do not edit
kernels, replace catalog entries, or add substitute cases.

## 3. Single-owner semantic contracts

```text
captured middle IR
  -> recursive structure and execution context
  -> operation facts, access regions and explicit effects
  -> ordinary state transfer / WS barrier and queue relations
  -> neutral operations and actual target bindings
  -> official Program / analyze
  -> common model, joint and report result envelope
```

These are responsibilities, not independent re-parses. Preserve source
occurrence, actor, loop identity and symbolic coordinates throughout. Consumers
must not rediscover branch selection or construct another execution order.

| Responsibility | Contract | Existing ownership to retain/consolidate |
| --- | --- | --- |
| Structure/context | Recursive sequence, branch, loop and lexical binding; activation predicates and temporal axes | `dependencies/source_input.py`, structure/domain/context contracts |
| Operations | Operation class, quantities, access regions and explicit effects per invocation | `vocabulary_adapter.py`, vocabulary and element aggregation |
| Ordinary relations | Scope entry/exit, conditional merges, loop transfers, tile-region RAW/WAR/WAW | `dependencies/` interpreters |
| WS relations | Addressed barrier families, slots, generations, initialization and all contributors; relative iteration distances | queue/barrier interpreters and projection |
| Target representation | Consume facts once into official operations, mapped operands and dependencies | `recursive_program.py`, `program.py`, `materialization.py`, `target.py`, `emit.py` |
| Results | Available quantities and scoped gaps, without a kernel admission verdict | `api.py`, progress, runtime/joint and report consumers |

This is the intended contract, not a claim of complete current implementation.
Stage A records actual supported forms and concrete gaps from code and tests.

### Structure, coordinates and versions

- Ordinary nesting is never itself a refusal category. An unresolved expression
  inside it does not stop collection of its children or siblings.
- Bind known configuration/input scalars. Resolve CTA/loop conditions through
  existing symbolic domains and execution intervals. Preserve unresolved
  conditional structure; do not sum mutually exclusive work as a precise total.
- Preserve the current temporal variable in addresses and loop-carried relations.
  Substitute outer context and loop-header bindings at their proper scopes.
  Express iteration relations symbolically rather than unrolling the kernel.
- Use tile regions normally; byte views only for real alias, dtype or partial
  coverage requirements. Do not revive global candidate-writer enumeration.
- SSA represents determined versions; it does not decide dependencies or erase
  physical-slot WAR/WAW constraints.

## 4. Local outcomes and result availability

Consolidate existing `InterpretationGap`, access, domain and state-transfer
contracts. Do not create another capability registry that vetoes the parser.
Semantic consumers return interpreted facts and specific missing information,
attached to source occurrence and scope.

Conceptual outcome, not a second IR or a new public API signature:

```text
facts             interpreted operations, accesses and relationships
issues            category, source, scope, affected quantities and reason
outgoing_state    known versions and unresolved effects
target_bindings   actual emitted objects, where representable
```

Distinguish unknown source semantics, known semantics lacking target
representation, and backend inability to evaluate a represented object. None
means the kernel is incorrect.

### Continuation and state transfer

1. A known leaf publishes its facts and transfers effects to subsequent state.
2. An unknown operation retains source/operand information without guessed
   read/write direction or zero cost. Known pointer operands do not establish an
   exhaustive effect set.
3. Unknown effects invalidate potentially affected version knowledge, including
   aliases. If their scope cannot be bounded, extend uncertainty to all accessible
   storage and synchronization state in the enclosing kernel, not just CUDA
   shared memory. Continue collecting syntax and independent work facts; never
   silently reuse stale definitions.
4. An unknown condition/count preserves conditional/symbolic child facts. Totals
   requiring that value remain unavailable; independent child facts survive.
5. A known relation without a target binding remains visible. Never analyze a
   target composition that silently omits that relation.
6. A definite subsequent overwrite restores knowledge only for the overwritten
   region, using the existing transfer semantics. It does not clear unrelated
   uncertainty or retrospectively complete the unknown operation.

Make invocation publication atomic: failure to interpret a leaf must not leave
half-registered products, definitions or protocol events. Prefer returning and
publishing one leaf result. Explicitly delimit any remaining mutable collector
scope. Do not blanket-catch `Exception` to implement continuation.

### Availability belongs to a quantity and scope

Record available, incomplete, unavailable or not-applicable outputs with issue
references. This is not a new kernel eligibility flag.

| Output | Missing-information behavior |
| --- | --- |
| Structure/attribution | Retain known and unknown source nodes |
| Work/accesses | Publish known local quantities; label known subtotals, not kernel totals |
| Dependencies | Preserve known edges and unresolved boundaries |
| Loop/kernel timing | Leave affected aggregates unavailable, never zero or an unexplained bound |
| Timeline | Show only actually scheduled scopes; never join unrelated local schedules into a purported kernel timeline |
| Cache/traffic | Identify covered accesses/scopes; no full-kernel claim from a subset |

Complete kernel latency requires its relevant execution, work and dependency
inputs to have been represented and evaluated. This is a consequence of the
calculation's inputs, not a separate proof/admission pass.

Do not build a new partial-scheduling backend. Local facts remain reportable
without a closed target. Analyze an independent region only when its environment,
boundary state and resource context are representable through the existing API;
do not assume independence by deleting an unknown operation.

Model and joint paths share this contract. Runtime observations replace only
their supported measured quantities; they do not supply unknown semantics,
missing dependencies or unsupported WS composition. Measured latency remains
distinct from predicted latency.

## 5. Mandatory retirement

| Old mechanism | Replacement and deletion |
| --- | --- |
| Leaf/domain `Refusal` aborts collection | Local outcomes and explicit state transfer; remove unsupported-semantics exception admission |
| `RecursiveProgramInput.prepare` rejects any `gaps` | Scoped representable facts; delete global `SOURCE_PROJECTION_INCOMPLETE` veto |
| `pending_effect_gaps` / `SOURCE_EFFECT_PROJECTION_INCOMPLETE` stops emission | Retain actual bindings and local unresolved outputs; ordinary projection and other consumers continue |
| `builder` rejects any `progress.interruption` | Build from the current representable analysis object; removing this check does not make diagnostic checkpoints executable |
| Legacy carried/SSA, whole-buffer and protocol validation | Retain necessary transformations under unified contracts; delete competing dependence decisions and redundant admission |
| Old visitor, replay/fallback and admission-only helpers | Delete after caller audit, without a compatibility switch |
| Refusal-only tests and historical numeric IDs | Retire or replace with useful current semantic assertions |

The deletion inventory is a caller audit, not a refusal-by-refusal roadmap.
Include boolean eligibility checks, early returns, global gap lists and exception
translation, not merely `raise Refusal` statements.

Preserve internal invariants such as unique occurrence identities and consistent
binding inventories. Violations are implementation errors, not unsupported
kernels. File/environment/capture failures and backend errors remain distinct
execution failures with retained diagnostics; do not relabel them as successful
partial semantic analysis.

## 6. Implementation stages

Each stage requires an independently reviewed concrete change/test list before
implementation, then targeted verification and independent code review before
commit. No push this round without a separate request.

### A. Contracts, ownership and retirement inventory

Working deliverable: [Stage A capability audit](recursive-capability-stage-a.md).
The user approved the boundary/output design and requested a maintained gap
ledger. Proceed through independently reviewed concrete implementation slices;
do not treat this approval as completed native verification or removal of gates.

- Map each capability to its fact producer and consumer, including actual gaps
  in ordinary composition, selected on-chip access and WS state/contributions.
- Assign facts/state to one owner; list duplicated decisions and their callers.
- Resolve the existing two-phase `collect_source` boundary explicitly: structural
  scalar/domain snapshots are currently established before leaf hydration.
  Unknown leaf effects must not leave later snapshots based on invalidated
  scalar values. Assign this transition to the single recursive state owner;
  catching leaf exceptions after snapshots are fixed is not a solution.
- Freeze four-example observations and unchanged catalog comparison inputs.
  Run a read-only checkpoint full suite and 273-case scan before production
  changes; save exact case identities, terminal states and failure details.
  Final acceptance compares with this checkpoint as well as the historical
  baseline. Known checkpoint test failures are classified, not called green.
- Classify tests as product behavior, internal invariant, obsolete admission or
  historical comparison. Keep useful assertions, not obsolete control flow.

Exit: reviewed outcome/output schema, capability/ownership matrix, deletion
manifest, test matrix and baseline procedure. No old-test-migration prerequisite.

### B. Compositional recursive interpretation

First reviewed slice:
[invocation lifecycle](recursive-invocation-lifecycle-plan.md). It replaces the
two-phase production intake before changing continuation policy; it does not
close the local-outcome or global-admission work by itself.

- Replace leaf/scope semantic aborts with local outcomes and atomic publication.
- Apply sequence/branch/loop state transfer uniformly; preserve symbolic
  conditions, temporal coordinates and unknown effects.
- Verify continuation against previously derived scalar/domain snapshots, not
  just against the operation collector. Invalidation must reach every later
  dependent fact through the same state-transfer design.
- Preserve known work/accesses when another property of that operation is
  unresolved; fact extraction is not all-or-nothing.

Exit: unknown leaves in sequences, branches and nested loops do not hide later
nodes or retain stale state. Known cases preserve work and relationships.

### C. Target consumption and deletion of global vetoes

- Convert neutral preparation/emission to scoped representation outcomes.
- Replace `_consumable_branch`'s current whole-domain-single-arm / physical-x
  partition restriction with consumption of the recursive branch contract.
  Resolving a condition is not enough if its target execution is unrepresented;
  do not flatten both arms or claim deletion of a veto implements branch support.
  Preserve per-iteration interleaving and merge state; never emit all then-arm
  iterations followed by all else-arm iterations. Descendants of an unknown
  activation domain remain conditional facts, not established executed work.
- Consume one ordinary and one WS relation interpretation; do not re-prove them
  through legacy carried/SSA checks.
  Explicitly retain the necessary carried/version transformations currently
  performed by `_mark_carried` and `_ssa`: their inputs must come from the
  recursive relationship contracts and reach official carried/version/edge
  bindings. Deleting exceptions or transformations alone is not integration.
- Preserve barrier addresses, all contributors, initialization, slot/generation
  and relative distance. Deduplicate complete relation identities, including
  distance, never endpoint pairs alone.
- Resolve exact selected on-chip region representation, without pretending an
  access covers its whole declared buffer. The selected-read investigation is
  technical input, subordinate to these contracts.
- Delete redundant preparation/effect validators with their replacement wiring.

Exit: interpreted relationships reach actual target bindings. Unrepresented
relations remain visible and cannot silently produce complete timing. The WS
composition boundary remains local and explicit.

### D. Public analysis, joint mode and reports

- Replace refusal/interruption-driven orchestration with the common result
  envelope across model, runtime/joint and reports.
- Remove historical eligibility flags without executing incomplete checkpoints.
- Align JSON, HTML, CSV and Perfetto quantities, scope, issue references and
  complete-timeline availability.
- Keep executable analysis objects separate from fact-only report payloads.
  A report's existence or overall status must never be used as permission to
  invoke the backend on a diagnostic subset.
- Delete unused compatibility helpers/fields and retired tests. Document report
  schema changes and update readers; no old admission adapter for compatibility.

Exit: four primary examples retain full Program/analyze/report flows; partial
examples retain available facts in relevant report formats.

### E. Final read-only acceptance

- Run the rebuilt full suite and unchanged 273-case scan on pinned versions.
  Retain terminal results, wall times, configuration and raw evidence locations.
- Compare per case: previously complete, newly complete, semantic gaps, target
  or backend limitations, and infrastructure failures. Reporting success is not
  latency coverage; deleting obsolete tests is not a coverage improvement.
- Check GEMM/GQA/GELU/Sum work, dependencies, distances, overlap and reports.
  Explain numerical changes from semantics, not adjusted tolerances. Timing
  equality alone is insufficient evidence of correct relationships.
- Independently audit absence of old admission paths and compatibility modes.

Unexplained loss of previously complete results or semantic regressions blocks
acceptance. Report real remaining capability gaps without promising complete
latency for every kernel. Final acceptance does not modify code: discovered
defects require a subsequent reviewed implementation stage and renewed checks.

## 7. Minimum test matrix

1. Sequence/branch/nested-loop composition and scope entry/exit versions.
2. Bound/unbound uniform conditions, inactive arms and temporal coordinates.
3. Thread-partition branches and accepted WS composition limits.
4. Unknown operations, alias-visible uncertainty, sibling continuation,
   definite overwrite and collector mutation isolation.
5. Full/selected/partial regions, dtype views, counts versus unique footprint,
   and no accidental temporal-loop flattening.
6. Ordinary RAW/WAR/WAW, physical reuse and cross-iteration distance.
7. Multiple barrier arrays/slots, initialization, multiple contributors,
   generation changes and duplicate endpoints with different distances.
8. Missing target bindings and preservation of known relations without false
   complete outputs.
9. Shared model/joint/report states and measured-versus-predicted latency.
10. Four primary examples, full suite and fixed catalog comparison.

## 8. Review record

Independent overall-plan review: PASS (2026-10-21,
`/root/barrier_handoff_plan_review`). Approval permits stage A, not the concrete
implementations of stages B-D. The review was read-only; it did not run tests.

The code audit identified three required stage-A ownership decisions, now
explicit in stages A-C: unknown effects versus pre-hydration scalar/domain
snapshots; general branches versus the restricted current target consumer; and
preservation of actual carried/version bindings while retiring legacy relation
decisions. No additional kernel gate or capability registry is needed.

B1 production implementation is in progress under its separately reviewed plan.
Its code review has passed after revisions; 108 native focused tests and all four
primary examples passed on the revised candidate. Broader regression and clean
checkpoint verification are still pending; there is no final acceptance claim.
The temporary gap ledger remains open. B2/C/D and global gate retirement have not
been implemented or approved by the B1 review.
