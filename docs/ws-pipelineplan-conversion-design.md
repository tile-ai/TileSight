# WS P2 to common PipelinePlan conversion

Status: design checkpoint before implementation. This document replaces
diagnostic-driven edits to `ws_projection/periodic.py` with a staged conversion
contract. It does not change P1 or P2 semantics.

## Objective

Convert an already solved WS P2 product into the same `PipelinePlan` consumed by
P3 and `Program/analyze`. The converter must preserve P2 event identity,
dependencies, actor domains, loop coordinates and workload ownership. It must
not re-read IR, infer barriers, choose a kernel-specific route or create a second
backend.

The converter has four independently reportable products:

1. logical operation templates;
2. uniquely owned work bound to those templates;
3. P2 relations rebound to template endpoints;
4. `Sequence(prefix, Loop(Pipeline), suffix)` assembly.

A local gap in one product is not an admission failure for the others. An
incomplete final plan remains non-executable, but every completed product is
retained for inspection and later consumption.

## Inputs already established upstream

The converter consumes, by identity:

- P1/P2 WS scope, role, event, barrier-flip and round records;
- normalized P2 relations, including start/done endpoint kinds, finite domains,
  relative distances, initial satisfactions and boundary relations;
- the symbolic workload ledger and optional persistent average overlay;
- operand/access descriptions already projected from the structure/workload
  passes;
- the previously selected C-only periodic interval and prefix/body/suffix
  placement product when role windows differ.

These are facts. The converter may normalize their representation but may not
derive replacement dependency semantics.

## Product A: operation template projection

`OperationTemplateProjection` owns the complete event-domain disposition table:

```text
source P2 event
  -> recurring operation template
  -> one-time prefix/suffix operation
  -> barrier-flip control endpoint
  -> external endpoint
  -> dependency-only selector/control endpoint
```

One P2 event may be cut into disjoint prefix/body/suffix domain slices. Every
slice has exactly one disposition, and the union of the slices must equal the
original event domain. Removing a zero-cost selector from resource scheduling
does not remove its identity or relations; its dependencies are contracted
through the established selector projection.

Slot variants may share one recurring template only when the existing family
product proves:

- identical typed operation and actor;
- identical access/operand geometry modulo the recorded slot coordinate;
- complete, disjoint coverage of the selected periodic interval;
- compatible workload ownership and relation endpoint semantics.

No operation-name, cost or source-order heuristic is permitted. A variant that
cannot be folded remains a distinct template; it does not prevent unrelated
events from being mapped.

Required report fields:

- event-to-template table and disposition;
- template members, region and periodic domain;
- excluded dependency-only controls and their contraction audit;
- unmapped events with one local reason each;
- event inventory conservation counts.

## Product B: unique work ownership

`TemplateWorkProjection` binds work after Product A and does not alter event or
dependency structure.

One source workload row owns one budget. If P1/P2 split that source operation
into several participant cells, those cells receive explicit fractions whose
sum is one. They do not each inherit the full collective cost. Conversely, a
truly repeated source operation retains all repetitions.

For every source row:

```text
sum(template allocation fraction) == 1
sum(template total quantity) == source total quantity
```

The allocation proof is over the Cartesian product of the source loop
coordinate and the P2 participant domain.  For an event fragment `e`:

```text
mass(e) = coordinate_count(e) * volume(participant_cell(e))
                                  / volume(source_participant_domain)
share(e) = mass(e) / source_invocation_count
```

Fractions are accepted only when all participant domains have exact membership,
use the same physical frame, remain inside the original source domain, and the
weighted cells form an exact partition at every coordinate.  Disjoint slot
variants therefore divide by coordinate support; role/actor fragments divide
by participant volume; a source split in both dimensions uses both factors.
Overlapping cells, holes, envelopes and unresolved membership produce a local
Product B ownership finding rather than duplicated cost.

Events classified by Product A as dependency-only controls remain in this
partition proof but receive no scheduled work.  Their exact share is reported
as `discarded_by_zero_cost_policy`; a source split between scheduled and
dependency-only fragments must conserve the sum of both shares.  A control row
with no quantities needs no invocation-count proof.  This is distinct from an
event with no Product A disposition, which remains an ownership error.

Product A recognizes such controls from either an established P1 slot-selector
topology or the explicit workload policy
`cost_policy=dependency_only_integer_bookkeeping`.  The latter is necessary for
sparse round-local index arithmetic: its event domains are contracted through
the normalized P2 relations and are not required to cover the full recurring
interval.  Unclassified comparisons and arithmetic remain scheduled work.

Zero-work operations already classified upstream as `family=control` are also
dependency-only protocol controls.  P2 owns their wait/arrive/fence semantics;
Product A contracts their normalized relations and does not require a sparse
wait or arrival site to cover every recurring round.  A control with declared
work remains a normal operation, so the rule does not depend on a call-name
allowlist.

The proof starts from `RowAllocation.source_totals`; it deliberately does not
sum the legacy per-event totals, because those totals predate collective
participant allocation and may already contain the duplication Product B is
responsible for repairing.

The check is per quantity identity, including metric, storage and buffer, and
per source coordinate when the domain is periodic. Unknown numeric quantities
remain unknown without erasing a valid operation mapping.

Persistent average work is a numeric overlay here only. It replaces quantities
for the already selected owner/task domain. It never selects templates, buffer
slots, actors or dependencies.

Required report fields:

- source-row to template allocations and fractions;
- per-coordinate and aggregate conservation;
- unresolved quantities separated from unresolved ownership;
- persistent overlay provenance;
- operations that remain schedulable with unknown cost versus operations whose
  ownership itself is ambiguous.

## Product C: relation endpoint rebinding

`TemplateRelationProjection` consumes the complete Product A event map and the
existing normalized P2 relations. It does not inspect workload status.

One P2 relation may likewise be cut into several disjoint validity fragments.
Each fragment has exactly one disposition, and their paired domains must union
back to the original relation domain:

- periodic dependency inside C;
- serial boundary transfer from prefix to C or C to suffix;
- dependency inside prefix/suffix;
- external-predecessor record;
- selector/control contraction already accounted for by Product A;
- local unresolved endpoint/domain record.

Barrier flips are first-class dependency endpoints. Flip grouping uses the P2
barrier identity, threshold, participant contribution set and mapped peers. A
drain consumer does not create a new recurring flip. Missing workload never
removes a flip or a relation.

The concrete grouping and rebinding contract is:

- mbarrier array slots sharing one storage identity are cyclic phases of one
  logical flip template when their participant-actor topology agrees; their
  complementary finite domains jointly prove recurring coverage;
- named-barrier numbers remain distinct synchronization objects even when
  their actors and thresholds happen to match;
- cross-region peers do not participate in a body flip's periodic-domain
  proof; they remain prefix/body or body/suffix boundary relations;
- flip-to-flip relations are rebound only after all participating flips have
  logical templates, so traversal order cannot create unmapped peers;
- a solved P2 flip relation retains its source coordinate domain and relative
  distance. Product C never rewrites a nonzero distance to zero;
- only a control-contraction relation whose flip endpoint is intentionally
  open may take its occurrence from the ordinary peer and infer same-round
  distance. The consumed barrier-axis issue is recorded, not generalized to
  unrelated coordinate failures.

A recurrent barrier generation may carry a stable sub-generation phase in
addition to its logical round. Its coordinate contract is therefore
`(logical_round, phase)` rather than a rounded rational round:

- ordinary loop axes continue to require an integer affine map;
- only barrier-generation axes may use a phased affine map;
- one relation family must have a constant phase; an alternating phase remains
  `coordinate_phase_varies` until P2 splits the family;
- distinct phases of the same barrier obtain distinct zero-work Product C
  endpoints, while retaining the same storage, threshold and protocol facts;
- backend `Dependency.distance` is computed only from `logical_round`; the
  directed phase endpoint relation preserves the within-round ordering;
- an intentionally open barrier axis may inherit a phase only when all mapped
  relations for that flip agree on one phase.

This prevents a barrier map such as `round = generation / 2 + 1/2` from either
being rejected solely for its fixed half phase or being silently rounded. It
does not relax the integer-lattice rule for ordinary data coordinates.

A flip whose ordinary peer domains are all one-time remains a prefix boundary
endpoint. In addition, a flip with an incoming external predecessor and a total
touched domain of one logical coordinate is a prefix boundary endpoint, even
when its sole consumer is tagged with a recurrent loop axis. These are additive
rules: support for an external seed must not remove the ordinary one-time-domain
classification. Product C places that zero-work flip in `pre`, retains an
incoming external relation as `external_predecessor`, and records a consumer
relation as a `pre -> body` serial boundary. It must not manufacture a
one-iteration periodic barrier template merely to satisfy endpoint mapping.

For recurring flips, protocol topology is identified by the incoming/outgoing
direction and participant actor, not by the exact event kind or round distance
of each finite fragment. Under the same storage identity, Product C first finds
the maximal actor topologies, then assigns a one-sided prefix/suffix fragment to
the unique maximal topology that contains it. More than one compatible maximal
topology is reported as `relation_flip_topology_ambiguous`; it is never guessed.
This retains two opposite handoff protocols that share one storage while
merging their finite boundary phases. mbarrier slots are phases and do not enter
the identity; named-barrier numbers remain distinct.

If P1 region partitioning removes dependency-only controls from the scheduled
prefix/body/suffix inventory, their original EventWork and participant records
remain available to Product B. They are needed to prove that the complete
source-work share was deliberately discarded by the zero-cost policy. Losing
those records is a conversion-wiring error, not evidence that the source work
has no active event.

Within C, the original source and target endpoint kinds and signed relative
distance are preserved. Finite validity fragments are unioned before checking
periodic coverage. Cross-region relations become boundary-state records because
region sequencing supplies completion; they are not reintroduced as periodic
edges.

Coverage is checked against the dependency's mathematically valid source
window after clipping finite prefix/suffix evidence. Full clipped coverage is
exact. A contiguous interior observed in at least two logical rounds may be
conservatively extrapolated to the recurring edge, with the missing boundary
recorded in the audit. Evidence entirely outside the valid recurring window is
a serial boundary effect and does not create a body edge. A non-contiguous
interior remains `relation_finite_domain_not_periodic`; Product C does not fill
interior holes.

Required report fields:

- relation-ref to output disposition;
- original and mapped endpoints;
- source/target event kinds, distance and validity domain;
- flip grouping and contribution membership;
- relation inventory conservation counts.

## Product D: common structure assembly

`PipelinePlanAssembly` consumes Products A-C:

```text
Sequence(
  prefix serial region,
  Loop(periodic Pipeline C),
  suffix serial region,
)
```

Empty regions are omitted. Prefix and suffix use the existing serial-region
serializer. C uses the common `Pipeline` contract and is the only region with
cross-round dependencies. P3 receives no WS-specific alternative input.

Assembly is executable only when:

- every active local event has a template disposition;
- every required relation has a disposition;
- operation ownership is known and numeric costs meet backend requirements;
- the periodic body has a concrete positive trip count;
- serial regions and the periodic Pipeline satisfy their own contracts.

An unexecutable assembly retains Products A-C and exact requirements. It must
not collapse all local findings into `periodic_conversion_pending`.

## Conservation and diagnostic contract

The converter publishes three independent ledgers:

| Ledger | Conservation equation |
| --- | --- |
| Events | active + inactive + external = mapped + dependency-only + locally unresolved |
| Relations | non-empty P2 relations = periodic + serial + boundary + external + contracted + locally unresolved |
| Work | each source budget = sum of template allocations; no duplicated collective cost |

Diagnostics are stage-owned:

- `template_*`: event family, slot variant or placement issue;
- `work_*`: ownership/allocation/quantity issue;
- `relation_*`: endpoint, domain or flip grouping issue;
- `assembly_*`: backend-contract or region-composition issue;
- inherited `P1_*` and `P2_*` findings remain separate.

One unresolved event may account for several relations, but the report records
one root template finding plus affected relation references. It must not emit a
separate generic mapping error for every downstream relation.

## Implementation structure

```text
ws_projection/
  operation_templates.py   Product A
  template_work.py         Product B
  template_relations.py    Product C
  assembly.py              Product D
  contracts.py             immutable product/report contracts
  periodic.py              thin orchestrator only
```

Existing reusable components remain authoritative:

- coordinate/domain normalization in `coordinates.py`, `relations.py` and
  `templates.py`;
- operand projection and the existing workload ledger;
- selector contraction in `dispatch.py`;
- C-only region partition in `regions.py`;
- common `Operation`, `Dependency`, `Pipeline` and serial-region contracts.

`periodic.py` is retired as a monolithic interpreter. Its final form only calls
the four products, combines reports and returns their immutable results.

## Migration order

1. Add contracts and reports; extract Products A-D without changing behavior.
2. Replace the global `work.status != complete` return with independent Product
   A/C construction and Product B-local findings.
3. Enforce event/relation/work conservation in focused tests.
4. Connect existing slot-family, flip and C-only region products through the
   explicit event map.
5. Correct split collective work ownership through allocation fractions; do not
   alter P1/P2 event splitting.
6. Make the common assembly consume only complete stage products and retire old
   generic pending diagnostics.
7. Re-run GEMM/GQA, then the targeted WS cohort, then the full WS inventory.

Each step receives a code review before the next step. No catalog-specific
hotfix is accepted unless it changes an explicit contract above.

### Shared stage wiring

The public staged route and the diagnostic `api.py` stop-after route must call
the same WS projection-stage orchestrator.  Given source work, P1 execution
structure and raw P2 analysis, that orchestrator owns the ordered wiring of WS
task counts, workload ledgers, persistent averages, workload attachment and
periodic timing projection.  Both callers then pass the resulting projections
to `assemble_pipeline_output`; calling that assembler with raw WS P2 products
is a reportable wiring defect, not a WS semantic limitation.

The diagnostic route may stop before Program emission, but it must not omit
the products needed by the P2/P3 boundary.  Its P2 report records the periodic
projection report so a full-catalog scan observes the same WS readiness and
requirements as the staged timing route.

## Acceptance

- GEMM and GQA retain their reviewed P2 relation sets and current region policy.
- Their timing changes only when a documented work or dependency correction
  changes the common PipelinePlan.
- Conv1D/decode/MLA/FP8 mapping findings are attributable to one Product A/C
  root cause rather than multiplied downstream errors.
- Shared Expert and Attention backward participant fragments conserve each
  source work budget exactly once.
- Conv2D and DeltaNet retain executable conversion products while their inherited
  P2 findings remain visible and separate.
- Grouped Tight retains its genuine P1/P2 gaps without blocking independent
  template, relation or work reports.
- Persistent and non-persistent WS share Products A-D; persistent averaging is
  visible only in Product B.
- The four primary examples and all focused unit tests pass before a full WS
  inventory is used as acceptance evidence.

## Open question: persistent audit scalability

The 2026-11-03 full-WS audit had four cases that exceeded the 300-second audit
limit:

- `attention-dense-fp8-s8192`;
- `moe-grouped-gemm-tight`;
- `unmapped-gqa-ws-persistent-causal-8192`;
- `unmapped-gqa-ws-persistent-noncausal-8192`.

P1 marks all four scopes as persistent.  Keep these timeouts separate from
semantic failure counts.  The current working hypothesis is that the
persistent workload-average side path performs task/round substitution and
count aggregation whose cost grows with the represented loop population.  It
must not be treated as the confirmed root cause until stage timing separates:

For the current full-catalog latency milestone, these four persistent cases are
explicitly deferred.  General catalog scans must exclude them from the
completion and latency-coverage denominators; an intentional skip is not a
semantic failure or a missing-latency result.  Finish and account for the full
non-WS catalog first, then run these cases in a separate persistent-WS audit.
The separate audit retains the same semantic contracts and diagnostics below;
this policy changes only scheduling and acceptance accounting, not analysis
semantics.

The non-persistent `attention-mla-decode-split1-k8192` case is deferred by the
same full-scan mechanism.  Its current limitation is different: semantic
assembly completes, but TileSight backend search exceeds the 900-second case
limit.  This policy does not classify MLA as persistent and does not merge its
root cause with persistent workload averaging.  An explicit single-case audit
continues to run it; ordinary catalog acceptance excludes all five scalability
cases from its denominator.

1. persistent recognition and exact-task normalization;
2. per-operation invocation-count/average construction;
3. ordinary WS P2 protocol solving;
4. Products A-C, especially relation projection;
5. diagnostic report serialization.

Any later optimization must preserve the existing contract: averaging changes
only Product B quantities; it does not identify slot variants, barriers,
dependencies, or the periodic body.  Prefer symbolic sums, memoized expression
evaluation and compact audit summaries over materializing task/round instances.
Do not weaken semantic diagnostics merely to meet the audit timeout.

The same investigation also owns ordinary Pipeline operations whose local work
formula varies with the main Pipeline coordinate (for example a tail copy with a
symbolic extent).  Ordinary P2 must still see the symbolic loop coordinate.
Workload projection may separately evaluate the finite round domain and bind a
per-operation mean plus a nonuniformity report.  Do not create a second ordinary
averager: persistent WS and ordinary Pipeline work should share the compact
finite-domain evaluation mechanism while retaining their distinct dependency
and protocol paths.  See `non-ws-gap-ledger.md`, “Open question: work that varies
on the main Pipeline axis”.

## Barrier-generation coordinate resolver (2026-11-03)

The remaining coordinate findings are owned by the WS P2-to-`PipelinePlan`
projection.  They do not authorize P3 to reopen a P2 loop, and they do not
authorize the converter to inspect source IR.  A dedicated generation
coordinate resolver now runs after the P1 handoff-loop maps are registered and
before relations are projected.

The resolver consumes only published P2 facts: closed barrier generations,
protocol relation coordinate pairs, event domains, P1 handoff-loop maps and,
when needed later, persistent task provenance.  It classifies each barrier axis
once as one of:

- `entry_seed`: one closed generation produced by resolved one-time sites and
  consumed by a singleton occurrence in a mapped loop;
- `one_time`: a completely finite one-generation protocol;
- `finite_boundary`: a non-persistent, multi-generation protocol whose peers
  are all resolved one-time sites;
- `persistent_finite_boundary`: the same finite protocol inside an exact
  persistent task view only when every task axis has extent one and every peer
  is traced to a published task-operation instance;
- `recurrent_affine`: an affine recurring generation anchored by at least two
  paired observations;
- `undersampled_recurrent`: a recurring candidate with only one observation;
- `unresolved`: no valid published coordinate anchor.

Contribution/transaction relations are the canonical recurring anchors.  A
wait relation may provide the reverse anchor only when no contribution-side
anchor exists.  This distinction is necessary because a wait encodes the
distance from a barrier generation to its consumer; it does not redefine the
generation origin.  A single recurring observation is never promoted to an
affine map.

Finite boundary maps retain exact generation numbers for pairing, but their
projected relation kind is `boundary`; they cannot become periodic backend
edges.  Persistent task operations are excluded from the generic
finite-boundary rule.  The proven single-task case consumes exact P2 task
provenance.  A multi-task task-to-generation mapping remains unresolved until
an explicit task-coordinate map is available; it must not use averaged
workload as proof.

The report publishes one resolution record per generation axis, including its
classification, evidence relation refs, affected relation count and root issue.
Individual relation records retain local projection issues for audit, but the
summary no longer presents hundreds of occurrences as independent semantic
bugs.

Implementation order is bounded to this projection layer:

1. classify and project entry seeds and ordinary finite boundaries;
2. support contribution- and wait-anchored recurrent affine axes;
3. retain singleton recurring axes as minimum-observation findings;
4. add persistent task-coordinate consumption without altering dependency
   solving or workload averaging;
5. rerun the focused coordinate cohort, four primary examples and full WS
   inventory before changing P3.

Validation checkpoint `8508231`:

- local projection suites: 63 passed, 42 skipped by their existing optional
  environment markers;
- native coordinate/template tests on `tileops-jp`: 30 passed;
- focused coordinate cohort: all 15 previously affected cases were rerun;
  entry and finite axes no longer emit an unresolved coordinate root cause;
- four primary examples completed with unchanged timing: GEMM 1764.800 us,
  GQA 561.446 us, GELU 126.703 us and Sum 43.635 us;
- full 32-case WS inventory completed in 297 seconds with no report failures:
  14 complete, 17 with target requirements and one with the pre-existing named
  barrier diagnostic.

The full generation ledger contains 162 `recurrent_affine`, 11 `entry_seed`,
three `finite_boundary`, four `persistent_finite_boundary`, five `one_time` and
26 `undersampled_recurrent` axes.  There are no unresolved generation axes and
no `symbolic_coordinate_inventory_pending` requirement.  The 26 undersampled
axes remain eight case-level `periodic_model_minimum_observations_not_met`
requirements by design.  Their 137 relation-local missing-map records remain
available only as consequential audit evidence; they are not reported as 137
independent semantic failures.

Native artifacts are retained on `tileops-jp` under:

- `/data/home/ang.gao/development/ws-generation-coordinates-20261103-r1`;
- `/data/home/ang.gao/development/ws-generation-coordinates-20261103-r3`;
- `/data/home/ang.gao/development/ws-generation-coordinates-20261103-r7-examples`;
- `/data/home/ang.gao/development/ws-generation-coordinates-20261103-r8-full`.
