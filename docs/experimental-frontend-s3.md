# Experimental operation frontend (S1–S5)

This opt-in path does not replace `profile_staged_request`. It reads the captured
middle IR directly and creates stable source/instance identities. `analyze_s3`
stops before representative selection; `analyze_s4` adds scenario selection and
`analyze_s5` adds operation work profiles. All stop before dependencies and
backend assembly.

| Stage | Reads | Produces | Does not do |
|---|---|---|---|
| S1 | Middle IR, call vocabulary, input declarations | Statement/operation inventory, typed expression occurrences, source identities, buffer views and WS evidence | Resolve addresses, price operations, expand loops |
| S2 | S1 branches and literal predicates | Selected edges, inactive source records, condition attachments | Choose representative rounds or data-dependent branches |
| S3 | Selected tree, definitions, declared input values | Versioned execution contexts, operand values/addresses, symbolic or exact thread domains | Generate dependencies or fill work quantities |
| S4 | S3 source tree, contexts, resolved facts and launch domains | Representative scenario, model definition/context view, selections and work variation references | Bind work quantities, expand loops, solve dependencies |
| S5 | S4 operation facts, effective guards, axis domains and variation references | Local quantities, per-axis work profiles, bounded totals/means and slice interface | Change contexts or actors, expand operation graphs, solve dependencies |

`frontend/contracts.py` defines the records. `source_operations` retains the
source inventory; `operations` receives S3 facts. Selected branches retain their
source shells with an explicit `selected_edge` in this first implementation.
Consumers must traverse the selected view, not concatenate both source arms.

Known symbolic addresses are distinct from unknown data values. Buffer storage
identity and view layout are separate. An address locator is not a data read;
loads inside its index still are. Expressions retain native typed IR in memory;
JSON expression strings are display fields, never a semantic lookup key.

Context propagation uses enter/children/exit traversal. A sequence consumes its
predecessor's definition and memory versions. Branches keep isolated versions and
guarded joins; loops predeclare recurrence headers and retain zero-trip exits.
Only proved scalar local `x = x + constant` recurrences are closed symbolically.
Other loop state remains explicit. The path does not execute or expand a loop.

WS hints and confirmed scope evidence are distinct. Compiler markers or static
thread partitions with a common barrier slot and contribution/wait roles mark a
scope. A shared barrier allocation alone is only a candidate hint. Generation
pairing, symbolic slot-domain closure, named-barrier coupling and full WS
grouping are not implemented here.

## Validation

Run in an environment containing the pinned TileLang version:

```console
python -m pytest tests/test_frontend_s3.py tests/test_frontend_s4.py -q
python tools/frontend_s3_scan.py --suites examples baseline tileops-v0.1.0 \
  --compare-existing --output /new/unique/output --jobs 8 --timeout 180
```

The two TileOps catalogs are fixed independently: `baseline` is commit
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`; `tileops-v0.1.0` is
`f7e03a75943550060729167a54f8bfe2f9f242d3`. Each case runs in its own process,
preventing one checkout's Python imports from contaminating the other. The
catalog's factory, parameters and supplied input values are reused without Op
dispatch or autotuning.
The existing full-scan deferrals remain explicit `deferred` rows. A focused
`--case` or `--include-deferred` is required to probe them.

Reports separate entry/capture failure, timeout, source-inventory/context
invariant failure, unresolved semantic fields, and old/new precision/value
differences. The optional old-path comparison is read-only and never populates
the new result. It compares corresponding loop bounds and leaf-operation thread
counts; it is not a full semantic equivalence proof. The native-IR inventory audit
also checks that loops, stores and calls were not lost, and that each active
operation retains ancestor loop axes and branch conditions.

## Current implementation frontier

An executed S3 report does **not** mean all S3 capability has migrated. Shared
publication, general shared-value tracing, guarded memory joins beyond supported
selection, general recurrence solving, arbitrary pointer/view conversions and
unknown external call descriptions remain local unresolved facts. Feasibility
and dependency actor assignment are not completed. No fallback replaces these
with guessed values. S4–S7 are not invoked and no latency is claimed.

Keep this path opt-in until the independent audit and dual-catalog differences
have been adjudicated. Existing production entry points remain unchanged.


## S3 finite input queries and activation

Supplied immutable inputs can be queried over a finite symbolic index domain.
The query uses inherited stable path facts to prune coordinate candidates and
has a 65,536-visit budget. It does not clone operations or execute a loop body.
An exhausted budget, any potentially invalid index, incomplete supplied values,
unknown write version or incompatible view remains unresolved. Integer value
ranges can prove a predicate; a range never replaces a scalar with an invented
value. Range proxies preserve native buffer/storage and symbol identities.

`participants.activation` records whether the current path can execute, separately
from `count` / `exact_points`, which describe physical membership **when active**.
An unknown predicate on immutable input and logical/temporal coordinates does
not erase a known thread subset. Local state, unknown calls and thread-indexed
reads require their own participation evidence. An inactive operation remains
in the source inventory; S4 may select its enclosing branch out of the model.

## S4 representative scenarios

Use `analyze_s4(...)` or pass `--stop-after S4` to the dual-catalog runner.
The runner's optional old-path comparison always compares the source S3 product,
not a representative model against an unselected source tree.

S4 makes a separate model snapshot and preserves source contexts/definitions.
It chooses one launch-valid CTA in x-fast linear order, rejecting candidates
whose payload is provably inactive. Unknown path feasibility is not evidence of
unreachability; scenario metadata states this limitation. A finite search budget
produces a local finding instead of an arbitrary coordinate.

Branches are processed in source order. Exact predicates are selected first;
logical masks and physical-thread filters retain their domains. For ordinary
structural temporal branches, the first feasible iteration tuple is queried
against supplied inputs before any permitted data fallback. That tuple is only
selection evidence: actual addresses and temporal domains remain symbolic.
Modulo and bitwise temporal predicates are not assumed to be ordinary branches;
without access-variant evidence they remain an explicit topology requirement.
WS guards are not selected by the representative-round policy.

Every selection rebinds through the S3 builder, including successor definitions,
merges and loop exits. A selected arm exports values, not its scoped conditions.
Modeled source guards are retained for audit and removed from effective model
constraints. Selection snapshots keep the evidence context and definition view
available after later revisions. No original S3 records are mutated.

Per-operation `work_variations` records temporal domains and free-axis references
in operands, nested counts and participation. These are inputs to S5, not bound
work quantities. Unknown operands remain listed. No S5/S6/S7 parser is called.

### S3 provenance consumed by S4

Operands expose `attribution`; branches expose `predicate_attribution`. Both
record value axes separately from address axes, numerical data reads, unresolved
semantic sources and unresolved recurrences, together with context revision.
An unknown numerical value does not imply incomplete provenance. Conversely,
unknown calls/effects or an unmatched private-memory definition are not evidence
that a predicate is merely numerical. This information does not replace physical
participant domains or resolve the value of shared memory.

The attribution query walks a memoized definition graph. It retains conditions
of guarded definitions and matches stores to the queried element before treating
them as covering writes. For numerical arrays, uncertain element aliasing unions
possible value origins and is reported separately as address uncertainty. This
does not prove a value or erase possible thread/loop origins. Private integer
state with unmatched definitions and pure unresolved state recurrences remain
incomplete. It does not replay loop iterations. A solved coordinate recurrence
takes precedence over the original memory-read syntax.

Write scopes come from registered operand effects. Source operands and address
index reads are not destinations. Opaque calls invalidate nonlocal allocations
and all local allocations whose pointer is exposed anywhere in the source,
including through casts; unknown pointer targets disable narrowing. Unregistered
calls remain unexplained even when their possible write scope is bounded.

Registered memory effects union possible source-region origins, scalar value
arguments and any destination state not proved overwritten. Write coverage
requires matching storage identity as well as layout and element containment.
Effect-local conditions retain an unresolved provenance obligation. A positive
loop extent permits dropping an entry value only for an unconditional covering
last store in a loop without early exits. None of these attribution rules
execute memory transfers or substitute numerical data into addresses.

S4 closes representative-loop queries over the predicate's relevant axes, their
domain dependencies, and connected path constraints. Unrelated surrounding loops
need not have concrete extents. A coordinate used only in an input address may
be bound temporarily to query supplied values; it is not by itself evidence of
a structural branch or a global CTA constraint. Exact supplied input values may
still reject an inactive CTA. All operations share the selected CTA context.

Complete ordinary numerical predicates may use the recorded first-arm model
assumption after exact queries. This does not assert runtime truth or uniform
physical participation. Thread predicates, logical masks, WS branches, direct
periodic coordinate predicates and incomplete semantics retain their separate
handling. Thus `a[k % 2] > 0` is a numerical predicate, whereas `k % 2 == 0`
is a periodic coordinate predicate. Modeled guards remain in source provenance
and are removed from effective constraints when S3 rebuilds the selected model.

An unresolved enclosing numerical activation is a path premise, not another
expression that must be evaluated before selecting an inner temporal branch.
Established structural constraints still restrict feasible representative
coordinates, and unresolved activation remains recorded on retained operations.
The source S3 comparison does not certify S4 policy equivalence: acceptance must
also compare selected arms and representative evidence at matching source nodes.

### Shared publication and cluster descriptions

S3 records a shared-memory publication snapshot at a proved full-CTA shared
sync. Bounded element queries preserve writer identity and bind writer
coordinates separately from consumer coordinates. A literal is returned only
when all covered candidates agree. Different known values restore the consumer
index's value dependency. Pure unknown numerical data retains the existing S4
numerical-path policy; that policy is not proof of uniform runtime participation.

Coverage requires compatible compact views, a unique writer per element,
finite proven writer coordinates and no intervening unpublished writes. Missing
elements, competing writers, explicit strides without injectivity evidence,
parallel writers, active-loop backedges and unexplained effects retain the
original unresolved provenance. Named/partial/grid/cluster sync does not silently
become a full-CTA publication. No loop body or dependency event is cloned.

Registered cluster rank uses inherited cluster dimensions and CTA coordinates.
Cluster synchronization is recorded as protocol semantics. The fixed
`tileops::cluster_load_u32` helper has a remote shared read effect and peer-CTA
operand; it never returns the local shared element as the remote value. This
description does not implement cluster-wide dependency scheduling.

## S5 operation work profiles

### Ordinary Boolean factors and model conditions

S3 and S4 factor conditions by Boolean expression, not by nesting depth. A true
conjunction (or a false disjunction) contributes separately required literals;
negation changes polarity. A true disjunction stays a disjunction. CTA legality,
thread restrictions, logical masks and temporal representative choices must
not absorb unrelated data predicates from the same expression.

Ordinary participants retain `candidate_domain`: the physical domain satisfying
proved factors, with its remaining `residual_guard_refs`. Its count is an upper
bound on participation, **not** an execution count. Existing `count` and
`exact_points` continue to describe final membership. Unknown data must not
erase a known `tx < 256` restriction, whether written in another branch or in
the same `and` expression. WS keeps its previous participant contract.

S4 separately records full attribution and numerical predicate-role evidence.
Value origins exclude coordinates used only to select a definition or shuffle
lane; full control/operand provenance remains unchanged. Lexicographic value
comparisons with an equal-value index tie breaker are ordinary numerical
selection. Coordinate comparisons with unknown bounds remain domain guards.
Unexplained call effects are not eligible for numerical fallback.

For mixed conjunctions, S4 records each numerical/temporal choice and creates a
model-only residual predicate. It preserves both source operation identities
and source reachability. Contexts, branch result merges and S5 use that same
residual predicate; S5 never re-applies removed source factors. This adds no
synthetic memory operations or costs and does not expand loops. These model
choices are disabled inside WS.

During ordinary S4 selection, condition facts and provenance are queried on
demand. Complete operation values, participant domains and operand attribution
are materialized once for the final model revision before returning the stage
product. Intermediate rebindings have no downstream consumers. Equivalent resolved physical domains share an enumeration
cache; residual activation guards remain separate and are never cached away.

Ordinary input-table queries bind supplied scalar shape parameters before
checking the table's shape. Registered scalar streaming-load helpers expose a
single read and a returned data value; S5 counts the returned scalar width.
Neither rule licenses execution of arbitrary external functions.

### S0 expression control-flow normalization

The experimental entry first exposes lazy `tirx.if_then_else` expressions as
ordinary branch nodes. Each arm defines an analysis-only temporary; S3's existing
versioned definitions merge those values at the branch exit. The consuming store
or call remains after the merge. There are no temporary memory allocations or
synthetic arithmetic costs, and no loop is expanded. Eager `Select` is unchanged.

S0 builds an occurrence overlay over the immutable captured IR. Original
expression paths remain source-operation identities; synthetic uses have
distinct paths. The report's `normalizations` records connect the source
expression, branch, condition, arm nodes and result symbol. The source inventory
audit checks both retained expressions and explicitly normalized source calls.

S0 does not choose paths or solve conditions. The generated branches use the
same S2-S4 policies as statement branches: numerical representative choices are
reported as model assumptions, while physical participation, logical masks and
WS guards retain their respective treatment. Source reachability is preserved
even after model selection. An unknown external predicate remains subject to
the existing semantic/provenance requirements; exposing it does not explain it.

This changes the model for formerly hidden numerical value branches: a selected
representative arm supplies work and values, instead of S5 independently
rejecting its unresolved local guard. It does not assert that the selected arm
is the runtime path for every element.

Use `analyze_s5(...)` or `--stop-after S5`. S5 creates a new operation-work
snapshot; S4 structure, contexts, participants and representative choices remain
unchanged. Production analysis is not routed through this experimental path.

`frontend/work/rules.py` maps registered semantics and resolved operand metadata
to per-invocation quantities. Address/value construction and synchronization have
an explicit `dependency_only` disposition. Unknown externs are not assigned zero
cost. Tile quantities already cover physical participation; scalar memory uses
access lanes and effect predicates. Unknown values/offsets do not block known
byte widths, but an unresolved extent does not become a known count.

`profiles.py` prepares each operation/metric formula once from effective model
guards and its own context domains. Source guards remain audit-only. Parallel
tile domains do not multiply by CTA size; independent Vectorized loops remain
per-thread work, as recorded by the retained loop `source_kind`. A tile declared inside a proved
thread group retains that entry evidence; later mixed thread/logical restrictions
without a coordinate map remain local gaps. Vector effect masks currently need
a lane-count rule. A temporal domain depending on spatial coordinates may have
a valid total while its per-round view remains unresolved.

`integrate.py` consumes prepared expressions and domains only. It uses constant,
low-degree polynomial and linear guard interval sums, then bounded coordinate
substitution. It never calls the value resolver or expands operation graphs.
Numerical power sums use Python integers to avoid intermediate int64 overflow;
unsupported symbolic integer ranges retain a local gap. Budgets and timings are
reported separately for preparation and integration.

Profiles retain the integrand, context revision, count domains, per-axis views,
total, active-round count and full-domain mean denominator. Empty domains have
no mean; unknown/nonempty conditions remain explicit. `integrate_profile(...)`
restricts the original domain and formula, so nonuniform thread slices are not
allocated by population ratio. S6 dependency parsing and S7 backend assembly are
not implemented by S5, and a generated work report does not imply latency.

WS integer arithmetic currently retains raw quantities. The older policy for
omitting proved control-only WS instruction cost has not been migrated into
this experimental S5; no general integer/WS zero-cost assumption is made.

### Call effects used by S3

The experimental S1 adapter registers the pinned scalar `tl.fast_rcp`,
`tl.ieee_fdiv`, CUDA `__fdividef`, and packed `tl.min2/max2` signatures as
value-only computations. Their operands retain numerical provenance; these
calls do not create writes to exposed allocations. Unverified signatures and
other external symbols retain unknown semantics.

`tl.ptx_cp_async(dst, src, count[, predicate])` writes only its destination and
may read its source. `transfer` records the argument positions, logical-element
count unit, optional source predicate, zero-fill action when that predicate is
false, and asynchronous group completion. The predicate does not suppress the
destination write, and recognizing the transfer does not prove completion or
make its result statically readable. `tl.atomic_max_elem_op(dst, value[, order])`
has a read/write effect on its destination and a separate value operand; it does
not invalidate unrelated storage. Argument expressions are still evaluated.

These descriptions are consumed by S3's existing definition/effect machinery,
not by a legacy parser. They do not add S5 cost rules: unsupported costs remain
explicit findings even after source attribution becomes complete. Direct shared
value tracing and finite-loop exit queries are separate pending work.

Additional pinned call contracts cover `tl.ieee_add/mul`, packed `tl.abs2/mul2`,
the scalar `tl.rng_init/rng_rand/rng_rand_float` forms, and `tl.warp_reduce_max`.
RNG operations carry an `implicit_state` description (per-thread curand state,
initialization or sampling, write or read/write); they do not invalidate IR
buffers and are not pure arithmetic. S3 leaves sample values unresolved while
recording their numerical origin, without executing the generator. The state
description preserves the need to bind samples to the lowering-selected
initialization; this is not a completed dependency graph or a simulation.

Warp max is a synchronous collective whose value input is argument 0 and whose
result is distributed to warp lanes. It remains non-static. Its `collective`
description distinguishes it from shuffle operations: S5 retains an unregistered
cost finding until a reduction work rule exists. IEEE and packed arithmetic
registration likewise does not invent pricing. The existing RNG counting rules
can now consume the registered random operations.
