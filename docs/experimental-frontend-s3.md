# Experimental operation frontend (S1–S3)

This opt-in path does not replace `profile_staged_request`. It reads the captured
middle IR directly and creates stable source/instance identities. `analyze_s3`
stops before representative selection; `analyze_s4` adds scenario selection. Both
stop before work binding, dependencies and backend assembly.

| Stage | Reads | Produces | Does not do |
|---|---|---|---|
| S1 | Middle IR, call vocabulary, input declarations | Statement/operation inventory, typed expression occurrences, source identities, buffer views and WS evidence | Resolve addresses, price operations, expand loops |
| S2 | S1 branches and literal predicates | Selected edges, inactive source records, condition attachments | Choose representative rounds or data-dependent branches |
| S3 | Selected tree, definitions, declared input values | Versioned execution contexts, operand values/addresses, symbolic or exact thread domains | Generate dependencies or fill work quantities |
| S4 | S3 source tree, contexts, resolved facts and launch domains | Representative scenario, model definition/context view, selections and work variation references | Bind work quantities, expand loops, solve dependencies |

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

Shared-memory producer coordinates are not yet projected through a publication
snapshot to consumer coordinates. A predicate retaining those coordinates is a
conservative participation candidate, not proof that its consumer really has a
thread-dependent path. Recovering such source-level numerical branch policies
requires storage/version, writer coverage and synchronization evidence; dropping
producer guards or treating every shared read as opaque numerical data would
hide genuine thread dependencies. This limitation is separate from exact input
table lookup and from the resolved participant domains of direct thread filters.
