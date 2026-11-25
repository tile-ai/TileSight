# Frontend open questions

This index records deferred frontend validation work. Backend capabilities and
cost models are tracked separately in
[TileSight backend open questions](tilesight-backend-open-questions.md).

## FE-01: semantic correctness of dependencies submitted to analyze

Decision (2026-11-06): record this item and validate it at a later date. This is
not authorization for an immediate dependency refactor, new scan or backend
workaround. Scope includes both ordinary and WS paths.

### What is established and what remains unverified

The [12-case periodic-search audit](periodic-search-failure-audit.md) establishes
that each failing input graph has a feasible resource ordering while the default
backend search fails. Its candidate checks preserve the submitted constraints,
costs and iteration distances. This is evidence for backend search incompleteness.

It does **not** establish that every submitted dependency faithfully represents
the kernel. A graph can be feasible while omitting a dependency, containing an
unnecessary dependency, or using an incorrect distance or event type. A
successful report, accepted Program, feasible witness or numeric latency is not
a substitute for frontend semantic validation. No current dependency defect is
asserted merely by opening this question.

### Future validation, in two separate layers

1. **Transfer fidelity:** trace P2/P3 dependency facts through PipelinePlan,
   Program-table construction, operation normalization and public Program
   binding. Track stable source/instance identities, source and target events,
   launch versus completion semantics, iteration coordinates/distances and
   explicit synchronization. Check that declared operation splitting/merging and
   zero-cost event replacements preserve the intended constraints, without
   losing edges or inventing stronger ordering. Use semantic correspondence for
   transformed graphs rather than requiring identical raw edge lists.
2. **Source semantics:** independently derive representative required orderings
   from middle IR and the selected structure under the recorded modeling
   assumptions, then compare with the frontend output. Cover RAW/WAR/WAW,
   partial writes and views, actor participation/overlap, launch order, async
   submit/wait, barrier contributions/generations, buffer reuse, cross-round
   distances and loop entry/exit state. Include WS first/last-round and serial
   boundary treatment. Check both missing and excessive constraints.

### Initial sample set

Start with the 12 cases already isolated by the audit, whose frozen Program
inputs and failing regions are identified in its evidence:

- P3 single-execution segments: BatchNorm, DeltaNet Raw, Gated DeltaNet Raw,
  MoE Align Count, and the tails of Shared Expert Down/Gate-Up.
- WS main loops: DeltaNet Native, GLA Native, W4A16 Decode/Dense, and Attention
  Backward KV4/KV16.

Use the four established examples as regression controls if implementation
changes follow. Expand validation according to affected contracts rather than
assuming one feasible schedule validates all kernels.

### Expected result

For each audited relation or region, retain the source evidence, expected event
ordering, emitted relation and result: confirmed, explained by an accepted
approximation, frontend defect, or unresolved. Attribute any defect to the
responsible pass before designing a fix. Keep the backend TS-01 finding and
this frontend verification status independent; neither closes the other.

Status: **deferred; full source-to-Program dependency audit not yet performed**.

### Reproducibility observation: RoPE output-store edge

The 2026-11-24 scoped-query regression comparison found an optional same-round
WAW edge in the old-catalog `rope-position-ids` case. Repeating the unchanged
`34f5611` source snapshot produced the edge in two of three runs and omitted it
in the third. The scoped-query snapshot also produced both forms. All observed
latencies were identical (3.013688485453581 microseconds), and operation costs
were unchanged. This is pre-existing output variability, not a demonstrated
regression from scoped queries.

The stores address `64*(i//4) + 8*(i%4) + j` and that expression plus 32,
with `0 <= i < 256` and `0 <= j < 8` (plus a common CTA offset). Their address
sets are disjoint: their residues modulo 64 are respectively 0..31 and 32..63.
The retained edge is therefore a conservative alias candidate, not a required
source dependency. A directed S6 probe labels it `WAW/possible_address_overlap`.
Future FE-01 work should locate why its admission varies across identical runs
and make the proof/result stable; equal latency does not close that question.

## FE-02: TopKTopP frontend analysis timeout

Decision (2026-11-18): defer investigation and optimization of
`v010-topktoppmaskfwdkernel-large`. This is a frontend performance question,
not evidence of a semantic failure or a TileSight scheduling failure.

The directed `frontend-work-binding-rest-r2` run exceeded its 240-second
frontend limit. Earlier runs completed: approximately 212 seconds in the
`cd6983f` full scan and 195 seconds in the first work-binding run. In the
completed first work-binding run, S4 took approximately 136.5 seconds,
S3 12 seconds, S5 1.7 seconds and S6 0.36 seconds. These are different runs,
not a controlled performance comparison; a regression has not been established.

Future work should reproduce under fixed code, input and resource conditions,
then profile S4 condition classification, representative selection and context
rebinding, including repeated queries and cache invalidation. Preserve the
existing semantic policies while investigating. Do not infer the timeout's
cause from the stage totals alone.

Update (2026-11-24): investigation resumed. At `34f5611`, the 300-second
frontend audit completed TopKSelect (S4: 228.76 seconds) but timed out TopKTopP
in S4. Both use the same S4 implementation; neither has a kernel-specific path.
The agreed CTA policy now binds CTA zero globally from launch facts, without
pre-querying every condition/extent or searching for a nonempty path. This is an
explicit representative model, not a claim of equal workload across CTAs.

The final directed CTA-zero run, with disjoint stores bypassing irrelevant
visibility checks, completed TopKSelect (S4: 193.94 seconds, unchanged latency).
TopKTopP still reached the 300-second frontend limit. At the last completed
rebind, 44 model rebinds accompanied 3,508 branch checks taking about 205 seconds
cumulatively; representative-iteration search took about 0.01 seconds. A separate
branch probe identified `st[1] == 0` in the temporal loop as the dominant repeated
condition. Its loop-carried definition may change when later branches in that
loop are selected, so simply skipping every earlier branch is not justified.
These runs are not a controlled hardware benchmark and do not establish a
general speedup factor.

Validation: 1,004 frontend tests passed. Five examples and TopKSelect preserved
their ProgramTable structure, operation work and dependency edges (excluding
new scenario assumptions and edge-list ordering), as well as their latency.
TopKTopP remains a frontend performance gap, not a cleared case.

Update (2026-11-24, loop publication): the TopKTopP fixture now explicitly
binds `k` to its runtime recipe (64 int32 elements filled with 50). Publication
reachability reuses the source graph's exact first-iteration entry edge at a
loop header and preserves query coordinate bindings across intervening
versions. The real-case query at `q=0` now proves `st[1] == 0` true; automatic
S4 classification still leaves the unbound predicate as `participant_filter`.
This is a query probe, not an end-to-end latency acceptance.

The complementary shared backedge case is a distinct remaining capability:
`state = k + 10; sync_threads()` at the end of a loop should supply `k + 9`
to the next iteration's pre-write read. Current queries return
`symbolic_recurrence`. Two strict expected-failure tests record this expected
behavior without permitting stale entry values or claiming support. Current-
round published reads and first-round reads are covered by passing tests.

Update (2026-11-24, limited S4 retry): the ordinary `symbolic_recurrence`
query-request path now selects the real TopKTopP first `st[1] == 0` condition
with `q=0`, using the supplied `k=50`. A request alone does not select a branch;
the representative query must return a literal. Initial experiments also
retried unrelated call-result failures and caused a TopKSelect timeout. The
final path excludes those failures and preserves the existing source-only
slot/phase protection; both regression causes have tests.

Final directed `frontend-s4-recurrence-r8` validation: 1,023 frontend tests
passed, four skipped, and two strict expected failures remain for FE-05.
Five examples and TopKSelect preserved their full ProgramTables (dependency
list order normalized) and latency relative to the CTA-zero baseline.
TopKSelect completed with the same query/rebind call counts as that baseline.
TopKTopP still timed out in S4 at 300 seconds; its last completed counters were
49 rebinds, 3,100 branch checks and 286 representative value queries. The first
query fix is verified, but neither full-case acceptance nor a performance
speedup is claimed. Broad S4 restructuring is deferred under FE-06.

Update (2026-11-24, scoped queries): representative queries now use private
request bindings instead of rewriting every definition context. Element-local
projection can forward closed, disjoint conditional writes to their common
published source. Writer lanes, source/model facts and selection assumptions
remain scoped independently. A selected single branch does not acquire the
unclosed-sibling interference obligation; retained alternatives still do.
The scoped-query tests cover both cases, assumption propagation, query-purpose
separation and temporary failures in shared source graphs. Frontend validation
passed 1,046 tests, with the two FE-05 expected failures retained.

This does not close FE-02: the final scoped-query full run still reached
the 300-second TopKTopP S4 limit. Its last completed measurements recorded
34 model rebuilds (184.42 seconds), 982 branch checks (62.26 seconds) and
83 representative value queries (7.46 seconds). These are partial counters
from one run, not a speedup benchmark. The remaining full-model rebuild and
branch re-analysis cost belongs to FE-06; no runtime simulation or expanded
shared-backedge support was introduced to bypass it.

Update (2026-11-24, approved participant approximation): ordinary unresolved
participant filters now use the existing factored `ignore_unresolved_condition`
model on their first unsuccessful exact/representative visit. All threads in
the remaining candidate domain participate in the modeled first path; resolved
thread bounds remain in force, and the source predicate is not a proved fact.
In the real TopKTopP directed run, `(moved >> 8) == settled[0]` is selected once
(about 3.35 seconds), instead of remaining pending for 28 checks (about 81
seconds in the preceding run). These are per-condition observations, not a
full-case speedup claim. Whole-loop refresh and other condition queries remain
separate costs; full-catalog scanning stays suspended until directed acceptance.
The completed r6 directed attempt still reaches the 300-second frontend limit
in S4. Its last counters show 59 refreshes (147.45 seconds) and 1,548 branch
checks (110.98 seconds). Thus the approved per-condition approximation is
verified, but FE-02 and FE-06 remain open and no latency is reported.

Status: **active investigation of branch re-analysis; no scan exclusion added**.

## FE-03: persistent causal GQA work-formula integration time

The 2026-11-20 directed v0.1.0 run of
`v010-gqa-persistent-causal-s8192-d128` completed S1–S5 with no findings or
source-audit errors. Metadata publication uses the explicitly approved,
reported `warp_metadata_publication_assumed` rule. Loop-count and causal-mask
formulas are now available; this is no longer an unresolved metadata query.

S5 took approximately 446 seconds (589 seconds for the complete directed run).
The noncausal case completed S5 in approximately 2.5 seconds in its separate
run. These timings are observations, not a controlled speed comparison.
Stack samples locate the remaining causal cost in finite mask counting and
per-axis work-view integration. Main-loop instructions are not expanded.

Future optimization should preserve exact prepared formulas, domain membership,
work totals and the existing integration budgets. Current integration reuses
identical expression/domain results and retries closed sums after outer-coordinate
substitution. A tested attempt to reorder all temporal domains before lanes was
discarded: it increased coordinate visits and introduced budget failures in four
previously resolved work profiles. Enumeration-order changes need real causal
mask coverage, not only synthetic timing tests.

Status: **remaining performance optimization deferred; no scan exclusion changed**.
This S5 result does not certify persistent S6/assembly or final latency.


## FE-04: runtime fixture values omitted from static input bindings

Decision (2026-11-24): address this after the v0.1.0 TopKTopP case completes
its analysis path. Do not broaden input binding during the current diagnosis.

The catalog separately declares runtime `inputs` recipes and static
`input_values` / `input_value_sources`. Validation checks agreement for explicitly
bound values, but does not detect omitted bindings. The initial v0.1.0 audit
found 264 `uniform` input declarations without a same-name static value; this
is an audit candidate count, not 264 confirmed analysis failures.
TopKTopP declared `k` as 64 int32 values filled with 50, yet passed no static
values. Its explicit `uniform_tensor` binding is now supplied and checked
against the existing runtime recipe.

Follow-up: design a consistent fixture-to-analysis value interface and audit
both catalogs. Preserve buffer/parameter identity, dtype conversion, views,
mutation and alias semantics; do not infer identity from names alone, silently
materialize large random inputs, or treat intermediate runtime results as
inputs. Determine which deterministic recipes can supply compact queryable
values and how intentionally unavailable values are recorded. Verify that
runtime and static consumers refer to the same declared fixture values and
that missing declarations are visible rather than silently lost.


## FE-05: shared publication carried through a noninitial loop header

Decision (2026-11-24): defer implementation at the user's request; first
continue the TopKTopP S4 branch-selection investigation. Keep loop headers and
the distinction between entry and carried definitions.

A minimal case initializes shared state before a loop, reads it at the start
of each iteration, then has thread zero overwrite it with `k + 10` followed by
CTA synchronization. First-iteration entry projection is supported. A later
iteration should read the completed preceding publication and obtain `k + 9`,
but currently returns `symbolic_recurrence`. The existing previous-overwrite
rule requires same-actor visibility and a direct store backedge, so it cannot
consume this cross-thread publication backedge. This is distinct from reading
an already completed publication in the current iteration, which is supported.

Retain the two strict expected-failure tests in
`tests/test_frontend_loop_publication.py`. Future work must use publication
and previous-iteration evidence together, without returning a stale entry
value, weakening visibility checks, or replaying arbitrary runtime recurrences.


## FE-06: reorganize S4 query, classification and selection order

Update (2026-11-24, scoped model view): the approved first migration now owns
selection updates in one ScenarioView, isolates evidence snapshots, and replays
unchanged structural products with validated incoming contexts and references.
Every graph update still invalidates all value queries and WS control-use
analysis. Changes inside a loop rebuild that entire loop, so this does not yet
close the repeated-analysis cost for a large loop with many selections. Branch
classification and fallback ordering remain unchanged. Finer loop-local updates
need explicit treatment of backedge-dependent earlier queries; they must not be
implemented as incomplete context-ID-based result caching.

The newly exposed first-round publication gap is handled separately by the
common loop-entry proof: after another synchronization, untouched elements can
inherit their previous publication. Unknown/noninitial recurrence remains
FE-05; no runtime state simulation is introduced.

Decision (2026-11-24): defer the broader S4 refactor. The current change is
limited to ordinary predicates unresolved as `symbolic_recurrence` that do not
enter the existing numerical/representative query path. Other unresolved
reasons remain on their original paths. A relevant loop-header reference may
request a representative query without asserting the predicate's role or truth.
Already resolved predicates retain their existing path; WS selection remains
separate. Election and periodic-selector protections remain in force.

The pending redesign should specify which evidence each step consumes:
query readiness, relevant temporal axes (including header-mediated state),
predicate roles, legal representative coordinates, thread/logical factors,
unknown-condition approximation, and re-analysis after model changes. Avoid
requiring full recurrence classification before a representative query that
could resolve the condition. Keep coordinates used for selection separate
from symbolic address/dependency coordinates; retain nested path premises and
unrelated unknown-axis independence. Review repeated pending-list rescans and
context rebuilding only after the selection contract is clear. Do not replace
this work with cross-revision publication-index caching infrastructure.


## Coarse S4 timeout fallback: data-derived loop counts

The optional timeout route now produces a marked serial estimate for TopKTopP.
It is not a guarantee that every timed-out program has statically available loop
counts. A 120-second audit limit also interrupted otherwise solvable TopKSelect
and the two v0.1.0 persistent GQA cases. Their coarse first-arm model still needs
`l_span` / task-metadata-derived loop counts; these are reported as requirements,
not replaced by invented numbers. The existing while-two-round policy does not
justify applying two rounds to arbitrary unknown for loops.

Keep the S4 limit configurable (default None). TopKSelect normal S4 completes with
a wider limit; use separate normal/coarse coverage and compare timeout settings
before treating loss of latency as a parser regression. Any future extension of
coarse loop-count modeling must specify which bounded source facts survive
first-arm selection. Do not reintroduce expensive memory/state tracing merely to
make this intentionally cheap route act like ordinary S4.
