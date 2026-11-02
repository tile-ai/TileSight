# WS workload projection

Status: checkpoints 1 and 2A implemented, independently reviewed and validated.
Performance-template and timing projection remain pending. Protocol baseline: `c84ccb1`.
The current numeric binding contract is defined in
[WS workload side branch and P2 output binding](ws-unified-handoff-plan.md).

## Checkpoint 1: source-operation workload ledger

The ledger consumes BoundWorkload and P1 WSPreparedScope products. If P1 has a
complete ExactTaskView, it uses that view while retaining the original candidate
and source-instance maps for ownership. It also receives the already selected
CTA bindings. It does not read compiler IR, query runtime tensor values, infer
dependencies, or invoke P2 protocol/domain parsers.

One row describes one prepared operation instance. A source operation remains
one workload owner even if P2 splits its issuer into multiple thread events.
Each row retains its source work ID, prepared ID, role, phase, strictly enclosing
task axes and coordinates, retained temporal loop, declared single-invocation
quantities, active-round count and aggregate quantities. Incoming protocol
references stay externally owned and are excluded from local workload totals.

The original P1 candidate supplies prefix/body/suffix and setup/finalization
ownership. The ledger does not infer these phases from operation names. A header
belongs outside the loop it introduces. A prefix inside `w` but outside `sub_idx`
is counted once per `w`. Body work includes only its retained inner-loop rounds.
Expanded serial coordinates and their existing rational cost weights are
consumed once; task normalization adds no extra workload multiplier.

Structural predicates are evaluated with P1 bindings, a retained loop coordinate
and the captured participant ranges. The loop coordinate is used only for
numerical workload integration; the P1/P2 symbolic coordinate products are never
modified. Invariant work can be multiplied by the active-round count; varying
formulas are evaluated over the bounded finite domain. Exceeded numerical
integration budgets and unresolved structural counts become local ledger gaps.
This is expression evaluation, not execution of a kernel or its numerical body.

Known-false lazy value-selection guards count zero under the bound task/round.
Unknown lazy value guards retain the existing declared-operation work basis.
Unresolved alternatives are explicitly labeled as possible declared value work,
not measured executed work. They do not borrow P2's conservative read-occurrence
counts. A count gap or unknown byte/FLOP quantity remains unknown, never zero.
Unknown non-lazy guards (including access predicates) remain local gaps.
Protocol-only zero-work records remain references; no credits, thresholds,
transactions or generation maps are multiplied or averaged by this pass.

Numerical specialization uses the existing workload projection arithmetic.
Source CSE/fusion decisions remain authoritative: reused expressions retain
their zero local quantity and reuse-source reference. The ledger does not resolve
backend operand identities. Quantity identity includes metric, unit, basis,
memory scope and buffer reference, so unrelated byte counts are not conflated.

Known constant constructors (`tl.infinity` and `tirx.infinity`) retain an explicit
`value_reference` source fact with no quantities. Structure and P1 already retain
these identities. Omitting the source fact would incorrectly make them missing
workload entries. Their backend representation is a zero-duration value endpoint,
without memory effects or an inferred synchronization relation. Unknown calls do
not inherit this treatment.

Rows are grouped by source work, role, phase and task-axis ownership. Each group
records represented invocation totals, workload totals, distinct owned task
coordinates from the P1 owned-axis domains (including zero-work selected tasks),
and per-task means. Do not derive the denominator from nonzero rows. Setup and
finalization have denominator one. Outer prefixes use outer-task counts, not
leaf-task or summed role counts. Unknown components make the corresponding
aggregate unknown while preserving known row values and their diagnostics.
Variation is reported per operation; a kernel-level sum cannot replace these
per-operation quantities.

## Contracts and files

- `workload/ws_ledger/contracts.py`: instance rows, quantity totals and source
  aggregates, including count basis, approximation records and local gaps.
- `workload/ws_ledger/domains.py`: finite numeric workload domains over prepared
  predicates, with no protocol or dependency inference.
- `workload/ws_ledger/projection.py`: source ownership, formula specialization,
  aggregation and rational counting metadata.
- `workload/ws_ledger/reporting.py`: detached JSON report.
- `workload/projection.py`: expose existing single-invocation quantity binding
  independently of backend reuse-instance linking; ordinary results unchanged.
- `staged.py`: report the ledger after P1. P2 and P3 do not consume an incomplete
  timing projection merely because this report exists.

## Subsequent checkpoints

After ledger validation, the P1 side branch computes mean work per owner task.
The P2 output binder attaches these quantities using original operation identity;
it does not choose an actual task to stand for the others. Numerical replacement
requires the downstream scheduled invocation measure in the same owner domain,
as specified in the linked binding contract. Protocol counters are unchanged.

WS event/flip projection then translates the solved P2 maps into backend pipeline
events and dependencies, preserving source workload ownership. P3 assembles the
result as a pipeline loop. Final timing, HTML and Perfetto checks are a separate
acceptance checkpoint; a complete workload ledger alone does not establish them.

### Checkpoint 2: backend representation boundary

The pinned public backend (`75428c41b7a1127497151a3db4316a1223d342cf`)
accepts a fixed operation inventory and fixed-distance dependencies in each
`Pipeline`. A `Loop` repeats that inventory an integer number of times. Its
prologue and epilogue are separately composed regions; they do not expose an
arbitrary dependency from a one-time event to a selected body occurrence.

P2 already provides the required semantic relations. The remaining adapter must
translate their representation, not recompute issue order, barrier credits,
memory dependencies or source workload. Establish an explicit mapping table with:

- source endpoint and independent thread-event identity;
- owning source-work row, including zero-work and external references;
- original role-loop coordinate or barrier-generation coordinate;
- finite validity domain and original start/done endpoint;
- target operation, target iteration coordinate and resulting edge distance;
- workload allocation and any explicitly recorded approximation.

Barrier generations are not kernel iterations. For example, the main GEMM
report contains a contribution map from source rounds `0 + 3*j` to generations
`j`. Copying the generation number as a loop coordinate would change its physical
slot reuse distance. Likewise, GQA contains producer work over 64 rounds and
consumer bodies over rounds 1 through 63, plus finite startup and final PV work.
These domains cannot be silently padded or repeated to match one loop extent.

Inspect and validate the mapping before changing P3's WS boundary. A finite
dependency must not be silently widened to every iteration. Grouping all role
prefixes, bodies and suffixes into three global sequences is not an exact
encoding: it may remove valid overlap between roles. A representative task may
reuse the accepted per-operation means only after its event inventory and
entry/drain correspondence have been established. The previous checkpoints
define the averaging arithmetic, not this representative's selection rule.

The first adapter acceptance should compare projected finite event instances
against the existing P2 relations for GEMM and GQA, without invoking the legacy
parser. Check edge endpoints and distances, one-time work counts, independent
thread-event ownership, and unchanged barrier counters. A backend representation
limit is reported as a projection issue, not a new rejection in P1 or P2.

#### Checkpoint 2A: finite mapping reference

The reviewed first implementation publishes P2's existing occurrence domains
and builds a bounded finite mapping as a validation reference. This does not
select full expansion as the production performance template. It does not change
P3 or assign timing costs. New code is grouped under `semantics/ws_projection/`:
`contracts.py`, `finite.py` and `reporting.py`.

P2 exports one `EventDomain` per independent thread event, distinguishing
resolved, empty, inactive and unresolved states. Export uses P2's existing
occurrence policy; the adapter only consumes the resulting integer Series.
Possible masked-read assumptions remain relation-domain assumptions and never
become workload invocation counts. Original P2 findings and readiness are not
rewritten by this validation adapter.

Build all instances before edges, including isolated operations and closed
barrier generations with no wait. Flip inventory comes from the generation
solver's `closed_generations`, not from existing edges. Initial satisfaction
records never create a negative generation. External source ownership and
independent thread identities remain explicit; shared source work is referenced,
not allocated or duplicated at this checkpoint.

Ordinary relations map `k` to `k + distance`; mapped relations zip equal-length
coordinate Series, including constant (`step=0`) source coordinates. Boundary
anchors select the first or last coordinate in the complete active-domain union.
Evaluate separate validity clauses separately and then union their pairs; do
not cross-combine guards. Edge deduplication includes both instance identities
and both start/done endpoint kinds and retains relation provenance.

Unknown domains remain local requirements. A mapped coordinate outside a known
domain is a contract inconsistency, not an invitation to fabricate a node.
Exceeding the finite materialization budget discards the partial prefix and
reports an incomplete projection. The finite event graph also checks cycles,
identifying flip start and done as the same zero-cost event. Validation compares
GEMM/GQA inventory and edges against the independent finite reference in
`tests/test_ws_example_protocols.py`, then exports standalone reports with
`tools/validate_ws_finite_mapping.py`.

The report distinguishes projection completeness from upstream dependency
completeness. P1/P2 findings and P2 readiness remain present even when every known
edge was mapped or a materialization budget was exceeded. A complete known
subgraph cannot conceal missing upstream dependencies.

Checkpoint 2A validation (2026-11-02), native revision
`/data/home/ang.gao/development/ws-finite-projection-20261102-r2/`:

| Example | Thread-event instances | Flip instances | Dependency edges | Relation families | Projection findings |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEMM | 6,670 | 256 | 11,138 | 190 | 0 |
| GQA | 5,370 | 385 | 16,008 | 762 | 0 |

All 302 focused tests passed, including exact equality with the independent
finite event/edge reference for both examples. The ordinary example latency
baseline remains unchanged. `finite-mapping/` contains the full mapping tables
and summaries. These are validation graphs; no timing costs are assigned and
neither WS example is claimed to have completed Program/analyze integration.

```sh
python -m tools.validate_ws_finite_mapping --output-dir reports/ws-finite-mapping
```

## Validation and review

### Checkpoint 2B: finite timing integration

Use the validated finite graph as the first executable WS representation:
`Loop(1, Pipeline)`, with distance-zero edges between the original occurrences.
This preserves the solved startup/drain and slot-generation dependencies; it is
not the compact periodic performance template. The graph budget remains explicit.

P3-A compresses every adapted analyzed loop into a hard completion boundary.
P3-B keeps its existing boundary rule, and P3-C assembles the common pipeline
product. The public backend consumes only that final table. No legacy parser is
invoked.

The final P2 assembly in `scheduling_plan/pipeline_output/` adapts ordinary and WS
results into the same `PipelinePlan`. Original header/body instance IDs describe P1
ownership, while `pipeline.operations` describes the actual executable instances.
P3-A compresses registered boundaries, B applies its unchanged completion-boundary
rule, and C assembles every analyzed loop through the same path. `origin` is
provenance only. P3 does not dispatch on a WS flag, inspect barrier protocols, or
invoke another parser. Optional bound costs and external source references use
the same ownership checks for all inputs. Source-specific reports are retained
in the intake product rather than reconstructed in C.

Header ownership is restricted to operations originally attached to the boundary
node; a body operation cannot become a one-time header through adaptation.
Reports count all adapted analyzed loops and preserve their requirements and
source findings. An unresolved input requirement makes target projection pending
without reclassifying the structural assembly itself as a failure.

The unified intake and event projection do not establish timing acceptance.
Full finite expansion remains a validation representation: the initial GEMM
periodic search exceeded 17 minutes without producing a result and was stopped.
Search settings and constraints were not weakened. Public Program construction,
ordinary-example timing regression, and WS scheduling scalability are separate
validation items; successful construction must not be reported as completed WS
latency prediction.

The unified intake implementation passed independent review and 349 native tests
in `ws-timing-20261102-r8`. GEMM and GQA completed detached-table validation and
construction through the shared public operation/region binding (7,309 and 6,523
operation rows including control endpoints). GELU and Sum completed analysis at
126.7032036458077 and 43.63539435386268 microseconds respectively, unchanged from
the baseline. This run intentionally did not repeat the expensive full WS search.

Public event lowering is shared by all pipelines in `program_table/events.py`.
Ordinary start-target edges pass through. Done-target constraints receive an
explicit completion marker; outgoing done references use that marker, while
issue references keep the original operation start. Original iteration distances
are preserved. An explicitly instantaneous event (such as a barrier flip) has
one start/done identity. WS does not implement a separate backend binding rule.

Allocate ledger quantities once per prepared endpoint. Single-event collective
operations receive the full invocation work. Per-thread event partitions use P2
fractions, checked for conservation; multi-event collective work is not silently
divided. Zero-cost protocol endpoints retain all dependencies. Varying quantities
use the ledger's per-operation means, with the approximation in the report.
Incoming references have zero local cost only when P3 establishes their original
instance as owned by a preceding completed region; otherwise retain a requirement.

Bind GEMM using the official GemmOpSpec, not scalar arithmetic. Test allocation,
external ownership, detached-table round trips and both WS examples; compare
GELU/Sum against the previous complete baseline. Inspect numerical results and
Perfetto, not only report existence. Review implementation before acceptance.

Review the design before implementation and review code before acceptance.
Tests must cover nested task ownership, empty/conditional rounds, dimension
variation, unknown quantities, scalar-thread versus collective work, source CSE,
and no double counting when an operation has multiple P2 thread events. Run the
four main examples against the committed baseline, then inspect both persistent
GQA variants and Shared Expert. Compare hand-derived operation totals, not just
report existence. Preserve protocol products and ordinary example timings.

Native checkpoints are stored under
`/data/home/ang.gao/development/ws-workload-ledger-20261102-r*`. Revision r3 passed
291 tests and preserved the four primary example baseline states. GELU remained
126.7032036458077 microseconds and Sum 43.63539435386268 microseconds; GEMM and
GQA still require WS timing projection. Noncausal Persistent GQA passed both total
and per-consumer arithmetic checks: each consumer has 512 QK and 512 PV calls,
with 504 PV calls in the body and 8 in the suffix. The two consumers total
4,294,967,296 FLOPs per modeled CTA. Causal validation exposed the constant-value
inventory issue above; its report retained 32 missing-work records from four
source references rather than silently assigning zero.

`tools/validate_ws_workload_ledger.py` also supports `--case` for targeted runs
and `--reports-only` for auditing detached reports without recompiling. The
reports-only path uses each report's own family and attributes, so a missing
source-work record remains a visible finding instead of crashing the audit.
Shared Expert initially receives inventory and mean/total consistency checks;
these must not be described as the independent GEMM arithmetic oracle used for
Persistent GQA.

### Final checkpoint 1 validation (2026-11-02)

Revision r5 passed 292 tests and the four-example baseline comparison. Its three
targeted fixture processes all exited successfully. No GPU or NCU run was needed.

| Fixture | Ledger rows | GEMM invocations per modeled CTA | GEMM FLOPs | Ledger findings |
| --- | ---: | ---: | ---: | ---: |
| Persistent GQA, noncausal | 4,118 | 2,048 | 4,294,967,296 | 0 |
| Persistent GQA, causal | 3,670 | 1,040 | 2,181,038,080 | 0 |
| Shared Expert dense down | 189 | 4 | 8,388,608 | 0 |

Causal GQA has 238 source-operation aggregates with task-varying work; the report
preserves this variation alongside per-task means. Each consumer has 260 QK and
260 PV invocations, including 252 body PV invocations and 8 suffix invocations.
The 32 constant-reference gaps from r3 are now explicit zero-work identities.
The primary GEMM and GQA examples also have complete workload ledgers (77 and 309
rows respectively). Their overall staged status remains pending because this
checkpoint does not construct WS timing pipelines.

Reproduction, after activating the native environment and setting `PYTHONPATH`:

```sh
python -m pytest tests/test_ws_*.py tests/test_workload_binding.py tests/test_workload_expression_costs.py -q
python -m tools.validate_ws_examples --output-dir reports/ws-examples --baseline /path/to/n12/examples
python -m tools.validate_ws_workload_ledger --output-dir reports/ws-ledger
python -m tools.validate_ws_workload_ledger --reports-only --output-dir reports/ws-ledger
```

The final per-case reports and logs are retained under
`/data/home/ang.gao/development/ws-workload-ledger-20261102-r5/`.
Each `ledger-<case>/` directory contains its detached report and summary; each
`<case>.exit` records the process result. Four-example bundles are in `examples/`.
