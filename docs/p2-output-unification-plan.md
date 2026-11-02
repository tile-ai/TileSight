# Unified P2 output and P3 intake

Status: implemented; design and code independently reviewed; native focused and
targeted validation passed. Baseline: `9850650`.

## Objective and scope

P2 exposes one `PipelinePlan` contract for ordinary, WS and persistent WS
loops. P3 receives one `PipelineOutput` container and does not accept a separate
WS projection or an optional replacement list. Persistent workload averaging
remains a P1 side product consumed at WS output binding, not by the solver.

This increment closes the interface and removes the temporary intake. It does
not claim that the still-pending WS periodic converter produces executable
pipelines. Incomplete WS output uses the same contract with explicit requirements
and no executable placeholder. Periodic conversion and full WS latency retain
their separate acceptance criteria in `ws-periodic-projection-plan.md`.

## Current interfaces to retire

- `composition/inputs.py`: `AnalyzedLoopInput`, `ordinary_loop_inputs` and
  `prepare_loop_inputs(analysis, projections)`.
- `reduce_regions(analysis, loop_inputs=...)`: the second input and implicit
  ordinary-only fallback.
- `ReductionPlan.loop_inputs`: the redundant parallel inventory.
- `staged.py`: the `P3-input` WS-specific assembly call.

The current raw ordinary `pipeline_contracts.PipelinePlan` becomes
`PipelineRelations`. It remains internal to ordinary inference and its reports;
the name `PipelinePlan` denotes only the final common output. No alias preserves
the retired constructor or intake. WS protocol plans remain internal P2 products.

## Common contract

`pipeline_output/contracts.py` defines:

- `PipelinePlan`: scope and source-boundary identity; origin for provenance only;
  source header/body ownership; periodic body (operation IDs and event edges);
  trip count, symbolic coordinate reference and resolved domain; already-bound
  operation rows where provided; external cost-owner references; requirements
  and inherited report records.
- `PipelineOutput`: P1 execution structure for P3's outer traversal; a tuple of
  common plans; deferred-scope records; the remaining outside-instance inventory.
  It exposes input identity but contains no raw ordinary/WS solver result.

Header/body source identities differ from derived event-operation identities.
Both are retained. An unprojected plan has no executable body, operations, trip
count or coordinate and must carry a specific requirement. A constructed body
with an unknown trip count or local findings retains its known edges and
coordinate; requirements prevent claiming complete latency. Successful zero-trip
loops remain distinct from incomplete loops. Reports preserve source diagnostics,
conservative assumptions and averaging findings without reparsing them.

Move the small shared `Pipeline` and `Dependency` data contracts to
`semantics/model_facts.py`, beside existing shared operation/quantity contracts.
P3's program table imports them, as it already imports `Operation`. P2 output
must not import P3 traversal, dependency inference or assembly modules.

## Output assembly

`pipeline_output/assembly.py::assemble_pipeline_output` runs at the P2 exit.

1. Validate existing raw ordinary bindings and outside ownership before adapting.
2. Copy ordinary endpoints, same-round and cross-round relations, iteration
   treatment and reports to the common plan. Do not recompute dependencies.
3. Copy WS projection results and source ownership to the same plan. Both WS
   variants use this path. Missing conversion produces an explicit incomplete
   common plan; it never disappears from the output. In particular, the pass-report
   API may not supply a projection: retain raw WS P2/prepared diagnostics and
   assumptions in that common plan, not only a missing-conversion reason.
4. Require unique scopes/boundaries, reject duplicate or unowned projections,
   validate header/body ownership and derive outside instances from the union
   of all plan bodies. Preserve source inventory order.
5. Return one `PipelineOutput`. Source-specific adaptation ends here.

Ordinary inherited-findings extraction moves out of `composition` into this P2
assembly package. Legacy report callers import the same helper; they do not
retain a second implementation. This increment does not remove the separate
historical region-layout/report API, which is not the current A/B/C route.

`pipeline_output/reporting.py` provides a detached report with plan readiness,
scope/boundary ownership, operation and edge counts, loop domain, requirements
and source reports. Stage success and executable readiness are distinct.

## P3 and callers

`reduce_regions(output)` accepts only `PipelineOutput`. A uses common plans to
compress the source boundary, B treats it as the existing hard boundary, and C
copies its body/count/operation rows into the program table. None selects logic
from WS/persistent origin. Keep ordinary outer structure traversal unchanged.

Rename the active reduction record's `pipeline_analysis` field to
`pipeline_output`, and consume `pipeline_output.plans` instead of `loop_inputs`.
Migrate staged execution, the pass-report API and active A/B/C tests together.
Legacy layout consumers of raw analysis are unchanged and remain explicitly
separate; do not add a raw-analysis compatibility branch to `reduce_regions`.

## Implementation and validation order

1. Review this design before changing source code.
2. Introduce the shared data contracts, final output assembly and output report;
   rename the internal ordinary product.
3. Migrate A/B/C and every active entry to the single input, then delete the old
   intake module and redundant fields. Update tests to construct explicit P2
   output; do not retain compatibility wrappers to make tests pass.
4. Test mixed ordinary/WS plans, nested outer loops, source ownership, operation
   identity, external owners, zero/unknown rounds, missing/duplicate/extra WS
   projections and preserved diagnostics. Reject raw/dual P3 inputs explicitly.
5. Independently review code. Run focused local tests and native four-example
   checks. GELU/Sum timing and reports must remain unchanged; GEMM/GQA must retain
   their known pending converter findings without finite-main-loop fallback.
6. Verify persistent/nonpersistent uniformity using actual output products and
   focused targeted cases, not a full-corpus scan. Record the outcome and any
   newly discovered semantic gap; do not silently change parsing policy.

Completion means the old P3 intake is deleted and every active A/B/C invocation
receives the same final P2 contract. Full WS timing is not an acceptance claim
of this interface-only checkpoint.

## Validation checkpoint

The native focused suite passed 208 tests. The four main examples retained their
previous results: GELU 126.7032036458077 us, Sum 43.63539435386268 us, and explicit
pending periodic-converter reports for GEMM/GQA. No finite main-loop fallback
was invoked. The new P2 output report is emitted by both staged execution and
the independent `stop_after='pipeline-analysis'` API.

Native results are retained under
`/data/home/ang.gao/development/ws-timing-20261102-r23/`. The `examples` directory
contains the model reports; `targeted` contains pass reports for Shared Expert
and both persistent GQA variants. Targeted validation asserts that P3 receives
only `PipelineOutput`/`PipelinePlan` and that every WS source report survives
unchanged when executable conversion is unavailable.

All three targeted cases completed successfully. Each produced one common plan
and retained the expected unavailable-conversion requirement. The complete WS
source report (including diagnostics and assumptions) matched the copy in the
common output. These checks validate the output contract, not executable WS
timing. The full native validation command exited with code 0.

The four example bundles also export `pipeline-output.json`, linked from the
HTML report. Re-rendering the saved native payloads verified exact JSON equality
and the links without repeating model execution.
