# WS workload projection

Status: checkpoint 1 implemented, independently reviewed and validated.
Performance-template and timing projection remain pending. Protocol baseline: `c84ccb1`.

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

After ledger validation, choose performance-template representatives. For
invariant local work, an operation with represented multiplicity M over T owned
tasks and R representative invocations has weight M/(T*R). If dimensions vary,
use the already integrated per-operation quantity totals instead. A source with
positive represented work and zero representative work requires another template
component. Do not silently omit it or average protocol counters.

WS event/flip projection then translates the solved P2 maps into backend pipeline
events and dependencies, preserving source workload ownership. P3 assembles the
result as a pipeline loop. Final timing, HTML and Perfetto checks are a separate
acceptance checkpoint; a complete workload ledger alone does not establish them.

## Validation and review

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
