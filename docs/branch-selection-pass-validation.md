# Branch Selection: Frozen Stage Validation

Date: 2026-10-23. Scope: branch selection, per-invocation workload and ordinary
dependency reports. This is not an expansion of kernel-latency coverage.

## Coordinate-aware revision (2026-10-23; validation in progress)

The initial broad first-arm rule incorrectly selected all nine GEMM slot guards.
The revised pass preserves loop, thread, CTA and mixed-coordinate conditions;
unresolved provenance also retains guarded alternatives. Only established
coordinate-independent control can use the first-arm scenario. Numerical result
status and coordinate-attribution completeness are independent report fields.
Structure schema is 8; selection schema is 3. Pure loop/CTA conditions do not
create thread roles. Dependency projection of the new execution groups remains
explicitly pending, without cross-arm sequence edges.

Independent plan/code review passed after closing incomplete-input-address and
completed-loop-coordinate cases. The r3 focused native suite passed 68 tests in
47.22 s, including all four primary examples at selection/workload/dependency
stops and the GEMM nine-guard assertion. The preceding r2 broader suite passed
272 tests; its three failures were stale schema-7 expectations, corrected and
rerun successfully in r3. Default model estimates were unchanged in that suite.
Final r4 native regression passed **279 tests in 242.50 s**, including incomplete
pure-thread attribution and the unchanged default example estimates. The four
selected example scenarios are: GEMM nine execution-coordinate groups plus one
thread group; GQA two resolved `else` choices plus seven thread groups; GELU and
Sum no structural branch choices. GEMM retains slot loops and their guards; this
does not claim that new dependency projection already folds those selectors.

Evidence root: `/data/home/ang.gao/development/coordinate-selection-20261023-r4/`.
The archive SHA256 is
`c789e65775f8425292523084170b6a2463e87fae3e51ea0c1035bcbb90b4e2b2`.
Tests use `repo/`; scans use a checkout in `scan-repo/` at the same base commit
as above with that exact overlay. All 555 Python source/test/tool/example files
were hash-compared and are identical. The first smoke attempt in the unpacked
directory lacked Git metadata needed by the catalog identity recorder; it is
retained as an environment/setup failure, not a selection failure. No parser
change was made to bypass it. Full catalog outcomes of this revision are not yet
available; do not substitute the older coverage counts below.

The separate dependency regression suite passed **135 tests in 181.23 s**
(overlap with the larger suite is not counted as unique coverage). The corrected
Abs smoke run completed all three stage/report invocations: selection and local
work complete; dependency limited only by the existing
`data_event_projection_pending` finding, with no inherited selection issues.
Evidence: `smoke-v2-{selection,workload,dependency}`. The original failed
`smoke-selection` directory is retained.

The 273-case scans are running in `full-{selection,workload,dependency}`, four
CPU workers per stage, 900-second per-case timeout, no GPU/NCU work. Their
`run.json` files fingerprint the frozen code and input catalog. After completion,
compare outcomes and report causes; do not implement scan-driven fixes in this
validation round. No commit or push was performed.

## Participation-contract follow-up (2026-10-23)

The original r3 scan below is retained unchanged. The follow-up separates a
thread filter (`ParticipationFact`) from a control branch (`BranchFact`). Child
operation predicates and issuer domains remain intact. Unknown participation is
not an unselected control branch; it still contributes to overall limitations.
The selection report now exposes control selection, participation and context
statuses separately. Structure schema is 7; selection schema is 2.

Independent review passed after fixing the missing-thread-axis classification:
an available y axis cannot certify an unknown x axis, including mixed x/y
conditions. The final r5 native regression passed **126 tests in 295.12 s**,
including all four primary examples, three-stage wiring, issuer scope recovery,
ordinary concurrent-domain handling and default latency/work/protocol checks.

All ten previously limited cases were rerun at all three stages:

| Dimension | Result |
| --- | --- |
| Control selection | 10 complete |
| Participant resolution | 8 limited, 2 complete |
| Residual context, including loop bounds | 4 limited, 6 complete |
| Overall selected-artifact coverage | 10 limited; no gaps hidden |
| Single-operation workload | 10 complete |
| Dependencies | 7 limited, 3 WS skipped; unchanged |
| Stage execution / report failures | 0 / 0 |

Participant and context limitations overlap in two cases. Local workload facts
match r3. All emitted dependency relations match r3 after canonicalizing the
unordered `protected_variables` and `definition_refs` lists. No inference
expansion, new timing claim or removal of either role is implied.

Evidence: `/data/home/ang.gao/development/branch-selection-20261023-r5/`, with
`acceptance.xml` and `diagnostic-{selection,workload,dependency}`. A reporting-only
follow-up makes workload/dependency scan summaries inherit the selected context,
not the original pre-selection context; legacy results without selection retain
their original fallback. The r6 checkout contains this reporting follow-up.
The final r7 renderer follow-up also applies that rule to workload Markdown and
CSV inherited-finding columns, including an explicitly empty selected issue
list. Its native reporting/entry regression passed **30 tests in 34.37 s**;
independent review passed. It does not change analysis code or per-case facts.
The completed r6 scans remain frozen; their aggregate Markdown/CSV can be rendered
with the r7 tool without repeating capture or inference.

The three-stage full scans completed under
`/data/home/ang.gao/development/branch-selection-20261023-r6/full-{selection,workload,dependency}`.
Their outcomes match r3: selection 242 complete / 10 limited / 21 entry failures
(931.74 s); workload 249 / 3 / 21 (939.66 s); dependencies 10 complete / 206 limited /
36 WS skipped / 21 entry failures (864.26 s). These are stage outcomes, not proof
of correct slot selection; the coordinate-aware revision addresses that separate
semantic defect in the main GEMM.
No commit or push has been performed for this follow-up.

## Result

The standalone selection pass is implemented and independently reviewed. Both
staged consumers receive the same `SelectedStructureResult`. Neither consumes
the other pass's output. The default Program/analyze latency route is unchanged.

All three scans used the same frozen code and the same 273-case catalog.

| Stage | Complete coverage | Completed with local findings | WS dependency skips | Entry/capture failures |
| --- | ---: | ---: | ---: | ---: |
| Branch selection | 242 | 10 | 0 | 21 |
| Per-invocation workload | 249 | 3 | 0 | 21 |
| Ordinary dependencies | 10 | 206 | 36 | 21 |

Each scan completed its stage for all 252 cases that passed entry/capture. There
were **zero new stage-execution failures and zero report-generation failures**.
The 21 upstream failures are unchanged: 14 multiple-kernel captures, one lowering
failure, two compiler `InternalError` results and four `RuntimeError` results.
An upstream failure is not a branch-selection or dependency result.

Selection coverage means that a coherent selected structure and its provenance
were produced. It does not prove that the selected arm is the runtime path, nor
that all workload or dependency semantics are understood.

## Verification

- Independent design and code reviews passed. Review findings about unknown
  physical thread domains and pruning audits were addressed before freezing.
- Final native acceptance: **142 tests passed in 426.89 seconds**. This includes
  structural/query/selection tests, consumer and report wiring, the four primary
  examples at all three stage stops, and default-model latency/work/protocol
  regressions for GEMM, GQA, GELU and Sum.
- Abs (`abs-regcopy-bf16-67108864`) produced all three report bundles. Selection
  and workload were complete; dependency retained the existing
  `data_event_projection_pending` finding.
- All **252** successful cases were compared across the three scans. Selection
  summaries, decisions and normalization projections matched. No ordinary branch
  nodes remained; source and occurrence audits found no missing nodes. Downstream
  inherited selections matched the selection artifact in every case.
- The 36 skipped WS case IDs exactly match the preceding dependency scan. WS
  producers and consumers were not removed by ordinary branch selection.
- Workload coverage and execution outcomes are unchanged case by case.
- Dependency coverage changed only for `rope-position-ids`: limited -> complete.
  The prior 9 complete cases remain complete. No case changed execution outcome.

The report inventory contains semantically unordered lists whose ordering may
vary between processes. The comparison above uses stable identities and explicit
selection fields; it is not a claim of byte-identical JSON reports.

## Selection assumptions and retained domains

The selected scenarios contain 368 `assumed_first` decisions across 49 cases,
212 preserved thread-domain decisions across 54 cases, and two resolved choices
in one case. A case can occur in more than one category. An assumed choice does
not narrow loop iterations or establish a worst-case workload bound. Condition
evaluation, including its operand references and effects, remains represented.

The ten locally limited selection cases are:

| TileOps Op | Case | Remaining finding |
| --- | --- | --- |
| ArgmaxFwdOp | `argmax-cta-f16-8192x8192` | Thread participation depends on unresolved memory/shuffle state |
| ArgminFwdOp | `argmin-cta-f16-8192x8192` | Thread participation depends on unresolved memory/shuffle state |
| MoePermuteAlignFwdOp | `moe-align-count` | Memory-version and participant-domain condition |
| MoePermuteAlignFwdOp | `moe-align-small` | Memory-version and participant-domain condition |
| FusedMoEExpertsFwdOp | `moe-contiguous-aligned-scan` | Memory-version and participant-domain condition |
| FusedMoEExpertsFwdOp | `moe-grouped-gemm-tight` | Loop-state, memory-version and participant-domain condition |
| FusedTopKOp | `moe-fused-topk` | Loop-state, memory-version and participant-domain condition |
| SharedFusedMoE | `shared-expert-dense-down` | Memory-version value |
| SharedFusedMoE | `shared-expert-dense-gate-up` | Memory-version value |
| TopkSelectorFwdOp | `topk-selector` | Loop/memory state, allocation, access-pointer and atomic-result queries |

These cases produced reports. Protected thread domains remain explicit rather
than being silently discarded. Their findings are not repaired in this scan.

## Remaining downstream findings

Workload retains the same three cases:

| TileOps Op | Case | Finding |
| --- | --- | --- |
| GroupedQueryAttentionDenseFwdOp | `attention-dense-fp8-s8192` | External implementation workload unavailable |
| NSACmpFwdVarlenOp | `attention-nsa-compress-s8192-h16-d128` | Copy extent not established |
| NSATopkVarlenOp | `attention-nsa-topk-s8192-h16-d128` | Copy extent not established |

Dependency findings are overlapping categories, not disjoint case counts:

| Finding | Cases |
| --- | ---: |
| Data candidates not fully projected to event constraints | 204 |
| Loop-exit footprint retained | 86 |
| Conditional access effects retained | 73 |
| Operation-internal guards retained | 63 |
| Explicit synchronization projection pending | 26 |
| Scalar control uses pending | 21 |
| Unresolved retained domain activation | 7 |
| Deferred cross-loop shared WAW observation | 4 |

Ordinary structural branch selection does not remove numerical-expression
guards, conditional buffer effects, or thread-domain predicates. The latter
activation category decreased from 12 cases to 7; data-event projection remains
at 204. These are now attributable downstream tasks, not reasons to reinterpret
ordinary branch choices in the dependency pass. No scan-driven fixes were made.

## Frozen evidence and reproduction

Remote host: `tileops-jp`.

```text
/data/home/ang.gao/development/branch-selection-20261023-r3/
  repo/                   frozen candidate checkout
  acceptance.xml          142-test native acceptance
  full-selection/         273 cases; 900.66 seconds
  full-workload/          273 cases; 889.82 seconds
  full-dependency/        273 cases; 915.00 seconds
```

Each scan has `run.json`, `coverage.json`, `coverage.md`, `coverage.csv` and
per-case `report/report.json`, `report/report.md`, `report/report.html` bundles.
`run.json` records the same 136 source/config file hashes across all three scans.
The archive SHA256 is
`85a8252df991312211166736c595479960bea61cd5dc4a75aeea3f2731764854`.

Base adapter commit: `55a333d03eea4560f784fa8c9a3782a900bb5ab4`, plus the recorded
frozen overlay. TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
TileSight: `75428c41`. No GPU execution, nvcc compilation or new NCU collection
was requested for these scans.

After activating the existing model environment, run each stage into a new
output directory (substitute `selection`, `workload` or `dependency`):

```bash
PYTHONPATH=src:. CUDA_VISIBLE_DEVICES='' \
python -m tools.tileops_cases.background start \
  --stop-after selection --jobs 4 --timeout 900 \
  --tilesight-source-root /path/to/TileSight \
  --output /path/to/new-selection-scan
```

Reporting limitation retained for follow-up: the selection scan's aggregate
`selection_or_upstream_failed` bucket does not distinguish timeout/worker/structure
failures. That bucket is empty in this run. Future runs must inspect each case's
`passes` and `stage` fields before attributing such failures to selection.

No commit or push was performed for this checkpoint.
