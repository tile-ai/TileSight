# Independent Perfetto model report implementation review

Date: 2026-09-14. Baseline: `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`.
Scope: `report/perfetto.py`, report exports, both new test modules and reporting,
design and validation documentation. Product and test code were reviewed read-only.

Verdict: **PASS**. No blocking correctness or scope issue found in the reviewed
implementation. This verdict covers the exporter and official importer evidence;
wheel installation and browser inspection are separate validation activities.

## Correctness findings

- Scenario selection reads the matching starts and II without fallback. Missing
  II, zero II, missing latency and unsupported loop/phase evidence produce
  omissions rather than manufactured placement. Failed source documents retain
  their error and produce metadata only. The producer's periodic status contract
  is complete/not_applicable/unsupported; failed is handled at the source envelope.
- Completion latency and resource service/offset remain separate intervals in
  producer seconds, converted to JSON microseconds. Expanded interval endpoints
  are range checked. Repetition count is bounded by the documented 1–32 argument
  range and any known loop trip count; zero trip count emits no scheduled slices.
- Lane allocation separates overlapping intervals and repeated starts that
  collapse to the same nanosecond. Equal-time slices precede their flow bindings,
  and origins precede flow ends. The official importer tests establish actual
  source/target slice identities, including zero-duration and subnanosecond cases.
  Keeping dependency evidence in phase args addresses the importer's loss of
  arbitrary flow-event args.
- Duplicate phase/start IDs, unknown dependency endpoints, invalid repetition
  distances and malformed selected start pairs are rejected. Selected worst
  timing validation supplements the existing envelope validator. These checks
  validate exportable evidence without rebuilding or re-solving a schedule.
- Scope labels distinguish modeled completion and resource reservation from GPU
  measurements. Metadata preserves statuses, omissions, native totals, provenance
  and synthetic repetition scope. Real GQA/sum/GELU evidence is accurately
  described as metadata only; no periodic GQA validation is claimed.
- The implementation stays within the report layer, adds no runtime dependency,
  and reuses existing deterministic JSON, target locking and atomic publication.
  The two public functions and local helpers are sufficient for this scope.

## Independently executed verification

In the feature worktree, with the temporary official SDK already supplied by
the implementing agent:

```powershell
$env:PYTHONPATH='src;C:/Users/AG/AppData/Local/Temp/tilesight-perfetto-validation-2f1a_szt/sdk'
$env:TILESIGHT_PERFETTO_EVIDENCE='C:/Users/AG/新建文件夹/tilesight-scan-101-20260911/incomplete-diagnosis/shuffle-r1-evidence/replay-r1'
python -m pytest tests/test_report_perfetto.py tests/test_report_perfetto_import.py -q
```

Result: **18 passed in 6.18 seconds**. The eight importer checks include real
GEMM best/worst, real metadata-only GQA/sum/GELU and three synthetic schedule
cases. Tests require zero nonzero non-info importer statistics, compare imported
intervals within 1 ns and compare every flow's endpoint identity and repetition.

Twelve additional in-memory probes independently confirmed:

- Missing II, zero II, unsupported loop and zero trip count yield zero slices;
  missing one phase latency or marking that phase unsupported retains only the
  other phase's four slices, with zero flows to missing endpoints.
- Unknown dependency endpoint, duplicate phase ID, malformed worst start pair,
  boolean dependency distance, expanded phase overflow and resource endpoint
  overflow each raise `ValueError`.

The implementation agent's existing-report/boundary run and baseline
`work_observability` contract inconsistency are recorded in the main validation
document; this reviewer did not repeat that broader run. No browser/UI inspection
was performed or implied by the successful Trace Processor checks. Isolated wheel
build/install evidence is to be recorded by the implementing agent separately.

## Final small-change confirmation

Reviewed the final switch from hashing formatted document JSON to
`contracts.codec.json.content_digest(payload)`. This uses the existing compact
canonical identity codec, correctly separating provenance identity from report
file formatting. The removed `hashlib` and document `canonical_json` imports
are no longer needed. Also confirmed `notes` now copies the module's default list.

Two independent in-memory probes passed: the trace digest equals
`content_digest(validate_source_report_payload(payload))`, and mutating one
returned trace's notes does not affect the next build. These changes do not alter
slice times, tracks or flow attachment. Final review verdict remains **PASS**.
