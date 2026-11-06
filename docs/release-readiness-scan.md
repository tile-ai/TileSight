# Staged full-corpus checkpoint (2026-11-06)

The frozen staged route completes the existing corpus without a new regression
against `logical-priority-r2-full-scan`. This is a coverage/regression checkpoint
for the pinned TileOps snapshot, not validation against TileOps's latest release
or a new GPU accuracy measurement.

## Frozen inputs and execution

- Adapter runtime: `3fcb1ab485b6cb1a09539a6118efd449aa512fdf`, exported with
  `git archive`; the archive commit is recorded separately because it has no
  `.git` directory.
- TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
- TileSight: `75428c41b7a1127497151a3db4316a1223d342cf`, clean checkout.
- Python 3.10.12, TileLang 0.1.12, PyTorch 2.13.0; GPU hidden.
- Route: `staged`, four workers, 600-second per-case timeout; production backend
  options unchanged.
- Output: `/data/home/ang.gao/tmp/release-readiness-r1-full-scan`.
- Completed in 1,713.95 seconds, worker exit code 0. That exit code means all
  selected cases have outcomes; it does not mean every case supports latency.

All 370 fingerprinted runtime/catalog files remained unchanged, and all 317
upstream snapshot files passed the exact file-set and checksum check. The
selected case identities, configurations and deferred list match the baseline.

## Results

| Outcome | Cases |
| --- | ---: |
| Catalog | 273 |
| Explicitly deferred, unchanged | 5 |
| Executed | 268 |
| Latency available | 231 |
| Reported complete source coverage, with latency | 226 |
| Reported source gaps, with latency | 5 |
| Build/entry failure | 6 |
| Capture failure | 15 |
| Frontend requirements, no latency | 4 |
| Analyze failure, no latency | 12 |

Latency coverage is 231/268 (86.2%) of selected cases: 208 non-WS and 23 WS.
These are case counts, not distinct operator counts. The five deferred cases
remain visible outside the denominator; none was silently removed or retried
with different inputs.

All 225 previous latency outputs remain numerically identical. Six FP8 cases
recover latency, exactly matching the targeted validation: paged prefill FP8,
BMM FP8, FP8 Lightning Indexer, FP8 quantization, block-scaled FP8 GEMM and FP8
epilogue GEMM. See [the scoped cost policy](fp8-cost-omission.md).

Across 247 comparable Program tables, 243 are unchanged after excluding the
per-run input identity and comparing unordered dependency/ledger records as
full-record multisets. The remaining four changes are the approved FP8 cost
omissions. Operation sequence order, dependency contents, event types, distances
and multiplicity are not discarded by this comparison. Two build error messages
differ only in compiler temporary directory names; their generated source and
error cause are unchanged. Raw differences remain in the evidence.

[Machine-readable comparison and provenance](validation/release-readiness-r1.json).

## Remaining scope

The four requirement cases remain TopK Selector (52 records), MoE Contiguous
Aligned Scan (7), Grouped GEMM NT (2), and NSA TopK Attention (1): 62 records in
total, unchanged. The 12 analyze failures remain the cases in the
[periodic-search audit](periodic-search-failure-audit.md).

Build/capture failures identify the stage where this test integration stops;
they are not automatically bugs in TileOps. Backend limitations are recorded in
[the backend open questions](tilesight-backend-open-questions.md). The separate
[frontend dependency correctness audit](frontend-open-questions.md) remains
deferred: regression stability or a numeric latency does not prove full semantic
correctness or prediction accuracy.

No parser change, backend search tuning, catalog modification, new exclusion,
GitHub workflow, release tag or package publication was made for this scan.
