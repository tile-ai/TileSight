# Pipeline analysis (P2) validation

## Scope and conclusion

The fixed 273-case TileOps catalog was scanned on 2026-10-27 using
`--stop-after pipeline-analysis --pipeline-inner-loop-mode cap16`.
P2 consumed the P1 product created in the same invocation. No workload pass,
legacy dependency traversal, P3 composition, Program emission, scheduling, or
latency analysis was invoked.

The public entry, isolated workers, and report path completed without a P2
execution failure. This validates execution and artifact consistency, not full
dependency coverage: 13 of the 29 cases with analyzed Pipelines retain local
diagnostics. The relation-completeness field remains `partial`, including cases
without reported diagnostics.

## Reproducibility

- Product base: `d4231976196311b68d71cc8dca5fc27df554a57d`, plus the independently
  reviewed P2 public-entry/report/catalog wiring.
- TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
- TileSight: `75428c41b7a1127497151a3db4316a1223d342cf`.
- Four isolated workers; 900-second per-case timeout; GPU visibility disabled.
- Worker wall time: 838.87 seconds. Catalog accounting time: 831.34 seconds.
- The remote Git commit is a validation snapshot, not a submitted product commit.
  `snapshot-origin.json` records the product base and overlay SHA-256 hashes.

Native regression: **211 passed**. The public Abs smoke test correctly reported
no Pipeline; GEMV reported 67 endpoints and 141 event relations, matching the
preceding validation. Independent plan and code reviews passed before the scan.
No parser fixes were made in response to scan findings.

```sh
python -m tools.tileops_cases.background start \
  --stop-after pipeline-analysis --pipeline-inner-loop-mode cap16 \
  --output reports/p2-scan --jobs 4 --timeout 900
python -m tools.tileops_cases.background status --output reports/p2-scan
```

## Catalog outcomes

The following categories are mutually exclusive.

| Outcome | Cases |
|---|---:|
| Analyzed Pipeline, no reported diagnostics | 16 |
| Analyzed Pipeline, with diagnostics | 13 |
| WS deferred under the current milestone | 36 |
| No applicable Pipeline scope | 187 |
| Capture did not complete | 15 |
| Case construction did not complete | 6 |
| Total | 273 |

P2 executed for 252 cases. Actual Pipeline analysis covered **29 cases and 34
scopes**. No-Pipeline and deferred-WS cases are not counted as successful
Pipeline dependency coverage. There were zero P2 execution failures, zero
timeouts, and zero report-generation failures.

There are 267 complete JSON/Markdown/HTML bundles: 252 P2-stage results and 15
capture-failure reports. The six construction failures have worker logs and
`result.json`, but no stage-report bundle.

## Pipeline-local findings

Counts below overlap. They describe missing relations or facts, not additional
failed kernels. Detailed endpoint identities and queries remain in each report.

| Finding | Cases | Interpretation |
|---|---:|---|
| Operation guard unresolved | 12 | Conditional execution is retained; the required per-operation participation fact was not fully resolved. |
| Participant depends on Pipeline axis | 9 | Participation varies with the current round; invariant-participant closure does not cover it. |
| Access geometry / compact coordinate domain unresolved | 7 | The access footprint is not fully projected into the P2 coordinate representation. |
| Participant attribution unresolved | 2 | The participant expression cannot yet be fully attributed to the protected coordinates. |
| Cyclic issue participation not invariant | 4 | Cross-round issue ordering remains incomplete. |
| Conditional recurrence family unclosed | 3 | Conditional memory recurrence candidates remain unclosed. |
| Bounded-distance recurrence family unclosed | 1 | NSA TopK emits 25,088 findings in this category; diagnostic volume is concentrated in this case. |

Other localized findings include input-content lookup, coordinate-frame or
extent resolution, and coordinate equivalence. These are recorded without
repairing or suppressing them during acceptance.

| Case with local diagnostics | Scopes | Event relations |
|---|---:|---:|
| `attention-nsa-selected-s8192-h16-d128` | 1 | 155 |
| `attention-nsa-topk-s8192-h16-d128` | 2 | 15,293 |
| `attention-paged-prefill-fp8-q8192-cache8192` | 2 | 369 |
| `attention-paged-prefill-plain-q8192-cache8192` | 2 | 319 |
| `attention-paged-prefill-rope_fwd-q8192-cache8192` | 2 | 374 |
| `attention-varlen-s8192` | 1 | 100 |
| `gemm-fp8-blockscaled-8192` | 1 | 44 |
| `gemm-fp8-epilogue-8192` | 1 | 16 |
| `group_conv1d_kernel-explicit-f16` | 1 | 44 |
| `grouped-gemm-nt-m8192-g8` | 1 | 16 |
| `mamba-chunk-scan` | 2 | 123 |
| `moe-unpermute` | 1 | 18 |
| `unmapped-gqa-general-prefill-8192` | 1 | 88 |

The 16 cases without reported diagnostics include BMM, both GEMV configurations,
basic GEMM, DeltaNet carry/state, several Gated DeltaNet recurrence/scan/replay
cases, GLA forward state, and Mamba chunk state. Abs and other no-Pipeline
operators are excluded from this count.

Inherited findings are kept separate: 60 cases carry P1 diagnostics and 17 carry
selected-structure issues, with overlap. These include the expected WS deferrals,
guarded projection, representative-CTA conditions, and unresolved loop or memory
state. They are not newly discovered P2 execution failures.

## Failures before P2

| Stage / cause | Cases | Evidence |
|---|---:|---|
| Capture: multiple device kernels | 14 | `KERNEL_COUNT_UNSUPPORTED`; reports retain the observed kernel count. |
| Capture: WGMMA lowering constraints | 1 | `attention-dsa-ws-decode-q1-k8192`, `LOWERING_FAILED`. |
| Construction: async copy compiled for `sm_50` | 2 | `gdn-prefill-blocksolve-A-bthd-tl-s8192`, `gdn-production-blocksolve-no-gate`. |
| Construction: NVCC `sm_50`, undefined `__hfma` | 2 | `gdn-prefill-chunk-local-cumsum-bhtd-tl-s8192`, `gdn-prefill-chunk-local-cumsum-bthd-tl-s8192`. |
| Construction: GPU required while GPUs are hidden | 2 | `gdn-production-chunk-offsets`, `gdn-production-fused-gdr-s8192`. |

The construction failures show that some source factories perform compilation
or require device availability before the staged capture entry. They were not
retried under changed settings and are not classified as dependency-pass defects.

## Artifact audit and evidence

The read-only acceptance audit passed:

- Exactly 273 unique fixed-catalog cases and the requested scan options.
- Unchanged source-file set and SHA-256 hashes throughout the scan.
- Matching P1/P2 input identities within each completed invocation.
- Matching status and summaries between case ledgers and report JSON.
- Markdown JSON sections match report JSON; decoded HTML matches Markdown.
- No Program, emission, estimate, or latency output from the P2 stop.

Server evidence root:
`/data/home/ang.gao/development/p2-scan-20261027-r1/`

- `scan/coverage.md`: complete case ledger with links to case reports.
- `scan/coverage.json`, `scan/coverage.csv`: machine-readable outcomes.
- `scan/<case>/report/report.{json,md,html}`: stage reports where case construction reached
  the profiling entry; `result.json` and `worker.log` retain construction failures.
- `scan/run.json`, `snapshot-origin.json`: source and environment provenance.
- `native-tests-final.log`: 211-test native regression.
- `acceptance-audit.json`: read-only consistency checks and diagnostic inventory.

Artifact consistency passing does not establish complete dependency semantics or
end-to-end latency correctness. P3 and WS integration remain separate milestones.
