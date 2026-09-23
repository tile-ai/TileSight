# Validation overview

This page distinguishes historical evidence from current delivery verification.
It does not declare full TileOps coverage or universal latency accuracy.

## Four examples: explicit model paths

The public `examples/run.py` runner completed all eight model combinations on
2026-09-23, generating JSON, HTML, CSV, and Perfetto artifacts:

| Example | Middle IR latency (us) | High IR latency (us) |
|---|---:|---:|
| Warp-specialized GEMM | 2671.962441 | 2671.962441 |
| Warp-specialized GQA | 516.897366 | 502.698637 |
| GELU | 71.231390 | 71.231390 |
| Sum | 36.621410 | 36.621410 |

Source: baseline `6fdee71` plus delivery wiring r1; archive SHA-256
`67e923e9f9222a6ff479e101b736c52c5b340cb08444b411c7662781da39b1b0`.
These were CPU-side model runs, not new GPU measurements. Metadata-only trace
output is valid when no analyzable periodic pipeline exists and is labelled.

NCU joint verification completed for GEMM, GQA, GELU, and Sum on both explicit
paths, with execution and memory feedback adopted: all eight example/path
combinations. GQA retained model baselines of 516.897366 us (middle IR) and
502.698637 us (high IR); joint predictions were 518.039880 us and 504.041205 us,
respectively. Model, runtime, and joint report bundles and Perfetto traces were
verified. These are end-to-end acceptance results, not accuracy guarantees.
GEMM retained a 2671.962441 us baseline on both paths. GELU and Sum also completed
the public `--mode all` workflow with their separate model/runtime/joint report
bundles checked. Model success alone does not imply runtime acceptance. Existing
observations must satisfy the current source/compile identity contract before
joint reuse; their hashes are not rewritten to force eligibility.

Collection used H200 devices on host 183 with requested 1500 MHz SM and 3201 MHz
memory clocks. GELU/Sum used GPU 1; GEMM/GQA used GPU 2 after GPU 1 became occupied.
Raw observations retain device UUIDs and conditions. Partial NCU metric coverage
is preserved even when the available measurements suffice for joint analysis.

## Delivery interface checks

The integrated targeted suite passed **256 tests and 39 subtests**, with 56
dependency-related skips in the local environment. This suite covers explicit
path routing, runtime identities, report exports, example commands, and migrated
documentation fixtures; it is not a claim that the entire repository test suite
was rerun. GPU-dependent validation is recorded separately above.

Both 0.4.0 wheels built successfully and passed isolated import/CLI checks.
On host 183, a separate environment using the installed wheels (not repository
imports) completed high-IR GELU joint replay and HTML/CSV/Perfetto export.
The replay reused an identity-matched observation without new GPU collection.

The English report update passed 133 targeted tests and 20 subtests. Offline
GQA re-export produced eight English HTML pages and eight traces across both
IR paths; trace timing, dependency events, and prediction values were unchanged.
An expanded check passed 162 tests and 20 subtests, with one pre-existing failure
in `test_source_profile_contract_tracks_producer_root_fields`: its AST check
does not handle a dictionary-unpack key in `SourceTileSightProfile.payload`.
The failing test and producer are unchanged from the committed baseline.

The secondary-case command also completed `abs-regcopy-bf16-67108864`
(`AbsFwdOp`) through explicit high IR in a frozen test checkout. This is a
command-level smoke test, not a new full-repository scan.

## Historical TileOps baseline

The product baseline is `6fdee71` (documentation over product `87f6ae2`). A
previously frozen high-IR scan provides this reference, not a fresh full scan of
the final delivery commit:

| Historical scope | Result |
|---|---:|
| Explicit cases | 273 |
| Cases with complete model latency | 239 |
| Named TileOps operators with at least one complete model case | 164 |
| Kernel declarations with at least one complete model case | 191 |

Operator counts exclude `source_only`. Each entry is restricted to its kernel
and configuration. These model-output results are not claims of joint
acceptance or measured accuracy across all entries.

- TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.
- TileSight: `7dd2179f0e8f89039cd1296b184750cde759fa5d`.
- TileLang reference: `0.1.12`.
- Source archive SHA-256: `091895d3a527d59fcc4b41e4d92b4d36be1192356f6ccdd96d25017bb2c13317`.
- Ledger `high273.json` SHA-256: `a27bc96ed5fa0c496e51e6a01065fa0e4b471f1e400a70ced6dc2d1458e65bd8`.

The detailed ledger is retained as delivery evidence; no public download asset
is asserted here. Targeted retests do not overwrite these historical totals.
The checked-in [positive operator inventory](../../tools/tileops_cases/verified-operators.csv)
and [case details](../../tools/tileops_cases/verified-model-cases.csv) expose the
164 named operators and their 236 successful configurations, excluding the three
successful `source_only` cases. All listed case digests match the central table.

A delivery-wiring smoke check additionally ran
`abs-regcopy-bf16-67108864` through the public
`tools.tileops_cases.run model --analysis-path high-ir` entry and obtained a
complete result. It validates the documented secondary-case invocation, not a
fresh rerun of the entire historical inventory.

## Capability declarations

The release inventory is organized by **TileOps operator**. Kernel path, symbol,
case ID, inputs, configuration, analysis path, version, and report references
support each entry. The public support list contains verified successful cases;
unlisted configurations are outside the validated scope. Internal issue tracking
is separate, and successful listings do not imply a full-repository success rate.

## Verification levels

Contract tests monitor formats and interpretation. Installed-package checks
monitor public entry points. Explicit examples verify complete model workflows.
Eligible observations verify feedback adoption and joint reporting. Selected
TileOps cases substantiate operator coverage. A report file alone proves none
of semantic completeness, feedback eligibility, or accuracy: the result record
must identify environment, source/configuration, command, outcome, and artifacts.
