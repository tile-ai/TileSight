# calibration

Latency accuracy ledger. Record measured discrepancies, their evidence, the
responsible analysis boundary, and unresolved modeling choices separately from
coverage requirements. A diagnostic cost substitution is not a production fix.

Updated: 2026-11-27. Current priority is underprediction; compiler-optimization
related overprediction remains deferred.

## Runtime fixture correction (2026-11-27)

The public runtime previously initialized buffers from static `bindings` or zeros,
while the catalog separately declared runtime recipes. Nonzero/random recipes not
duplicated in `input_values` were therefore not executed by the NCU driver. This
affects the intended-input interpretation of historical measurements, not merely
MLA. Historical association only checked the request actually supplied; it did not
establish agreement with the catalog recipe. Earlier calibration acceptance below
is historical and does not certify accuracy after correcting runtime input data.
Other affected measurements require fresh collection before ranking their errors.

The shared `KernelRequest.runtime_inputs` path now transports catalog recipes to
the public driver, validates ABI names/layouts and consistency with static facts,
and records recipes in execution-input provenance. Runtime recipes do not add
random data to the static query engine. Old zero-input observations cannot be
associated with these new requests. See `runtime-measurement.md`.

First targeted validation keeps MLA KV-cache Write at 8,192 tokens, latent width
512, rope width 64, BF16 input/cache, 16 rows per block and 256 threads. The receipt
confirms Slots `[0, 1, 2, 3, ..., 8188, 8189, 8190, 8191]`, seeded normal KvC/KPe,
and a zero-initialized output cache. All three paths complete with matched joint
association and one NCU replay:

| NCU, us | Model, us | Joint, us | Joint relative error |
|---:|---:|---:|---:|
| 6.496 | 24.3757 | 4.5228 | -30.4% |

The prior 36.992 us measurement used zero Slots, so all tokens addressed cache
row zero. It is not the baseline for the declared arange fixture. This experiment
corrects all declared recipes, so it does not isolate Slots from other changed
input contents. No cost or dependency policy was changed in this correction.
Evidence: `/data3/ang.gao/tilesight-runs/runtime-inputs-20261127/mla-original/`;
34 runtime/provenance/driver tests passed on the validation host. Other affected
operators have not yet been remeasured with corrected inputs.

A subsequent isolated 128k-token experiment increases both token count and cache
capacity to 131,072, retaining widths, tile configuration, recipes, seeds, and five
warmups. Shapes are KvC `[131072,512]`, KPe `[131072,64]`, Cache `[131072,576]`, and
Slots `[131072]`. The receipt confirms Slots ends at 131,071. All paths complete,
association matches, and NCU uses one replay: NCU 79.200 us, model 385.996 us,
joint 89.912 us (+13.5%). This removes this configured large case from the severe
joint-underprediction group; it does not establish pure-model accuracy.
Evidence: `mla-128k/` and `mla-128k-configuration.json` alongside the original run.
The experiment uses a separate catalog copy; the repository fixture is unchanged.

## Enlarged underprediction fixtures (2026-11-27)

After the runtime recipe/ABI wiring correction at `5551b83`, enlarge the nine
underpredicted targeted cases before changing model costs. These are fixed kernel
specializations, not full Op latency. Preserve kernel identity, device-kernel
selection, tile configuration, dtype, input recipe, seed, and five warmups.
Only factory sizes and their ABI shapes, strides, scratch capacities, and exact
static input tables change. The other 197 catalog entries are unchanged.

- FP8 Quant: `[128,128]` to `[1048576,128]`; preserve reduction width.
- Shared Expert SiLU: `[1024,256]` to `[131072,256]`.
- Mamba State Passing: states `[1,4,8,4096]` to `[256,4,8,4096]`.
- Mamba Decode: batch 16 to 2048; state `[2048,8,64,64]`.
- Engram: H/k/v `[1,64,256]` to `[1,131072,256]`.
- MoE Unpermute: 4096 to 131072 tokens, two routes and width 128 unchanged.
- Attention Split Decode: batch 1 to 32; KV length 8192 unchanged.
- MoE Align Count and Tight Scan: 8192 and 2048 routes respectively to 131072.
  Retain the selected original count/scan kernels; this is not a new Op dispatch.

All nine ABI audits pass. Model, NCU, and joint paths complete, joint provenance
matches, and each successful NCU collection uses one replay on H200. The scheduler
is `event_timeline`, with S4 timeout 300 seconds. No cost or dependency change.

| Case | NCU, us | Joint, us | Error before enlargement | Enlarged error |
|---|---:|---:|---:|---:|
| FP8 Quant | 177.888 | 153.115 | -76.3% | -13.9% |
| Shared Expert SiLU | 30.048 | 35.111 | -43.6% | +16.8% |
| Mamba State Passing | 93.152 | 80.947 | -85.1% | -13.1% |
| Mamba Decode | 231.808 | 300.497 | -44.5% | +29.6% |
| Engram | 105.664 | 73.695 | -59.4% | -30.3% |
| MoE Unpermute | 90.112 | 34.618 | -88.5% | -61.6% |
| Attention Split Decode | 196.320 | 219.487 | -39.0% | +11.8% |
| MoE Align Count | 11.360 | 6.613 | -76.1% | -41.8% |
| MoE Tight Scan | 50.464 | 85.055 | -42.5% | +68.5% |

Five of nine enlarged cases are within +/-30%. MoE Unpermute and Align Count
remain substantially underestimated; Engram is slightly outside at -30.3%.
Tight Scan changes to overprediction. These measurements isolate the effect of
changing fixture scale under the existing model; they do not establish a root
cause for the remaining errors. Align Count remains relatively short at 11.36 us.

Evidence on the H200 validation host:
`/data3/ang.gao/tilesight-runs/underestimate-large-5551b83-20261127/`.
`configuration-changes.json`, `abi-audit.json`, and `results.json` record the
configuration and acceptance evidence; per-case `runs/` preserve fresh captures.

### Engram additional scale check

Two subsequent isolated experiments retain the 256-wide selected kernel and
increase only the sequence length. All three paths complete with matched joint
association and one NCU replay per point, using the same H200/event-timeline
measurement protocol and five warmups.

| H/k/v shape | NCU, us | Joint, us | Joint error |
|---|---:|---:|---:|
| `[1,131072,256]` (preceding run) | 105.664 | 73.695 | -30.3% |
| `[1,262144,256]` | 205.664 | 146.699 | -28.7% |
| `[1,524288,256]` | 408.192 | 294.370 | -27.9% |

Both larger points are within +/-30%, and measured/predicted times scale nearly
linearly. This supports deferring Engram behind larger persistent discrepancies;
it does not identify the remaining approximately 28% underprediction's cause.
The repository catalog retains 131072 tokens; these two points use frozen
experimental catalogs. Evidence:
`/data3/ang.gao/tilesight-runs/engram-scale-5551b83-20261127/`.

## Remaining short underprediction fixtures (2026-11-27)

Starting at `112405d`, enlarge the 18 remaining cases with joint underprediction
greater than 30% and measured latency below 100 us. This is the current
underprediction investigation set, not a blanket enlargement of all 206 entries.
The other 188 entries are unchanged. Kernel selection, tile configuration and
analysis policies are unchanged; factory dimensions, ABI shapes, scratch capacity
and declared input facts move together. Historical size suffixes in case IDs are
stable identifiers; `cases.yaml` defines the actual dimensions.

Final sizes:

| Case | Enlarged dimensions |
|---|---|
| Paged Cache Write | K/V and page buffers `[524288,512]`; 524288 slots |
| Adaptive Max Pool with Indices | 4194304 planes of `[7,7]`, output `[1,1]` |
| Sinusoidal | sequence 524288, width 512 |
| NSA Selected Attention | Q `[32768,16,128]`, K/V `[32768,1,128]` |
| Logical Not Bool Storage | 536870912 uint8 elements |
| MoE Align Count | 4194304 routes, 8 experts, block 128 |
| MoE Unpermute | 524288 tokens, 2 routes, width 128 |
| TopK Mask | batch 1024, vocabulary 32768 |
| TopP Mask | batch 64, vocabulary 262144 |
| Sampling From Probs | batch 64, vocabulary 2097152 |
| Chain Speculative Sampling | batch 64, vocabulary 2097152, 4 draft tokens |
| DeltaNet Decode, FP16 and FP32 | batch 256, 16 heads, K/V width 128 |
| Merge Attention States | 1048576 rows, width 128 |
| MLA KV Cache Write | 524288 tokens/cache rows, latent 512, rope 64 |
| Paged KV Cache Gather | 262144 rows, width 512, 2048 pages |
| DSA Decode Basic | batch 8; remaining specialization unchanged |
| GEMM FP8 Swap AB | M=8, N=131072, K=8192 |

The first batch-only enlargements of TopP, Sampling From Probs and Chain Sampling
exceeded cooperative grid launch capacity. Those failed measurements are retained
but excluded from acceptance. The corrected fixtures preserve batch 64 and grow
vocabulary instead; uniform probability recipes use `1/vocabulary`. Chain's first
legal vocabulary of 1048576 measured 92.288 us, so it was doubled again. TopK's
cluster launch is distinct and its enlarged batch passed runtime validation.

Large deterministic index tables now use explicit catalog `recipe_tensor` facts,
paired with a named `tensor_recipe` source and exact shape. The adapter expands
the same values as a literal static tensor. It does not automatically expose
runtime inputs to static analysis, and rejects random recipes as exact facts.
This is catalog input plumbing, not an S1-S7 or cost-model change.

Evidence roots on the H200 validation host, under
`/data3/ang.gao/tilesight-runs/`:

- `under100-112405d-20261127`: initial 18 fixtures and ABI audit.
- `under100-cooperative-112405d-20261127`: three legal cooperative revisions.
- `under100-chain-final-112405d-20261127`: final Chain enlargement.

Each root retains configuration changes, ABI audit, tests and per-case captures.
All runs use `event_timeline`, S4 timeout 300 seconds and five warmups.

All 18 final fixtures complete model, NCU and joint paths with matched
association, one NCU replay, and measured latency at least 100 us. The measured
range is 121.216-567.360 us. All native PrimFunc ABI audits pass; the affected
binding/runtime tests pass 23/23 in the full environment, and catalog checks pass
10/10 locally. Results below describe scale sensitivity, not a model correction.

| Case ID | NCU, us | Joint, us | Joint error |
|---|---:|---:|---:|
| `v010-deltanetdecodekernel-large` | 292.320 | 206.479 | -29.4% |
| `v010-deltanetdecodefp32kernel-large` | 349.920 | 220.846 | -36.9% |
| `v010-moe-unpermute` | 349.664 | 125.212 | -64.2% |
| `v010-dsadecodebasickernel-large` | 185.984 | 15.888 | -91.5% |
| `v010-gemmfp8swapabkernel-large` | 317.984 | 275.642 | -13.3% |
| `attention-nsa-selected-s8192-h16-d128` | 202.016 | 121.616 | -39.8% |
| `v010-mlakvcachewritekernel-large` | 306.944 | 357.633 | +16.5% |
| `paged-cache-write-f16-t1024` | 556.896 | 624.210 | +12.1% |
| `v010-pagedkvcachegatherkernel-large` | 121.216 | 145.761 | +20.2% |
| `v010-mergeattentionstateskernel-large` | 196.960 | 251.787 | +27.8% |
| `sinusoidal-explicit-67108864` | 567.360 | 257.982 | -54.5% |
| `v010-unmapped-logicalnotboolstoragefwdkernel-1048576` | 261.536 | 364.050 | +39.2% |
| `adaptive_max_pool2d_with_indices_kernel-explicit-f16` | 173.856 | 218.694 | +25.8% |
| `v010-samplingfromprobsfwdkernel-large` | 161.056 | 216.373 | +34.3% |
| `v010-chainspeculativesamplingfwdkernel-large` | 169.440 | 230.526 | +36.1% |
| `v010-toppmaskfwdkernel-large` | 178.240 | 112.747 | -36.7% |
| `v010-topkmaskfwdkernel-large` | 126.720 | 37.815 | -70.2% |
| `v010-moe-align-count` | 296.608 | 196.251 | -33.8% |

Eight of these 18 remain below NCU by more than 30%; seven fall within +/-30%,
and three now exceed NCU by more than 30%. In particular, DSA Decode (-91.5%),
MoE Unpermute (-64.2%) and Sinusoidal (-54.5%) retain large discrepancies after
scaling. TopK Mask uses the previously documented coarse model; enlarging its
fixture does not validate that approximation. Compiler-related pool calibration
remains deferred.

The final Chain root's `acceptance/` contains the merged 18-case results and
threshold audit, plus the updated 206-case result inventory. The latter combines
prior measurements with these 18 fresh measurements; it is not a fresh full scan.

## Sigmoid and RMSNorm overprediction scale check (2026-11-28)

Isolated fixtures multiply total elements/rows by four, preserving kernel, tile,
row width, dtype, recipes and seeds. These experimental configurations have not
replaced the repository catalog or the merged 206-case accuracy inventory.

| Case | Enlarged input | NCU, us | Joint, us | Joint/NCU |
|---|---|---:|---:|---:|
| Sigmoid | BF16 `[268435456]` | 259.808 | 615.826 | 2.370 |
| RMSNorm | FP16 `[32768,8192]`, weight `[8192]` | 259.104 | 473.938 | 1.829 |

Original ratios were 2.353 and 1.797 respectively. Scale does not remove either
discrepancy. Both enlarged cases complete all three paths, with matched provenance,
one NCU replay, five warmups, event timeline scheduling and S4 timeout 300 seconds.
ABI checks pass and the affected runtime/binding tests pass 23/23.

Sigmoid's captured CUDA contains two copies of the exponential expression in
the protected division lowering. The table counts 4096 exp2 operations per 2048
elements, consistent with that source representation. Final SASS common-expression
elimination has not been established in this experiment. Exp2 operation service
times sum to 1.544 us in the representative wave; other compute, address and memory
costs remain significant. This observation alone does not explain the full error.

RMSNorm uses the explicit held-row body, not a high-level reduce call. Per row,
the consumed events count 8192 square multiplications, 8192 local accumulation
adds, 1280 shuffle lane operations and 1280 warp accumulation adds, followed by
1792 cross-warp accumulation adds. The 256 normalization additions bring float
adds to 11520. These agree with the source loops; this audit did not find doubled
reduction trip counts. Four input vector loads, four weight vector loads and four
output vector stores each cover 16384 bytes per CTA.

In the modeled full wave, input-load, weight-load and output-store regions total
1.064 + 2.123 + 2.465 = 5.652 us out of 7.523 us. Those region totals include
address arithmetic and are not pure memory latency. Next investigation should
separate address work, transfer service and region composition. Summing individual
operation service times is not a critical-path decomposition because operations
can overlap. No model-cost or dependency changes were made.

Evidence: `/data3/ang.gao/tilesight-runs/sigmoid-rms-scale-20261128/`, including
`configuration-changes.json`, `results.json`, `abi-audit.json`, `work-audit.json`
and per-case captured CUDA, tables and timelines.

### Vector-invariant integer work correction

Baseline committed as `43b15b0`. Fixed-table diagnostic removals retained all
dependencies and kept observed clock/residency/traffic scales. These are bounds
on sensitivity, not proposed zero-cost production policies:

| RMSNorm diagnostic | Joint, us |
|---|---:|
| Baseline | 473.938 |
| Zero all integer work | 374.343 |
| Zero all floating-point work | 368.630 |
| Zero all transfers | 323.301 |
| Zero shared transfers only | 464.128 |
| Same total DRAM reads, weight cold-read once | 510.579 |

The last diagnostic redistributes observed DRAM reads between input and weight,
preserving their sum; it is not proof of actual per-operation traffic. It worsens
the estimate, so weight reuse alone is not an established explanation.

S1 already classifies Vectorized loops as logical domains, but the S5 integer
materialization policy previously accepted only Parallel domains. The new explicit
`vector_invariant_integer_per_thread/v1` policy admits only pure resolved integer
operands independent of all vector axes. Pure vector domains retain the physical
thread domain and cap work at one per physical/temporal point; Parallel domains
retain their existing actor-sized cap. Mixed Parallel/Vectorized domains, unresolved
values, memory reads, effects and element-dependent operands remain literal.
Predicates remain in the integrand; inactive lanes/rounds receive no work. S6
reprices its own domain with the same proof and drops the policy if it invalidates
that proof. A fractional conditional sub-sum normalization fix handles Python
floating-point values before accessing expression dtypes.

RMSNorm per-row integer multiplications decrease from 52224 to 9216 and integer
additions from 50176 to 35840. Float/shuffle counts are unchanged. Pure-model time
decreases from 604.211 to 543.009 us. Fresh NCU/joint results are 258.816/413.615 us
(+59.8%); the discrepancy remains open. Sigmoid's pure-model result is identical;
fresh NCU/joint are 262.528/616.134 us (+134.7%). Both retain matched association
and one NCU replay. No dependency or transfer pricing was changed.

105 related tests pass, covering invariant admission, mixed-domain exclusion,
physical participants, inactive lanes/rounds, and S6 proof invalidation. A 211-case
model regression (206 new-catalog entries plus five examples) finished: 210 cases
completed, and causal persistent GQA timed out in analyze at the 1800-second
case limit. All 211 have empty assembly requirements and no source-audit errors
reported for the timed-out case. The timeout was subsequently resolved as an
insufficient scan budget, as detailed below. Production changes are not yet committed.
Evidence: `sigmoid-rms-vector-20261128/` and
`vector-policy-regression-20261128/` alongside the scale-check directory.

### Explicit resident-CTA scheduling diagnostic

The next experiment retains every operation, within-pipeline dependency and
per-CTA Sequence boundary. Reconstructing the original finite schedule reproduces
the reported full-wave times exactly: RMSNorm 6.565312326 us and Sigmoid
7.423302419 us. Distinct CTA copies then share the same SM resource calendars,
with separate actor identities and per-CTA entry/exit gates. No edges within a
CTA are removed, and no CTA barrier becomes a cross-CTA barrier.

For these two cases, dividing each operation's resource service and completion
time by the original equal-share residency exactly matches the backend oracle's
residency-one costs (checked for every operation; zero mismatches). Replicating
the CTA by that residency therefore preserves aggregate service demand while
allowing different CTAs to occupy different phases. This scaling is validated
only for these cases; it must not be generalized to fixed latency additions.

| Case | Existing joint, us | Explicit resident group | Diagnostic kernel, us | NCU, us | Error |
|---|---:|---|---:|---:|---:|
| RMSNorm | 413.615 | 4 CTAs, 4.905670 us/group | 309.057 | 258.816 | +19.4% |
| Sigmoid | 616.134 | 12 CTAs, 3.691492 us/group | 306.394 | 262.528 | +16.7% |

Diagnostic kernel times use ceil(grid/(132*residency)) full groups, including
the final partial group as full. They are not public-path latency results and
do not replace the catalog's accuracy inventory. Queue arbitration remains the
existing deterministic finite FIFO policy, not a claim of exact GPU scheduling.

This provides evidence that fixed equal-share representative-CTA execution
misses substantial overlap across resident CTAs. The implementation boundary is
event-driven launch/group scheduling and its cost-oracle binding, not S5 work
or S6 per-CTA dependencies. A production design must preserve observed traffic
totals, distinguish per-SM resources from fixed latency, respect residency and
partial groups, and avoid multiplying cache traffic/work twice. The original
TileSight backend should retain its own scheduling semantics.

Evidence in `sigmoid-rms-vector-20261128/`:
`resident-cta-diagnostic.{py,json}`, `sigmoid-resident-cta-diagnostic.{py,json}`,
and `single-cta-cost-check.{py,json}`. No production scheduler changes made.

### Causal persistent regression timeout resolution (2026-11-29)

The scan incorrectly used a whole-case timeout of 1800 seconds. This case had
already taken 1710.968 seconds before analyze, leaving about 89 seconds. The
previous successful run needed 141.617 seconds for analyze after about 1732
seconds in S1-S7. Current S4/S5/S6 times are 241.039/530.388/843.042 seconds,
versus 243.113/556.166/873.755 previously; there is no observed slowdown there.

All 64265 operation records match the earlier successful table exactly. All
pipeline fields match except dependency-list ordering in the WS pipeline; its
374566 edges have identical multiplicities, with no added or removed edges.

Replaying analyze directly from the saved S7 table succeeds in 126.856 seconds
(131.199 seconds including load/setup), producing program total 1.531077 ms.
The historical report's 1.529077 ms is kernel-body time, a different scope.
Thus the 211-case model regression has 210 direct completions plus one successful
saved-table analyze retry. Preserve the original timeout record as provenance.
Use the established 7200-second whole-case budget for future full scans containing
persistent cases, with S4's separate timeout remaining 300 seconds; do not use
1800 seconds as evidence of a capability regression.

Evidence: `vector-policy-regression-20261128/causal-analyze-retry.{py,json,log}`
and `causal-table-comparison.json`.

## Active convolution calibration goal

Authorized 2026-11-27: iterate on the ten v0.1.0 `kernel:convolution/`
specializations until joint predictions are within +/-30% of H200 NCU latency.
Freeze 131,072 output spatial positions, existing channel/kernel/tile settings,
and the measurement protocol. Use batch 16 for 1D and batch 8 for 2D/3D.
Causal Mamba convolution is outside this group. No case-specific multipliers.

Current acceptance state (`copy-v3`): **10/10 fixed convolution cases satisfy
the +/-30% accuracy target**, with errors from -26.7% to +20.1% and matched
NCU associations. All input/tile configurations and dependency structures were
checked against the frozen baseline. The full 484-entry two-catalog/example
regression is complete with no new regressions, diagnostics, approximation-mode
changes, or source changes relative to the validated snapshot. The goal is complete.
Latency coverage is 206 new-catalog cases, 248 old-catalog cases, and 5 examples.
Two old-catalog GPU-dependent imports passed same-snapshot targeted rechecks;
19 pre-existing entry/compiler failures, one pre-existing requirement case,
and five agreed deferrals remain. These are not counted as latency successes.
Affected-interface validation passed 1,317 tests (5 skipped, 2 expected failures).
Final evidence: `copy-v3-regression-audit.json` and `completion-check.json` under
`/data3/ang.gao/tilesight-runs/conv-calibration-20261127/` on the validation host.
This regression validates availability and contracts; it is not a new full-catalog
NCU/joint accuracy measurement.
The sections below retain earlier experiments as history. The latest results
are under "Compiler-proven asynchronous completion and ten-case acceptance"
and "Regression correction: weighted mask integration".

Baseline code is `0533fa5`; the completed ten-case baseline is in
`/tmp/s6-model-authority-20261126/conv-group-128k-20261127-r2/` on the validation
host. All three paths succeeded; each NCU capture used one replay. The first
attempt without the S4 subprocess import path is excluded. Keep this baseline
immutable and retain experiment variants separately.

Iteration sequence:

1. Test condition-cost policy consistency between ordinary and WS operations.
   The existing omission policy explicitly restricts eligibility to WS. Any
   extension must preserve data/address costs and be tested as a policy change.
2. Quantify CTA-zero padding bias in input/address work against interior CTAs.
   Do not replace dependency coordinates merely to change aggregate work.
3. Separate work counts from cost translation and scheduling effects: inspect
   transfer engines, per-instruction costs, actor order, and memory readiness.
   Change one mechanism at a time and retain unchanged controls.
4. Implement supported changes at their owner: S5 work, S6 execution model and
   dependencies, S7 mechanical assembly, or explicit backend cost contract.
   Do not add late reconstruction of source work to S7.
5. Re-run all ten cases after combined changes and appropriate non-convolution
   controls; then broaden regression for any shared semantic change. Report
   unresolved errors honestly rather than treating latency availability as
   accuracy acceptance.

Reuse NCU observations for cost-only diagnostics with unchanged kernel inputs,
launch and generated code; preserve provenance/association validation for
formal joint-path acceptance. No unrequested GPU clock or backend-search tuning.

### Iteration 1 evidence (2026-11-27)

Experiments are retained under `conv-calibration-20261127/` beside the frozen
baseline on the validation host. The ten-case `condition-policy-v2` rerun kept
the original runtime association and observations: all associations matched.

- S5 now omits exclusively condition-owned integer expressions on both ordinary
  and WS paths. Numeric/address uses still veto omission; protocol bookkeeping
  omission remains WS-only. The targeted S5 suite passed 49 tests.
- Group Conv1D changed from 113.765 to 54.764 us against 39.104 us measured
  (+190.9% to +40.0%). The other nine predictions were unchanged. This is an
  improvement, **not** completion of the +/-30% target.
- Conv2D/Conv3D observations contain a zero shared-memory occupancy limit.
  The joint overlay consequently skips all occupancy limits, including usable
  register limits. A diagnostic using the positive limits changed residency
  from 4 to 2/1 but did not change these latency predictions: equal-share
  throughput and wave counts canceled. Record the incomplete-overlay issue
  separately; it does not explain this group's timing error.
- An independent NCU diagnostic capture (four application replay passes, not
  the one-replay baseline protocol) found long-scoreboard stall percentages of
  60.2% for the accurate pointwise control, 45.7% for Conv3D, and 57.5% for
  Conv3D NDHWC. These percentages are not additive kernel-time penalties and
  are **not** fed into joint prediction.
- Changing only integer divide/remainder issue cost is highly influential for
  general convolutions but nearly irrelevant for the TMA-oriented symmetric
  Conv2D. A uniform multiplier also worsens Conv1D. Therefore no uniform
  divide multiplier is accepted as a fix.

`arith_microbench` and `arith_cpp_microbench` test the arithmetic hypothesis
independently of convolution. The former forces PTX div/rem and is not a
proxy for CUDA constant-divisor lowering. The latter uses opaque register
values, eight independent streams and fixed unsigned constant divisors.
Relative to its add control, median ratios were approximately 1.43 for /2,
2.62 for /3 and /9, 4.21 for /27, 3.47 for %3 and %9, and 4.56 for %27.
These are diagnostic measurements (including benchmark issue/loop overhead),
not production coefficients. They establish that one common add/div/mod
capacity is insufficient; signedness, operand class and cost units must be
settled before a reusable backend cost contract is introduced. S5 semantic
operation counts must not be silently multiplied to encode elapsed time.

An additional probe used independent memory-sourced operands and measured SM
clock/global-timer ratios. Applying the resulting unsigned constant-divisor
costs to matched S5 source-operation identities, while retaining every work
count and dependency, gave the following diagnostic results:

| Case | Current joint, us | Arithmetic-cost probe, us | NCU, us |
| --- | ---: | ---: | ---: |
| Conv1D pointwise | 95.882 | 95.882 | 98.880 |
| Conv1D | 121.856 | 154.731 | 80.288 |
| Group Conv1D | 54.764 | 72.538 | 39.104 |
| Conv2D | 173.226 | 387.238 | 303.776 |
| Conv2D 1x1 | 83.885 | 83.885 | 112.992 |
| Conv2D symmetric | 74.716 | 76.850 | 122.464 |
| Group Conv2D | 204.223 | 438.045 | 305.664 |
| Conv3D | 144.105 | 363.163 | 431.680 |
| Group Conv3D | 171.364 | 406.864 | 473.728 |
| Conv3D NDHWC | 112.315 | 283.590 | 376.928 |

This is not accepted production calibration: three 3D cases enter the target
band, but both 1D cases worsen and symmetric Conv2D barely changes. The probe
also assumes nonnegative operands; signed floor semantics and proof provenance
must be handled explicitly in any implementation. It cannot be promoted by
selecting only the cases whose error improves. Remaining investigations must
distinguish tile-wide aggregation/overlap, representative-CTA work bias, and
memory completion latency from instruction throughput.

The independent `tma_latency_probe` issues a tiled TMA load followed by its
matching transaction-barrier wait, with a hot 2 MiB allocation and one issuing
lane. Across five measurements after warmup, median protocol completion was
446 ns for a 32x64 fp16 box, 515 ns for 32x128, 453 ns for 64x64, and
1,041 ns for 128x256. Equal bytes with different box geometry were not equal
latency. This includes issue/wait overhead, not an isolated memory-system
round trip, and must not be combined with a separately charged identical
protocol overhead.

A diagnostic additional 350 ns of TMA-read completion latency (unchanged
resource service, no new dependency edges) changed symmetric Conv2D from
74.716 to 93.046 us against 122.464 us measured. Pointwise Conv1D changed
95.882 to 101.482 us, remaining within the target. Ordinary Conv3D changed
only 144.105 to 145.505 us: its buffer/producer schedule largely hides this
delay. This supports a distinct completion-latency contract, rather than
scaling all transfer bandwidth or adding per-round elapsed time afterward.
The prototype currently uses an experiment-local resolver wrapper only;
neither the pinned backend nor the production scheduler has been patched.

Combining the unsigned arithmetic probe with that TMA diagnostic places seven
of ten cases within +/-30%, but Conv1D, Group Conv1D and Group Conv2D still
overpredict substantially. This is **diagnostic progress only**, not seven
production acceptances. The accepted source change still passes only the two
original target-band cases. Next, inspect the remaining cases' operation
granularity, uniform address work, and intra-tile scheduling before deciding
whether further correction belongs to S5, S6 or the backend cost contract.

### Logical-invariance and shared-bank diagnostics

The logical-invariance probe caps a pure integer operation's per-tile count at
the known participating-thread count only when its resolved operands contain
no logical-element coordinate, memory read or call. Distinct source operations
and all dependencies remain distinct. This is a proposed, explicit
loop-invariant materialization approximation, not the source IR's literal
execution count. The user approved this narrowly scoped approximation on
2026-11-27; unrelated compiler CSE/fusion modeling remains deferred.

Applied alone, it changes Conv1D from 121.856 to 86.487 us and Group Conv1D
from 54.764 to 39.243 us. Combining it with the independent arithmetic and TMA
probes puts the first seven 1D/2D cases within the target band, but produces
271.939, 285.874 and 142.609 us for Conv3D, Group Conv3D and NDHWC respectively.
Thus improvements from separate probes cannot simply be counted together:
changing work aggregation also removes part of the earlier arithmetic-cost
sensitivity. No combined prototype has yet passed all ten cases.

Additional NCU shared-bank diagnostics used three application replays per
case, separate from the unchanged one-replay acceptance observations. NDHWC
has 8,388,949 shared-load wavefronts, including 8,126,805 bank-conflict
wavefronts, and 4,194,304 shared-store wavefronts, including 3,670,016 conflicts.
These correspond to approximately 32x read and 8x write amplification. The
captured output transpose has matching strided shared accesses. The pointwise
control has no bank conflicts; ordinary Conv3D has only 2,946 store conflicts
out of 3,804,034 store wavefronts.

Changing only the NDHWC output transpose's shared service cost (unchanged
payload quantities, global traffic and dependencies) raises the original joint
prediction from 112.315 to 152.606 us. Combined with the three other probes it
gives 182.900 us against 376.928 us measured. Bank conflicts are a real missing
cost, but are insufficient to explain the main discrepancy. Do not scale TMA,
WGMMA or every shared access by LSU-only counters, and do not introduce these
diagnostic measurements as case-specific production multipliers.

Artifacts: `logical-invariance-cost-probe.json`, `shared-bank-cost-probe.json`,
`division-inspect/*/logical-invariance-facts.json`, and `ncu-banks/` in the
convolution experiment bundle. The central catalog now fixes all ten cases at
131,072 spatial outputs and retains their original tile configurations.
Verification so far: 49 S5 tests, 138 work/assembly tests and 10 catalog tests
passed; ten-case production-path reruns preserved runtime association. Broader
regression remains required after any further shared semantic change.

### Combined diagnostic and promotion requirements

A second arithmetic experiment varies the number of independent streams
(4/8/12/16) instead of attributing the benchmark's entire loop time to the
operation. Fitted incremental costs are approximately 1.91 for /2 and %2,
4.11 for /3 and /9, 6.08 for %3 and %9, 5.91 for /27, and 7.80 for %27.
The diagnostic uses the rounded classes 2/4/6/8. These are measured independently
of convolution, in the backend's existing issue-equivalent units. They are
not extra mathematical operations. Verify nonnegative dividend evidence before
using these unsigned costs for signed IR division.

Whole-grid valid-element counts can be independently calculated from the
frozen convolution geometry. Applying them only to the source operations with
the same retained activation guards as the input read changes ordinary Conv3D
from 144.105 to 226.188 us. This establishes representative-CTA boundary bias;
it does not authorize replaying discarded S4 branches. A production solution
must provide a frozen work-evaluation domain separate from representative
dependency coordinates.

Independent global-read microbenchmarks measure approximately 259--289 ns for
2--8 KiB cp.async transactions and 280--506 ns for corresponding uncached-L1
load/store sequences. A repeated, L1-cacheable 2 KiB load/store sequence takes
approximately 102 ns. These include instruction and synchronization overhead.
NCU diagnostics show 85.6% LSU L1 sector hits for Group Conv1D and no hits for
NDHWC. The diagnostic adds 100 ns for an L1 hit and 250 ns for a miss, weighted
by measured LSU sectors. This is an explicit mean-readiness approximation;
sector proportions do not prove an individual warp's completion latency.

For NDHWC's halfword shared reads, 32 conflict wavefronts per request correspond
to **64x payload-byte service**, because a 64-byte warp payload occupies 32
128-byte bank-service units. The earlier 32x byte probe understated this cost.
The updated experiment changes only shared service, not logical payload bytes.

Combining these independent diagnostic rules yields:

| Case | NCU, us | Combined diagnostic, us | Error |
| --- | ---: | ---: | ---: |
| Conv1D pointwise | 98.880 | 101.482 | +2.6% |
| Conv1D | 80.288 | 101.168 | +26.0% |
| Group Conv1D | 39.104 | 50.637 | +29.5% |
| Conv2D | 303.776 | 363.353 | +19.6% |
| Conv2D 1x1 | 112.992 | 90.365 | -20.0% |
| Conv2D symmetric | 122.464 | 95.045 | -22.4% |
| Group Conv2D | 305.664 | 377.920 | +23.6% |
| Conv3D | 431.680 | 414.657 | -3.9% |
| Group Conv3D | 473.728 | 429.931 | -9.2% |
| Conv3D NDHWC | 376.928 | 303.250 | -19.5% |

**This is not production acceptance.** In particular, the diagnostic identifies
the NDHWC transpose sites manually, substitutes geometry-derived work counts,
and relies on a uniform-expression approximation. Group Conv1D is
close to the acceptance boundary. A production implementation must obtain all
site/domain facts through generic contracts, preserve S6 model authority,
expose its hardware-cost assumptions and reproduce the result without scripts
patching a saved table. It must also validate the averaging order (mean of
per-round capped work is not generally cap of mean work), both scheduling
backends and non-convolution controls. The goal remains active.

Evidence: `combined-independent-probe-policy.txt` records the chosen diagnostic
rules before evaluation; `combined-independent-probe.json`,
`arithmetic-throughput-slope.json`, `global_read_*_probe.*`, `ncu-l1/`, and
`grid-work-cost-probe.json` retain the measurements. A 211-case S1--S7 plus
event-timeline regression of the **accepted condition-cost change only** is
running separately; it does not validate the diagnostic cost substitutions.

### Production promotion in progress: invariant integer work

S5 now proves eligibility from resolved integer operands, known participant
cardinality and Parallel logical axes. Memory reads, opaque calls, floating-point
operations, unresolved operands and expressions using a logical coordinate
are excluded. The explicit rule is one materialization per participating
thread per temporal instance, capped by the active logical-element count.
This is an upper-bound ownership approximation when the precise element-to-lane
layout is unavailable. It does not merge source operations.

The priced integrand scales only the original active domain. Capping occurs
before averaging; inactive rounds and inactive logical coordinates retain zero
work. Coordinate domains remain available for S6 allocations. When S6 changes
a model formula, it reapplies the frozen S5 policy to that new formula instead
of reusing a count from the earlier scenario. If the bounded formula cannot be
priced, literal model work is retained and that fact is reported. S7 only
forwards quantities and policy provenance.

Eleven materialization tests cover per-round capping, partial masks, inactive
coordinates, S6 model changes, invalidated operand proofs and eligibility
exclusions. The combined S5/S6-model, detached-table, dtype and integer-cost
contract test run passes 133 tests. The predicate-preserving
`materialization-v2` formal run completed all ten cases with matched runtime
associations. Conv1D is 86.487 us (+7.7%) and Group Conv1D is 39.243 us (+0.4%).
Only four of ten are within the target band at this point. The remaining
two-/three-dimensional underestimates are not fixed by this policy. Broader
regression of materialization remains outstanding; the separate condition-only
scan must not be used as evidence for it.

Additional independent controls confirm unsigned constant-division cost classes
on divisors 5/7/11/13/17/31/127. Signed, unrestricted-dividend microbenchmarks
produce different costs, especially for powers of two and division by nine.
The unsigned profile therefore requires explicit range/implementation
assumptions; mathematical equivalence alone does not prove what NVCC emits.
All quantified division/remainder operands examined in the ten S5 snapshots
have nonnegative-range proofs.

The H200 arithmetic-cost profile is now wired for formal validation. S5 emits
optional constant-divisor and nonnegative-dividend facts; S6 drops these hints
if it changes the work scenario, rather than reusing an obsolete range proof.
S7 forwards the facts into the detached scalar specification. Program binding
uses the independently measured reciprocal-division class, preserving semantic
operation count and recording `h200_nonnegative_constant_integer_division/v1`.
Other architectures, types and unproved operands retain the existing cost.
Native and event-timeline backends consume the same emitted ScalarWorkSpec.
This is an explicit positive-operand lowering approximation, not a claim to
reproduce the compiled SASS. The formal ten-case cost-profile run completed
with matched observations and latency for every case. Six of ten are inside
the target band. Conv2D is 250.067 us (-17.7%), Group Conv2D 261.070 us
(-14.6%), Conv3D 251.117 us (-41.8%), Group Conv3D 263.001 us (-44.5%), and
NDHWC Conv3D 95.476 us (-74.7%). Symmetric Conv2D remains 76.314 us (-37.7%).
The complete results are in `cost-v1-results.json` in the external experiment
bundle. The combined policy's 211-case regression is running separately.

### Next boundary: launch-average work versus representative dependencies

The dependency scenario remains CTA 0. A work-only launch-average view must
start from the selected S4 model, retain its source identities and fixed branch
choices, and vary only CTA coordinates in retained work masks. It must not
reconstruct discarded branches or change actor/protocol/address dependencies.
Only finite, resolved arithmetic formulas can be averaged; queries must not
simulate mutable kernel state. Optional averaging failure retains the existing
priced work and records why the approximation was declined.

Before production promotion, verify that the view preserves selected
definitions, that numerical facts tied to CTA 0 do not leak into other CTA
coordinates, and that S6 model projections consume the resulting frozen work
formula without replacing it with earlier representative-CTA counts.
Materialization capping must still occur per temporal/CTA instance before any
average. The existing geometry-based diagnostic is not this implementation.

A second diagnostic now evaluates the actual retained S4/S5 mask formula,
without a hand-written convolution geometry formula. For Conv3D, the same
source integer operation has 30,080 active logical invocations across the
representative CTA's fourteen rounds, versus 50,807 averaged across the launch.
This confirms the boundary-CTA bias directly from the selected model.
The bounded NumPy evaluator is diagnostic only; production promotion still
requires typed arithmetic checks, scoped-fact validation and the S6 frozen
work-consumption contract above. Evidence: `frozen-grid-probe/<case>/results.json`.

### Formal launch-average and TMA completion iteration

S5 now implements `launch_mean_retained_mask/v1`. Its private query view starts
from the selected S4 definitions and removes representative CTA substitutions
and their numerical facts. A selected CTA-dependent branch is not extrapolated.
Retained predicates must agree with the representative mask under the original
CTA binding and frozen coordinate bounds. The finite evaluator accepts only
bounded integer arithmetic with proved ranges, scalar Boolean masks and finite
rectangular coordinate domains; it rejects memory reads and unknown state.
This evaluator counts a formula, not an executing kernel.

Counts are computed separately per temporal instance and CTA; the approved
per-thread materialization cap is applied before averaging. The average is
distributed over the representative operation's existing active support.
When some representative rounds are empty but the operation has active rounds
elsewhere, `whole_temporal_domain_active_support` conserves the launch-average
total over that complete domain. Empty representative rounds remain empty.
This is an explicitly recorded ownership/temporal-distribution approximation,
not a claim that each CTA has the same per-round work. An operation absent
throughout the representative domain is never created. S6 changes to the model
predicate discard the old launch scale and report that fallback; S7 consumes
only the resulting quantities and assumptions.

The initial optional-policy implementation declined a valid mask-equivalence
proof because it omitted already-known loop bounds. The `grid-v3` run includes
that correction; `grid-v4` additionally handles empty boundary rounds. Earlier
`grid-v1`/`grid-v2` outputs did not apply this policy and are not acceptance.
All ten `grid-v3` tables preserve Region structure, launch, operation identities,
actors and dependency edges versus `cost-v1`. Dependency-list ordering varies
between processes; the audit compares sorted full edge records with multiplicity,
not just endpoint names (`grid-v3-structure-audit-canonical.json`).

Program binding also uses the public TileSight `latency_extra_s` contract for
`h200_tma_read_completion_extra_350ns/v1`: H200 global-to-shared TMA gets a
350 ns fixed completion overhead from the independent TMA/transaction-wait
probe family. Byte traffic and resource service remain unchanged. Other engines
and architectures retain their existing policy. This is a declared fixed-overhead
approximation; it does not claim an exact source-kernel instruction latency.
No backend checkout or scheduling algorithm is patched.

The formal `memory-v1` run completed all ten cases with matched observations;
**nine of ten** meet the ±30% goal. Representative results (microseconds):

| Case | Joint | NCU | Error |
| --- | ---: | ---: | ---: |
| Conv3D | 407.210 | 431.680 | -5.7% |
| Group Conv3D | 422.484 | 473.728 | -10.8% |
| Symmetric Conv2D | 95.045 | 122.464 | -22.4% |
| NDHWC Conv3D | 149.135 | 376.928 | -60.4% |

The remaining NDHWC gap must be closed through a general shared-bank service
contract, not the diagnostic's manually selected operation indices. The same
capture's LayoutInference already contains shared layouts and parallel-loop
thread/index maps. Planned IR has no such thread/index maps. A future binding
must establish access identity across these two snapshots, preserve semantic
bytes separately from bank-service bytes, and avoid assigning LSU bank work to
the input cp.async/TMA or WGMMA paths. `ndhwc-inferred-layouts.json` and
`ndhwc-planned-layouts.txt` retain the evidence.

The current focused work/model/binding suite passes 147 tests. The condition-only
full scan completed 209 cases and timed out on both persistent GQA cases at
1200 seconds; these two are not marked passed. The cost-profile scan and the
latest complete-policy scan remain separate background jobs. Full regression
and persistent timeout comparison are still required before goal completion.

### Compiler-layout read-service iteration and scan storage

`bank-v1` closes a narrow shared-read service contract. The same compilation
captures a read's Buffer identity, logical indices, physical indices and
parallel thread/local-index expressions at LayoutInference. Forward expressions
are frozen before S4 transport; reconstructing Fragment helper variables after
JSON transport is not a reliable identity map. S5 admits only finite injective
scalar reads with complete active warps, a unique matching compiler access and
a uniform bank-service ratio. Potentially vectorized contiguous per-thread
reads, partial warps, ambiguous accesses and temporal domains retain the prior
cost model. Changed S6 model formulas invalidate this optional proof.

S7 carries semantic bytes and shared service-equivalent bytes separately.
Program binding uses public `Context.traffic_assumptions`: the shared read port
gets bank-service bytes, while the operation payload and register bytes remain
unchanged. Both scheduling backends use the current clock, utilization and
residency through GenericOracle. No operation-index matching or NCU-derived
per-operation multiplier is used.

NDHWC's formal matched joint result is **192.157 us** versus 376.928 us
(-49.0%). This improves the previous 149.135 us but does not meet acceptance.
Ten new focused layout/transport/traffic and completion tests pass. Vectorized
shared writes are not yet priced by this policy. The earlier diagnostic that
reached 303.250 us also included global-read completion overhead; it was not a
shared-bank-only experiment. Public latency-table sensitivity is retained in
`ldst-completion-sensitivity.json` (its totals include 2 us launch overhead).
Any next completion policy must distinguish proven compiler cp.async from
ordinary LD/ST using instruction evidence and independent microbenchmarks.

`memory-v1-regression` stopped while writing results after 200 reported tasks
because the root filesystem filled; it is incomplete, not a semantic failure.
Finished condition-only and cost-v1 JSON artifacts were gzip-compressed and
SHA-256 verified before removing the uncompressed copies. The archive manifest
retains original paths and hashes. The largest persistent frontend JSON alone
was about 8 GB, so reporting cost must be distinguished from analysis timeout.
`--summary-artifacts` now omits only the expanded frontend graph, retaining
validation, diagnostics, source audit, Program tables and latency analysis.
`bank-v2-regression` runs all 211 example/new-catalog entries with this option;
its result is pending. The scan also passes compiler read-layout facts through
the same S3 input contract as the ordinary profiling entry.

New experiment outputs will use the verified writable data-disk directory
`/data3/ang.gao/tilesight-runs/conv-calibration-20261127` (about 150 GiB free at
verification). Existing running jobs keep their original paths. The UID-owned
root-filesystem inventory found 64.7 GiB, predominantly experiment data in `/tmp`;
the approximately 103 GiB home directory is on `/data3`, not the root filesystem.

### Compiler-proven asynchronous completion and ten-case acceptance

`copy-v1` adds `h200_cp_async_read_completion_extra_235ns/v1`. The same
compilation's LowerTileOp snapshot identifies actual `ptx_cp_async` source
reads by native storage identity. An async preference annotation is insufficient:
lowering may decline it. Mixed ordinary/async reads and opaque pointer escapes
decline this optional fact. S5 attaches the proved implementation class to the
read quantity; S7 forwards it. The H200 cost adapter adds 235 ns through public
`latency_extra_s`, leaving bytes, resource service, actors and dependencies
unchanged. Ordinary LD/ST and other architectures do not inherit the overhead.

The independent cp.async/wait microbenchmarks measured about 245--313 ns over
2--16 KiB. Subtracting the existing H200 shared-port payload term (approximately
10--80 ns) gives an approximately 235 ns residual. This is a recorded completion
approximation, not a convolution-fitted multiplier or an exact instruction
latency. It does not use per-kernel cache counters. The NDHWC prediction changed
from the bank-only 192.157 us to 276.337 us; the other nine remained unchanged.

The formal public-entry rerun reused the frozen NCU observations with all ten
runtime associations matched. Output spatial positions remain 131,072, with
the established tile configuration. Results are kernel-body microseconds:

| Case | NCU | Joint prediction | Relative error |
| --- | ---: | ---: | ---: |
| Conv1D pointwise | 98.880 | 101.482 | +2.6% |
| Conv1D | 80.288 | 89.933 | +12.0% |
| Group Conv1D | 39.104 | 46.748 | +19.5% |
| Conv2D | 303.776 | 352.651 | +16.1% |
| Conv2D 1x1 | 112.992 | 90.365 | -20.0% |
| Conv2D symmetric | 122.464 | 95.045 | -22.4% |
| Group Conv2D | 305.664 | 367.120 | +20.1% |
| Conv3D | 431.680 | 407.210 | -5.7% |
| Group Conv3D | 473.728 | 422.484 | -10.8% |
| Conv3D NDHWC | 376.928 | 276.337 | -26.7% |

All ten satisfy the accuracy target. Completion of the overall goal still
requires the full shared-path regression. The focused work/model/binding suite
passes 127 tests. The canonical table audit verifies unchanged Region topology,
launch, source/instance/actor identities and full dependency records (including
multiplicity) against `cost-v1` for every case. No backend checkout is modified.

Evidence under the data-disk experiment root: `copy-v1-results.json`,
`copy-v1/<case>/{model,joint}/report.json`, `copy-v1-structure-audit.json`,
and `copy-v1-focused-tests.log`. `copy-v1-regression` runs the latest source
against all 211 example/new-catalog cases using summary artifacts. Results are
pending; the earlier bank-only scan does not validate the new completion class.
Vectorized shared-write service and general ordinary-load completion remain
outside these narrow policies, even though the fixed ten-case target is met.

The follow-up `copy-v2` closes context precedence for inherited access-ID
traffic assumptions: expand them to their matching operation paths before
overriding only the target shared read's service demand. Other aliases retain
their original traffic. This avoids a higher-priority access-ID assumption
silently shadowing the service correction. Thirteen native cost-contract tests
and twelve event-backend tests pass, including actual public analyze calls
that distinguish service demand from completion latency and preserve payload.
The joint-reuse test fixture was updated to supply the current Launch/Context
contract; no production fallback was added for malformed test objects.

All ten formal public-entry joint runs were repeated after this correction;
their predictions are identical to the table above. `copy-v2-acceptance-audit.json`
checks the exact frozen catalog entries, computes 131,072 spatial outputs for
each convolution, and verifies unchanged launch, Region, actor/operation
identities and full dependencies against the original frozen baseline. Both
NCU association and the accuracy band pass for all ten. These artifacts and
the test logs also have a local copy outside the repository.

Regression is still pending: the new-catalog 211-case scan and the old-catalog
273-entry scan run the frozen `copy-v1` source. The latter retains the existing
deferred-case policy. The isolated `copy-v2` delta above has separate alias and
two-backend tests plus the ten-case joint rerun; do not label the running scans
as having tested that later delta. Compare old-catalog failures against
`full-r8` rather than counting pre-existing entry/compiler failures as regressions.

### Regression correction: weighted mask integration

The broad scan found a real regression in Sliding Attention. Launch averaging
produced `float64(if_then_else(mask, 1, 0)) * 0.890625`; the integrator failed
to retain its closed masked sum and enumerated logical coordinates until the
65,536-coordinate budget expired. Source/dependency structure was unchanged.
This is a formula-consumption defect, not a missing source value or a reason
to increase the budget or disable averaging for WS.

`copy-v3` repairs the common formula integrator: factor float64 pricing weights
independent of the coordinate being summed, and push float64 casts into each
conditional branch before summation. It does not cast an aggregate in place
of its terms, alter unknown conditions, or widen the integer-cast policy.
Tests cover both fixed and round-dependent weights and per-term float64
conversion. All 128 work/model/assembly tests pass. The real Sliding Attention
rerun has no assembly requirements and returns 229.197 us in 26.3 seconds.
The first directed invocation lacked its S4 subprocess import path and is
excluded; `copy-v3-sliding-r2` is the valid result.

The ten formal joint runs were repeated after this fix: all associations match,
all errors remain within +/-30%, and differences from `copy-v2` are only
floating-point roundoff. `copy-v3-full-regression` now scans both catalogs and
the examples (484 listed entries, retaining five old-catalog deferrals) from
the final source snapshot. It uses a 3,000-second per-case limit because the
frozen baseline's causal persistent case already took 1,929 seconds; its earlier
1,200-second timeout cannot by itself establish a new regression. S4's separate
300-second limit and fallback policy are unchanged. Full results remain pending.

The comparison reference `full-r8` records implementation commit `3b89686`;
the `src` difference to the frozen calibration commit `0533fa5` consists only
of comments/docstrings in WS averaging. Snapshot integrity is checked over all
483 Python source files, including capture and Program binding (not only the
scanner's frontend digest). The acceptance audit requires a numeric latency
for each previously passing case, unchanged deferrals, no missing catalog
entries and no source edits during the run. A frontend `completed` status
without latency does not count as a pass.
The audit also compares diagnostic stage/code/owner/detail with the baseline
frontend reports, checks for added assembly requirements, and rejects new
coarse-analysis fallbacks. Existing unresolved S4 diagnostics and the existing
TopKTopP coarse path are retained as baseline limitations, not counted as new
failures or silently treated as exact analysis.
The historical `full-r8` bundle omitted standalone example frontend reports.
All five examples were therefore rerun on an exact `0533fa5` archive; they
completed successfully. `frozen-examples-regression` supplies their detailed
diagnostic/approximation reference instead of inferring it from latency alone.

### Interface regression and frozen-baseline comparison

The current frontend and common-interface test manifest covers 107 files. Its
first run reported 1,307 passes, five skips, two expected failures, and ten
failures. Repeating the four affected files on an exact `git archive 0533fa5`
reproduced all ten failures (33 other tests passed); these are not introduced
by the convolution policies.

Eight failures used the obsolete S7 call contract: they passed an S5 `Module`
directly to operation assembly instead of the sealed S6 model. The matrix-store,
WGMMA and named-barrier tests now obtain events and facts from the real S6 plan;
their original byte-count, matrix-shape, FLOP and zero-cost arrival assertions
are retained. The remaining two failures required the S5 and S6 profile maps
to be the same Python object. The updated interval-projection test instead
checks that the original S5 map and its contents remain unchanged and that
unchanged individual profile rows are reused in the S6 view. No production
fallback was added for the obsolete interface.

The full 107-file manifest passed after these test-only corrections:
**1,317 passed, five skipped, two expected failures, zero failures** in 123.32 s.
The running kernel scan still uses the identical 483-file production snapshot;
only the four test files were updated. Logs are
`frozen-interface-failures.log`, `copy-v3-interface-tests.log`, and
`copy-v3-interface-tests-r2.log` in the external calibration run directory.

### Regression environment and artifact retention

Both new-catalog persistent cases completed in the final `copy-v3` run,
without requirements, findings or coarse fallback. Noncausal completes in
1,024.62 s and predicts 2,554.762 us; causal completes in 1,991.04 s and predicts
1,531.077 us. Their event/constraint counts match the frozen baseline:
60,479/417,079 and 64,265/421,595 respectively. Causal S5 takes 534.26 s versus
559.79 s in the baseline, and S6 takes 845.55 s versus 866.68 s. Its earlier
1,200-second scan timeout was an insufficient scan budget, not evidence of a
new parser failure. These are functional regression observations, not a new
persistent latency-accuracy claim.

The earlier CPU-only old-catalog scan failed to import
`gdn-production-fused-gdr-s8192` and `gdn-production-chunk-offsets`: their upstream
module calls `torch.cuda.get_device_properties()` during import, while the
scanner sets `CUDA_VISIBLE_DEVICES=''`. Both were rerun with the same frozen
`copy-v3` source and catalog, exposing the validation H200 to the direct worker.
Both complete without assembly requirements or a coarse fallback; model
latencies are 161.903 us and 2.064 us. This is an entry-environment correction,
not a workload or dependency change. `copy-v3-gpu-entry-recheck/manifest.json`
records the commands and environment; the original CPU-only failures remain
in their scan results. Acceptance may resolve only that exact import failure
using the successful, provenance-matched recheck.

At the user's request, redundant expanded traces/reports, analysis snapshots,
raw NCU captures/CSV detail and caches in the user's `/tmp` trees were deleted
(67.187 GiB). Compact observations, the ten-convolution baseline reports,
regression results/diagnostic summaries, independent microbenchmark CSVs and
source/configuration evidence were retained. The retained trees moved under
`/data3/ang.gao/tilesight-runs/conv-calibration-20261127/tmp-retained-20261127/`;
their original `/tmp` paths are symlinks. `tmp-cleanup-manifest.json` records
individual removals, protected evidence, checksummed moves and skipped active
temporary directories. Historical references to expanded traces or raw NCU
files above describe experiments that ran; those disposable artifacts are no
longer retained. Current formal acceptance reports and the final regression
snapshot already lived on `/data3` and were not removed.

## CAL-001 High-level sum reduction implementation work

Status: root cause supported by sensitivity experiments; design and
implementation pending. Primary owner: S5 workload analysis.

### Cases and baseline

TileOps v0.1.0 on H200, fp16 input `[131072, 1024]`, `block_m=1`, 256 threads
per CTA. Each row performs two sum reductions to compute centered variance;
Std additionally takes a square root, and VarMean also writes the mean.

| Case ID | NCU latency | Joint prediction | Relative error |
| --- | ---: | ---: | ---: |
| `v010-welfordreducekernel-large-std` | 221.600 us | 107.162 us | -51.6% |
| `v010-welfordreducekernel-large-var_mean` | 213.472 us | 107.186 us | -49.8% |
| `v010-welfordreducekernel-large-var` | 211.072 us | 107.152 us | -49.2% |

Code baseline: `0533fa5`, with the enlarged input configuration. All three
paths produced latency; successful NCU collections used one replay. Increasing
the row count further preserved approximately twofold underprediction, so this
is not explained by small absolute kernel latency alone.

### Established facts

- S5's high-level `reduce` rule in `frontend/work/rules.py` uses input element
  count minus output element count: 1,023 additions per reduction here.
- The assembled reduction retains this count but does not include its internal
  shuffle operations or shared-memory exchanges.
- Captured CUDA uses `tl::AllReduce<tl::SumOp, 256, 1, 0,
  tl::NamedBarrier<256>>`. Each thread first accumulates four elements, then
  combines across three shared-memory stages and five warp-shuffle stages.
- This is the high-level tile reduction path. It is distinct from the existing
  low-level `thread_allreduce` hardware-collective approximation.

The captured implementation implies the following work per reduction:

| Component | Work |
| --- | ---: |
| Local accumulation, including initial addition to zero | 1,024 additions |
| Cross-thread combines | 2,048 additions |
| Warp shuffle | 1,280 lane operations |
| Internal shared writes | 3,072 bytes |
| Internal shared reads | 3,072 bytes |

There are two reductions per row. The template has six internal barrier calls
per reduction and the captured caller adds one preceding CTA synchronization.
These are generated-code counts, not verified dynamic SASS counts; NVCC may
remove additions to zero or perform other optimizations outside the current
analysis scope.

### Diagnostic experiments

The experiments substituted costs into saved S7 tables, without changing the
production implementation or repeating NCU collection. They preserved measured
clock, residency (8 CTAs/SM), and traffic scaling. One full wave of 1,056 CTAs
was analyzed and multiplied by 125 waves; the unchanged table reproduced each
original prediction before applying substitutions.

| Case | Only increase additions to 3,072 per reduction | Also model shuffle and shared exchanges |
| --- | ---: | ---: |
| Std | 128.388 us | 199.430 us |
| VarMean | 128.411 us | 199.455 us |
| Var | 128.376 us | 199.412 us |

The expanded experiment chains the implementation stages in execution order
but assigns no barrier duration. Remaining underprediction is approximately
5.5% to 10.0%; it has not been attributed to synchronization. The experiment
supports missing reduction implementation work as a major cause, but does not
establish an exact hardware timing model.

### Boundary and pending design

- S5 must own the reduction work calculation, including communication work
  when using an implementation-based counting policy. S7 is assembly only;
  the diagnostic substitution is not the intended implementation location.
- S6 owns execution dependencies and any modeled internal synchronization.
  Decide how it consumes implementation-stage information without independently
  recomputing work or duplicating source-visible operations.
- Read reduction shape, axis, dtype, initialization, and physical participants
  from established facts. Also establish the fragment-to-thread layout and the
  actual reduction group per output. CTA thread count alone is insufficient:
  one CTA can reduce multiple rows independently.
- Current layout capture forwards shared layout facts; it does not yet provide
  a complete reduction fragment-to-thread contract to S5. Determine which
  layout facts can be forwarded from the existing compilation and which cases
  need an explicit, reported implementation approximation.
- Define a versioned counting rule for local, warp, cross-warp, and applicable
  hardware reductions. Do not universally multiply `N-1` or hardcode the
  Welford counts for all `reduce_sum` operations.
- Keep implementation work and mathematical work distinguishable, and count
  internal communication only once. Validate multiple rows, subgroup sizes,
  dtypes, and WS participants before claiming general coverage.

### Evidence locations

Source kernel: `tools/tileops_cases/suites/tileops-v0.1.0/sources/src/tileops/_kernels/reduction/reduce.py`,
`_welford_reduce_kernel`.

Run bundle on the H200 validation host:
`/tmp/s6-model-authority-20261126/underestimate-large-20261127/`.
Per-case `runs/<case>/tileops-v0.1.0/<case>/` contains captured CUDA, joint
reports, and event timelines. `welford-diagnosis/run.py` and
`welford-diagnosis/sensitivity.json` contain the diagnostic experiment.
These are external validation artifacts, not repository test fixtures.

### Resident-group integration (2026-11-29)

The event route now uses `resident_cta_groups_v1` at the post-cost launch-spatial
boundary. It rebinds the unchanged Program to residency-one resource rates,
preserves fixed completion latency, and schedules complete CTA copies on shared
SM calendars. S5 work, S6 dependencies, original operation totals and observed
traffic remain unchanged. See `integrations/tilesight/README.md` for the exact
consumption contract and barriered-wave approximation.

Using the same enlarged saved S7 tables and NCU observations as the diagnostic:

| Case | Previous joint, us | Integrated joint, us | NCU, us | Error |
|---|---:|---:|---:|---:|
| RMSNorm | 413.615 | 309.057 | 258.816 | +19.4% |
| Sigmoid | 616.134 | 306.394 | 262.528 | +16.7% |

These are kernel-body times with identical workload/input shapes; no new NCU
capture or case coefficient is used. The actual tail groups are simulated;
the selected full-wave bandwidth policy is retained. The formal catalog input
sizes are unchanged. Nineteen targeted tests pass, including original-route
comparisons, residency one, asynchronous fixed latency, per-CTA WS-style carries,
serial entry/exit, zero trips, mixed work-group counts and tail bandwidth binding.

A complete examples/new/old catalog regression finished with S4 limited to
300 seconds and whole-case budget 7,200 seconds: 484 cases, 460 positive latency
results, no whole-case timeouts. All 206 new-library cases and five examples
produce latency with zero assembly requirements; no previously successful case
in the preceding 211-case regression lost latency. Both new persistent cases
complete without the coarse fallback (noncausal 1,016.8 s; causal 1,981.0 s).
The old catalog has 249/273 latency results: 21 entry/capture failures and three
assembly/protocol requirement cases (grouped-tight MoE, RoPE decode, dense FP8).
Those old-catalog failures have not been classified as new regressions against
a matched old-catalog run. This is coverage validation, not a full-catalog NCU
accuracy measurement. Evidence is in the external
`resident-groups-20261129/` bundle: `acceptance.{py,json,log}`, `tests-final.log`,
`job.json`, and `full-regression/`. Backend integration revision:
`614b61997bff8c4cef99751253396388f3a53b0b`; pre-change frontend commit: `0f874d8`.

### Paired new-catalog accuracy regression (2026-11-29)

All 206 current S7 tables were re-evaluated through the official `joint_profile`
entry with their existing NCU observations. Every case's current middle-IR digest
equals the planned-IR digest associated with that observation; all observation
associations and joint runs complete successfully. This reuses measured evidence,
not a new GPU collection. Temporary enlarged RMSNorm/Sigmoid experiments are not
substituted into the fixed-catalog population.

Signed error is `joint / NCU - 1`:

| Metric | Previous | Current |
|---|---:|---:|
| Within +/-30% | 109/206 (52.9%) | 138/206 (67.0%) |
| Underprediction beyond 30% | 11 | 34 |
| Overprediction beyond 30% | 86 | 34 |
| Median absolute percentage error | 27.7% | 14.9% |

Fifty cases enter the +/-30% band; 21 leave it. Excluding TopKMask/TopKTopP from
the main accuracy population gives 137/204 within the band. Among the remaining
68 cases with NCU duration at least 100 us, 46 are within the band (previously
39), 15 underpredict and seven overpredict. Both persistent GQA predictions are
unchanged, with causal/noncausal ratios 4.080 and 3.483 respectively.

Prioritize the newly exposed low predictions: FP8 Quant moves from -13.9% to
-41.9%; affine GroupNorm from -22.2% to -50.3%; the three Welford cases from
-24.3..-25.5% to -42.5..-43.5%. Their primitive workload records are unchanged,
so the timing change is scheduling-induced. This does not by itself distinguish
overly optimistic overlap from previously masked reduction/communication cost
omissions. Audit both hypotheses before changing work or dependencies. FP8 Quant
contains an absmax reduction; GroupNorm contains two sums. Reuse the CAL-001/003
reduction evidence, without introducing case-specific corrections. Sinusoidal
remains a simpler independent underprediction (-67.0%) to inspect afterwards;
complex DSA, MoE and attention cases follow. Previously deferred compiler-driven
overprediction and coarse-path cases remain separate.

Evidence: external `resident-groups-20261129/accuracy-replay.py`,
`accuracy-results.json`, `accuracy-summary.json`, `accuracy-work-comparison.json`,
and per-case `accuracy-replay/` records, each retaining its NCU evidence path,
old/new comparison, table identity, adopted measurements and scheduling policy.

## CAL-002 Welford input transfer engine classification

Status: observed discrepancy; secondary to CAL-001 in this experiment.

The captured CUDA loads the input through ordinary vector loads/stores
(`uint2`), while the assembled global-to-shared transfer is classified as TMA.
Changing only this engine to LD/ST left the joint prediction unchanged in the
saved-table experiment, including when combined with expanded reduction work.
It therefore does not explain the measured Welford underprediction in that
experiment.

Follow-up: trace transfer semantics into the assembled primitive and correct
the classification at the responsible boundary. Do not treat the unchanged
latency as proof that the classification is correct, or generalize its lack of
timing impact to other kernels.

## CAL-003 GroupNorm reduction work sensitivity

Status: same missing high-level reduction components as CAL-001 confirmed;
exact timing contribution remains uncalibrated. Investigated 2026-11-27.

Case `v010-groupnorm-affine-f16-m8192-d256` uses the enlarged fp16 input
`[131072, 256]`, with 128 threads per CTA and residency 16. NCU latency is
96.384 us; the joint prediction is 73.277 us (-24.0%). At twice the row count,
the earlier trend measurement was 188.896 us versus 144.029 us (-23.8%).

Captured CUDA contains two `AllReduce<SumOp, 128, 1, 0, NamedBarrier<128>>`
calls. Per reduction, the source implementation has 256 local additions,
896 cross-thread additions, 640 shuffle lane operations, and 1,024 bytes each
of internal shared reads and writes. The current high-level rule counts only
255 additions. Counts include initial additions to zero and are not dynamic
SASS measurements.

Saved-table sensitivity results, with clock, traffic scaling and residency
fixed, are:

| Variant | Predicted latency |
| --- | ---: |
| Unchanged baseline | 73.277 us |
| 1,152 additions per reduction | 82.659 us |
| Explicit additions, shuffle and shared stages, zero barrier duration | 108.803 us |

The expanded stage model overshoots NCU by 12.9%. It establishes sensitivity
to missing components, not an exact fix or a transferable timing coefficient.
Both the work-counting policy and the internal-stage scheduling approximation
need validation. Changing the input transfer from TMA to LD/ST again leaves
these diagnostic results unchanged.

Evidence: `retry/<case>/tileops-v0.1.0/<case>/` and
`groupnorm-diagnosis/{run.py,sensitivity.json}` under the CAL-001 run bundle.
The one-wave diagnostic reproduces the baseline using 2,112 CTAs per wave
and 63 modeled waves. No production model changes were made.
