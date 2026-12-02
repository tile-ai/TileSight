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


## CAL-004 FP8 Quant underprediction after resident scheduling

Status: main bottleneck narrowed down; no production cost change adopted.
Investigated 2026-11-29 after commit `117632e`.

The fixed case `fp8-quant` has input `[1048576, 128]` bf16, 262144 CTAs,
128 threads and 16 resident CTAs per SM. Each CTA handles four rows: a 1024-byte
input, a 512-byte FP8 output and 16 bytes of scales. NCU is 177.888 us; current
joint prediction is 103.375 us (-41.9%), previously 153.117 us (-13.9%).

The captured CUDA implements absmax using four local values per thread followed
by `AllReduce<MaxOp,32,...>`: five XOR-shuffle stages, no shared-memory exchange.
The abstract S5 rule counts 512 abs and 508 max combines per CTA. The CUDA-level
work includes 512 local max operations (including initialization) plus 640
warp-stage max operations and 640 shuffle lane operations. The four logical
scale/reciprocal values are also computed redundantly by the 128 physical lanes.
These are lowering-level facts, not a claim about final SASS instruction counts.

Saved-Program sensitivity experiments preserve all dependencies, measured
traffic, clock and residency. Increasing max work to 1152, using float32 for
that reduction, adding 640 shuffle operations, and separately increasing the
three four-element scalar calculations to 128 each all leave the prediction at
103.375 us. Thus these workload discrepancies do not explain the current
latency error under this scheduling/cost model. FP8 conversion remains under
its existing declared approximation; no new conversion rule is introduced.

The resident group lasts 826.997 ns, with 805.686 ns of DDR service (97.4% busy).
NCU reports 420011520 DDR bytes in 177.888 us, or 2.361 TB/s; the prediction
corresponds to about 4.063 TB/s. Ordinary global-to-register LD/ST currently has
bandwidth-derived service/completion but no separate fixed read-completion
latency. The candidate gap is latency hiding / attainable bandwidth, not missing
measured byte volume. This is not yet proof that a particular fixed latency is
correct or that no other issue constraint contributes.

Diagnostic sweeps add fixed latency to ordinary global LD/ST reads only:

| Added completion latency | FP8 Quant, us | Affine GroupNorm, us |
|---|---:|---:|
| 0 ns | 103.375 | 48.503 |
| 100 ns | 103.375 | 56.994 |
| 200 ns | 103.375 | 68.485 |
| 400 ns | 121.919 | 104.741 |
| 800 ns | 171.919 | 180.341 |

GroupNorm NCU is 97.632 us. The sweep establishes sensitivity, not a fitted
800-ns policy: that value would badly overpredict GroupNorm. An independent
ordinary-LD/ST dependent-load/throughput probe, varied by CTA payload and
residency, is required before changing the common completion-cost contract.
Keep service occupancy separate from completion latency; do not add this cost
in S5 or rewrite S6 dependencies. Welford's current input is modeled as TMA and
already carries its own completion policy, so it is not covered by this LD/ST
hypothesis. Its reduction-work and transfer-classification issues remain CAL-001/002.

Evidence: external `resident-groups-20261129/fp8-diagnosis.{py,json,log}`,
`fp8-latency-sensitivity.{py,json,log}` and
`groupnorm-latency-sensitivity.{py,json,log}`. All modifications were diagnostic
Program copies; production scheduling and workload code remain unchanged.

## CAL-005 Reduction-family audit with resident CTA scheduling

Investigated 2026-11-29 against `117632e`, using current saved S7 tables and
the matched NCU observations from the full-catalog accuracy replay. These are
diagnostic substitutions, not fresh GPU measurements or production changes.

### Separate high-level and explicit reductions

Welford, affine GroupNorm and BatchNorm train/backward contain two high-level
sum reductions. Welford and BatchNorm each count 1023 additions per reduction;
the captured implementation has 1024 local additions, 2048 cross-thread
additions, 1280 shuffle lane operations, and 3072 bytes each of internal shared
reads and writes. GroupNorm counts 255 additions; its implementation has 1152
additions, 640 shuffle lane operations, and 1024 bytes each of shared reads
and writes. These include initialization additions and are CUDA-template
counts, not final SASS counts. The implementation/layout boundary remains
the one described in CAL-001; none of these counts is a universal reduction
multiplier.

Logical Reduce and ReduceProd instead express their reduction stages directly
in the captured IR. Walking S7 regions with their loop multiplicities gives:

| Per-CTA work | Logical Any/All | CountNonzero | ReduceProd |
|---|---:|---:|---:|
| Shuffle lane operations | 1280 | 1280 | 1280 |
| Main combine operations | 2311 OR | 2311 integer adds | 3079 FP32 multiplies |
| Shared write bytes | 32 | 32 | 2108 |
| Shared read bytes | 28 | 28 | 2108 |

These counts match the explicit source stages, including loops of 4, 5 and 7
iterations; ReduceProd additionally has a three-iteration local combine loop.
Thus a missing high-level reduction expansion does not explain those four
cases. Their roughly 9-us NCU durations also warrant larger fixtures before
drawing quantitative conclusions about their remaining errors.

### Current-scheduler sensitivity

All six unchanged baselines reproduce the full-catalog accuracy results to
relative tolerance 1e-9. Measured clock, occupancy and global/L2 traffic totals
are held fixed. The expanded variant replaces each high-level reduction with
ordered local-compute, shared-exchange and shuffle/combine stages, retaining
its external dependencies. It adds no barrier duration. Both work and internal
stage ordering change in this diagnostic, so the result does not isolate a
single throughput parameter.

| Case | NCU us | Current joint us | Additions only us | Expanded stages us |
|---|---:|---:|---:|---:|
| Welford Std | 200.320 | 113.262 | 115.929 | 130.954 |
| Welford Var | 197.056 | 113.260 | 115.926 | 130.927 |
| Welford VarMean | 198.464 | 113.267 | 115.937 | 130.918 |
| Affine GroupNorm | 97.632 | 48.503 | 60.757 | 66.543 |
| BatchNorm train | 12.640 | 8.102 | 8.188 | 7.688 |
| BatchNorm backward | 23.680 | 15.378 | 13.928 | 15.505 |

Missing implementation work is confirmed, but the expanded Welford predictions
remain about 34--35% low, and GroupNorm remains 31.8% low. The older CAL-001/003
timing experiments used a different spatial scheduler and cannot establish
the size of the contribution under the current scheduler.

BatchNorm backward's additions-only decrease was checked separately. Only the
two reduction costs change; the operation counts and memory costs are unchanged.
The three-CTA group's CUDA busy time rises from 8.768 to 8.832 us, while DDR
busy time stays 13.804 us. FIFO resource order changes, shortening group elapsed
time from 15.378 to 13.928 us. The corresponding single-CTA template increases
from 7.164 to 7.175 us. This is a scheduling interaction, not evidence of reduced
work. Whether its overlap matches hardware remains unvalidated.

### Remaining questions and boundaries

- S5 owns implementation work; S6 owns its stage dependencies. S7 must not
  infer missing reduction stages from a scalar count.
- Explicit shuffle currently uses generic CUDA/dtype throughput, and no
  independent completion-latency entry is supplied. Synchronization durations
  are also zero in this experiment. These are cost-model hypotheses requiring
  separate evidence, not permission to fit a delay to the observed error.
- The current catalog has 25 cases with a high-level reduction: 14 within
  +/-30%, 10 below -30%, and one above +30%. A new counting policy needs these
  controls as well as the underpredicted cases; adding a global multiplier is
  not justified.
- Enlarge the explicit-reduction and BatchNorm fixtures before timing
  calibration. Keep their workload audit separate from latency conclusions.

Evidence under external `resident-groups-20261129/`:
`reduction-family-diagnosis.{py,json,log}`,
`reduction-family-catalog-audit.json`, and
`batchnorm-order-diagnosis.py`, `batchnorm-order-comparison.json`,
`batchnorm-detail-*.json`, `batchnorm-schedule-*.json`.

## CAL-006 Hardware ablation separates Welford from GroupNorm

Investigated 2026-11-29. CAL-005 established missing work but did not locate
the dominant latency discrepancy. The following hardware measurements give
stronger evidence for Welford and rule out a shared explanation for GroupNorm.
No production code or collection policy was changed.

### Hardware waiting evidence

Additional targeted NCU captures of the original kernels reproduce Welford
Std at 200.832 us and GroupNorm at 97.472 us. Each capture uses five application
replay passes for diagnostic counters; these counters are not added to the
official single-replay joint profile.

| Per-SMSP/active-warp metric | Welford Std | GroupNorm |
|---|---:|---:|
| Active warps per active cycle | 14.034 | 13.935 |
| Eligible warps per active cycle | 1.435 | 1.098 |
| Long scoreboard wait, % | 26.951 | 32.571 |
| Short scoreboard wait, % | 27.887 | 34.328 |
| CTA barrier wait, % | 19.746 | 10.357 |
| Math-pipe throttle, % | 0.154 | 0.280 |

NCU describes long scoreboard as dependence on L1TEX operations and short
scoreboard as dependence on other MIO operations. The latter is not a unique
attribution to shuffle or shared loads. These are active-warp waiting ratios,
not additive percentages of kernel elapsed time. They support investigating
readiness/completion constraints rather than interpreting residency as ready
execution capacity; they do not independently quantify a missing cost.

### CUDA ablation and corresponding model variants

Independent diagnostic copies use the captured runtime CUDA, rebuilt with
CUDA 12.9, C++20, -O3 and sm_90a. The unchanged copies reproduce original NCU
latencies within 1%. Inputs use the same recorded recipes. Grid, block and
requested dynamic shared memory are unchanged.

- Full: original two CTA-wide AllReduce calls.
- Warp only: replace their AllReduce group size with 32, retaining all threads.
- Local only: replace the AllReduce results with their local inputs, retaining
  the local sums, subsequent arithmetic and source-visible CTA barriers.

Modified kernels intentionally do not compute the original numerical result.
They are timing ablations, not replacement implementations. Register counts
change, but the limiting residency stays 8 CTAs/SM for Welford and 16 for
GroupNorm. Measured global read traffic and L2 request volume remain nearly
unchanged; total DDR traffic varies by less than 0.2%. SM frequencies differ
by less than 1.5%. Removing code can also alter instruction scheduling, so
elapsed-time differences are not standalone instruction-latency constants.

| Case / reduction variant | Hardware NCU us | Stage-model joint us |
|---|---:|---:|
| Welford full | 199.968 | 130.954 |
| Welford warp only | 139.904 | 116.595 |
| Welford local only | 117.088 | 113.264 |
| GroupNorm full | 98.304 | 66.543 |
| GroupNorm warp only | 90.240 | 60.662 |
| GroupNorm local only | 89.792 | 48.513 |

The full stage model is CAL-005's expanded-work, ordered-stage diagnostic,
with zero barrier duration; it is not the production prediction (113.262 us
for Welford and 48.503 us for GroupNorm). Model ablations remove the analogous
shared/warp stages while retaining local accumulation and original external
dependencies. They reuse the original measured clock and traffic overlay.
All ablation NCU captures use one replay. Host-side CUDA-event measurements
made inside the profiled process are not used in this comparison.

For Welford, local-only model error is -3.3%. Restoring cross-thread reduction
adds 82.880 us on hardware but only 17.690 us in the stage model. Of that
hardware increment, the cross-warp portion is 60.064 us and the remaining
warp-reduction portion 22.816 us. This strongly localizes the dominant
discrepancy to the reduction communication/synchronization implementation and
its temporal costs, beyond missing arithmetic count. It does not yet separate
shared-load completion, shuffle completion, barrier issue cost and scheduling
interactions into independently validated parameters.

For GroupNorm, removing all cross-thread reduction saves only 8.512 us and
leaves a 41.279-us model discrepancy. Thus reduction expansion cannot be its
primary explanation. A better numerical fit from adding reduction work alone
could compensate for another missing cost. Its remaining memory/completion
path needs a separate investigation.

A further local-only control removes the two remaining source-visible
`__syncthreads()` calls. Welford falls from 117.088 to 110.336 us, while
GroupNorm changes only from 89.792 to 89.728 us. The GroupNorm residual is
therefore not explained by those two CTA barriers either. This control remains
a diagnostic kernel with altered numerical semantics, not a production fix.

Evidence under external `resident-groups-20261129/`: `hardware-waits/` contains
metric definitions, original-kernel reports, summaries and model calendars;
`hardware-ablation/` contains CUDA copies, compiler logs, launch metadata,
NCU reports, and hardware/model summaries. Reproduction scripts are
`hardware-waits.py`, `hardware-waits-model.py`, `hardware-ablation.py`,
`hardware-ablation-local.py`, `hardware-ablation-no-barrier.py`, and
`hardware-ablation-model.py`.

## CAL-007 Sinusoidal standard trigonometric implementation cost

Investigated 2026-11-29. Status: dominant discrepancy localized with hardware
controls; no production model or backend change.

The catalog case `sinusoidal-explicit-67108864` currently produces a
`[524288, 512]` bfloat16 tensor (512 MiB); its ID predates the enlargement.
The grid is `[8, 8192]`, with 128 threads per CTA. Each CTA performs 32 pow,
2048 angle divisions, 2048 sin, 2048 cos, 4096 output conversions and 8192
output bytes. S5 retains these counts. Whole-grid sin and cos counts are each
134217728; there is no missing branch, iteration, or CTA multiplier.

The current joint prediction is 186.9795 us against the original NCU
567.36 us (-67.04%). It adopts the measured residency limit of 9 and clock,
but skips traffic replacement with `local-memory traffic outside modeled
access set`. The source-visible traffic does not include the standard math
implementation's local accesses; attributing these to the output tensor
would be incorrect.

S7 reads the common scalar names from `_SFU`, and common tile-work closure
binds sin/cos as one SFU issue unit per operation. Standard `sinf/cosf` and
fast intrinsics consequently lack distinct implementation costs here. This
is a semantic cost abstraction gap, not a missing S5 invocation count or
S6 dependency.

Controlled CUDA copies were compiled with CUDA 12.9 for sm_90a and measured
on the same H200 with one NCU application replay each:

| Diagnostic variant | NCU us | CTA residency limit | Local read sectors | Local write sectors |
| --- | ---: | ---: | ---: | ---: |
| Original sinf/cosf | 563.168 | 9 | 14021412 | 32716628 |
| Standard functions, angle multiplied by 0.0001 | 344.704 | 9 | 0 | 0 |
| __sinf/__cosf, original angles | 159.072 | 12 | 0 | 0 |
| Intrinsics, unused shared reservation limiting residency to 9 | 160.032 | 9 | 0 | 0 |

The original-copy measurement reproduces the prior observation within 0.8%.
Small-angle standard functions remove 218.464 us and all dynamic local
traffic without changing the residency limit. Restricting the intrinsic
variant back to 9 resident CTAs barely changes its time, excluding the
residency difference as the dominant explanation. The shared reservation
is a diagnostic control, not a claim of identical cache configuration.

NVIDIA documents argument reduction for standard trigonometric functions:
single-precision arguments below magnitude 105615 use a faster path;
larger arguments can use a slow path with local memory. This case reaches
angles near 524287; approximately 8.88% of angle pairs exceed that threshold.
This fraction is not a latency fraction. The small-angle variant stays below
53. Both standard-function builds report a 32-byte stack frame and zero
register spill loads/stores, so the observed local traffic must not be
described as generic register spilling. Even standard small-angle execution
remains substantially more expensive than the intrinsic control.

Reference: [CUDA C Programming Guide, mathematical functions](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-c-programming-guide/index.html).

These copies change numerical behavior or precision and are not proposed
kernel replacements. The evidence supports recording standard-library
range reduction and local-memory implementation costs as a modeling gap;
it does not justify a fitted sin/cos multiplier or an occupancy adjustment.

Evidence: external `resident-groups-20261129/sinusoidal-diagnosis/` contains
CUDA copies, compiler logs, launch metadata, SASS, NCU reports and
`summary.json`; reproduction scripts are `sinusoidal-diagnosis.py` and
`sinusoidal-cap9.py`. Use NCU `gpu__time_duration.sum`, not the diagnostic
host-loop event timings collected under profiler instrumentation.

## CAL-008 Enlarge short simple-operator outliers before further calibration

Started 2026-11-29 against `117632e`; no model, dependency, or backend changes.
The current 206-case accuracy population has 44 simple-operator/fusion outliers
outside +/-30%, including both prediction directions. Exactly 36 have NCU
duration below 100 us. Enlarge those 36 central fixtures and collect fresh NCU,
model, and joint results; do not reuse observations across changed inputs.

Preserve kernel/device-kernel selection, dtype, tile configuration and reduction
width. Increase independent rows/batches/channels or elementwise element counts.
BatchNorm increases C with N and S unchanged; its reduction length stays N*S.
ALiBi increases heads with sequence length unchanged. RoPE increases tokens
and the required table capacity; position IDs retain their arange recipe, with
an explicit recipe-backed static binding instead of a large YAML value list.
Hadamard increases the number of rows, retaining transform width 1024.

The changes include ABI shapes, contiguous strides, scale/scratch capacities,
and shape-derived scalar bindings. Stable case IDs are labels, not size facts.
BatchNorm inference's YAML aliases were materialized without changing its
configuration, so resizing train cannot silently resize inference parameters.
An object-level comparison verifies exactly 36 changed cases and 170 unchanged.

Initial scale choices aim above 100 us with margin; this is a target requiring
measurement, not a promised linear speed scaling. Any remaining short fixtures
must be listed and reconsidered after the first pass. Input/ABI validation runs
before each measured case. Existing input-binding/runtime tests: 23 passed;
central catalog tests: 10 passed using a dedicated data3 temporary directory.

Evidence: external `simple-large-20261129/` contains `configuration-changes.json`
(complete before/after fixtures and prior timings), `job.json`, per-case `abi/`
checks, and `runs/` reports. Collection uses the public runtime scan entry,
the same H200, five warmups, joint metric profile, event-timeline backend,
and S4 timeout 300 seconds.

### First enlarged scan outcome

All 36 cases were attempted; 34 have complete matched NCU/model/joint results,
each with one NCU replay and measured duration above 100 us. Of these, six are
within +/-30%, two underpredict, and 26 overpredict. No model rule changed.

| Case returning within +/-30% | NCU us | Joint us | Error |
| --- | ---: | ---: | ---: |
| Logical All | 146.208 | 128.722 | -12.0% |
| Logical Any | 144.928 | 128.695 | -11.2% |
| CountNonzero | 141.920 | 128.898 | -9.2% |
| BatchNorm backward | 335.104 | 315.991 | -5.7% |
| BatchNorm train | 371.840 | 361.236 | -2.9% |
| RoPE NonNeoX | 380.384 | 419.044 | +10.2% |

Affine GroupNorm remains -50.8% (376.576 versus 185.424 us), and ReduceProd
remains -42.7% (259.328 versus 148.700 us). Adaptive MaxPool2D changes from
-36.4% to +36.0%; the direction flip cautions against calibrating the old
3.232-us fixture. These scale comparisons do not isolate a single latency
mechanism or prove every remaining reduction rule is correct.

Two expanded configurations failed at CUDA launch, not model analysis:

- AvgPool1D: grid `(4,65536,1)` was rejected with CUDA_ERROR_INVALID_VALUE.
  Retry uses 32768 rows instead of 65536, retaining width 4096 and tile shape.
- MinP: grid `(16384,1,1)` was rejected with
  CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE. Retry retains original batch 64,
  parts 4 and the 256-CTA cooperative grid; vocab increases from 32768 to
  2097152. Unlike the other enlargements, this necessarily increases reduction
  length and streaming rounds; it retains the same kernel and tile settings.

Before these two retries, the original 44 simple outliers have 42 valid paired
results: six within +/-30%, seven under and 29 over. The broader selected
simple-family population has 58 paired results: 22 within, seven under and
29 over; 11 unchanged accurate fixtures remain below 100 us. All 36 remaining
simple outliers have NCU durations above 100 us. This is a deliberately selected
family cohort, not a claim of representative whole-library accuracy.

Merging the 34 new observations with unchanged fixtures gives 204/206 paired
catalog results: 144 within +/-30% (70.6% of measured pairs), 25 under and
35 over. The two failed resized cases are excluded, never replaced with their
old small-fixture measurements. These are mixed fresh/unchanged measurements,
not a newly collected 206-case GPU scan. These first-pass figures are superseded
by the completed retry statistics below.

### Completed targeted measurement and revised accuracy

Both corrected configurations complete all three paths with matched association
and one NCU replay. AvgPool1D is 120.832 us measured versus 154.425 us joint
(+27.8%); MinP is 230.624 versus 201.532 us (-12.6%). Thus all 36 enlarged
fixtures now have fresh paired results, all above 100 us, with no remaining
collection failures. Every successful capture uses one application replay.
The MinP comparison includes the explicitly recorded reduction-length change.

| Population | Paired cases | Within +/-30% | Under -30% | Over +30% |
| --- | ---: | ---: | ---: | ---: |
| Newly enlarged fixtures | 36 | 8 | 2 | 26 |
| Original 44 simple outliers, updated | 44 | 8 | 7 | 29 |
| Selected simple families, including prior accurate controls | 60 | 24 | 7 | 29 |
| Whole catalog, fresh target results plus unchanged evidence | 206 | 146 | 25 | 35 |

Whole-catalog within-band fraction rises from 138/206 (67.0%) to 146/206
(70.9%) through fixture changes alone; it is not a measured modeling improvement
on a fixed workload population. The remaining 36 simple outliers all exceed
100 us. Eleven unchanged, already-accurate simple fixtures remain below 100 us.

Remaining simple underpredictions: Sinusoidal -67.0%, affine GroupNorm -50.8%,
Welford Std/VarMean/Var -43.5%/-42.9%/-42.5%, ReduceProd -42.7%, and FP8 Quant
-41.9%. High-side errors remain in the activation, quantization/dequantization,
normalization, position-encoding, Hadamard and pooling families. Do not infer
a universal reduction-work correction: BatchNorm and logical reductions now
fall within the band without any model change, while InstanceNorm and ArgMax
still overpredict substantially.

`first-attempt-results.json` preserves both failed launches. Final `results.json`
merges the corrected `retry/` results by case identity, and `summary.json`
contains the full paired statistics and remaining outlier list. Unchanged
fixtures retain their prior evidence paths; no old small-fixture observation
is used for any of the 36 enlarged cases.

## CAL-009 Audit activation and quantization overpredictions by work provenance

2026-11-30, based on `117632e` plus the CAL-008 fixtures. Scope: GELU,
GELU-tanh, GELU-and-Mul, Mish, Erf; INT8 dequant per-channel/per-tensor/per-block,
INT8 quant per-block/per-channel, INT4 quant per-group, SmoothQuant and Fused
Add RMSNorm Quant. Controls: Sigmoid, GELU-tanh-and-Mul, INT8 quant per-tensor,
FP8 quant per-block and RMSNorm. These are 18 cases, not a new full-catalog scan.

### Allocation audit and measured limits of the correction

For all 18 cases, compare numeric S5 arithmetic profile totals with S6 frozen
event quantities, weighted by the enclosing Program loops. Then compare scalar
emission counts with those frozen quantities, accounting for the existing
explicit-FMA two-FLOPs/one-operation conversion. All 968 arithmetic profiles
agree across the allocation boundary; no scalar emission discrepancies occur.
This establishes count conservation, not the accuracy of every source cost
rule or the final machine-instruction count. Memory traffic is not included
in the 968-profile arithmetic conservation claim.

One cost-unit mismatch was verified: `__vmaxu2` produces two U16 lane operations
in S5, but its packed identity was lost when S7 selected the generic uint32
`max` cost class. Public Program emission then charged two INT32 issue units.
A CUDA 12.9 sm_90a microkernel compiles this call to one `VIMNMX.U16x2`.

The correction preserves the S5 logical lane count and S6 dependencies. S7
carries `instruction_form=unsigned_max_16x2` into the closed scalar primitive;
the H200 cost adapter assigns 0.5 issue units per logical lane and records
`h200_unsigned_max_16x2_one_instruction/v1`. It retains the existing INT32
throughput assumption; it does not measure or introduce a new packed-instruction
throughput. Other architectures, ordinary scalar max, packed comparisons and
floating-point packed operations retain their existing rules. In particular,
the comparison probe `__vcmpgtu2` produces four instructions, so blanket
division by two for packed calls would be wrong.

| Affected case | NCU us | Before joint us | After joint us |
| --- | ---: | ---: | ---: |
| INT8 Quant per-block | 215.232 | 392.792 | 391.902 |
| FP8 Quant per-block control | 83.648 | 102.097 | 99.912 |

All 18 fresh model/joint analyses complete with matched existing NCU evidence;
16 predictions are unchanged within 1e-6 us. The INT8 change is only -0.23%,
so packed max is not its main overprediction cause. The FP8 control stays
within +/-30%. These are reuse of matching observations, not new GPU captures.
Tests: 108 source-work/assembly/cost/serialization checks and 99 additional
Program/dtype/joint-boundary checks pass. Neither TileSight backend parameters
nor scheduling policy changed.

### Source expression expansion remains a separate issue

Erf emits 2048 outputs per CTA. Its counted FP32 body includes 83968 multiplies,
45056 minima, 45056 maxima, 20480 subtracts and 20480 adds. These are respectively
41, 22, 22, 10 and 10 per output. Repeated polynomial/clamp subexpressions are
present in the captured middle IR and generated CUDA. The audit did not find
them introduced by S6 or S7. Mish similarly has six `exp` occurrences per output
in its expanded expression, despite the compact source algorithm naming one
exponential intermediate. Do not remove these counts through a case multiplier
or claim that the generated CUDA already lacks them. Compiler common-expression
elimination/fusion remains outside the agreed frontend scope.

INT8 dequant per-channel emits 8192 outputs per CTA: 8192 input conversions,
8192 FP32 multiplies and 8192 output conversions. Its 24576 integer multiplies,
54272 integer adds and 1024 integer minima also survive the allocation audit.
Existing vector-invariant integer accounting is already active. These totals
do not justify removing all address work, nor prove all address work executes
as separate machine instructions. This audit has not isolated the dominant
cause for every remaining target, especially INT4 and fused quantization.

### Representative-path discrepancy needs a range-proof design

INT8 quant per-block has a scale guard `num[0] < 2^-60`. S4 cannot resolve the
data-derived scale and applies the agreed `modeled_first` policy, selecting
the special rescaled path. An external counterfactual selecting the other arm
changes scalar work from 89440 to 68704 per CTA: 12544 fewer FP32 multiplies,
4096 fewer minima and 4096 fewer maxima. This is a work-count diagnostic, not
a measured latency improvement; it does not change production branch policy.

Here `amax` is an FP16 value widened to FP32, and scale is `amax * approximately
1/127` when `amax > 0`, otherwise 1. A positive FP16 value is at least 2^-24,
so the positive scale is far above 2^-60. Zero/negative/NaN take the scale=1
arm; positive infinity cannot satisfy the small-scale guard. This suggests a
general type-aware positive-value bound proof, without evaluating input tensors
or simulating the reduction. It is not currently implemented. Such a proof
belongs in the shared value/range-query layer consumed by S4; S5 and S6 should
continue consuming one selected path. It must preserve definition versions,
cast/rounding behavior and exceptional values, and retain `modeled_first` when
the proof is unavailable. Do not hard-code this kernel or reverse the default
branch to fit timings.

Evidence is external under `simple-large-20261129/`: `work-audit/` contains
middle IR, S5/S6 reports, closed tables and `conservation.json`; `packed-audit/`
contains the CUDA probes and SASS; `branch-diagnostic/` contains the expressly
counterfactual work comparison; `packed-regression-r2/summary.json` contains
the 18 before/after pairs. Reanalysis uses the saved original `entry.json`,
not a relocated factory path, so the existing input-association checks remain
enabled and observations are not rewritten.

### INT8 per-channel dequant: private-array and vector-lane indices

The captured middle IR processes 8192 elements per CTA with 256 threads, four
unrolled rounds and eight elements per thread per round. Its 79872 charged
integer operations split as follows:

| Address use | Integer operations per CTA |
| --- | ---: |
| Private `q_local` / `x_local` indexing | 51200 |
| Global input/output indexing | 26624 |
| The additional scale-index add/min | 2048 |

The calculation-loop private read and write each contain `r*8+j`; both `r`
and `j` are explicitly unrolled. Their two multiplies and two adds are each
counted over 8192 elements, totaling 32768. The vector load/store private
indices contribute another 18432. Existing vector-invariant integer accounting
reduces their `r*8` base work but still charges the lane-dependent final adds.

Separately, four vector-address expressions end in `base+j`. The middle IR
represents eight scalar lane offsets, whereas generated CUDA already emits
one `int2` input load or `uint4` output store with no `+j` in the address.
These four final adds contribute 32768 operations; 16384 overlap the private
index category above. This difference is visible before nvcc optimization.

Cost-only diagnostic variants retain input, all memory quantities, dependencies,
residency policy and backend settings. Each selected scalar index event remains
present with zero arithmetic count; no source operation or dependency is deleted.

| Diagnostic | Joint us | Error against 208.736 us NCU |
| --- | ---: | ---: |
| Baseline | 281.597 | +34.9% |
| Omit the four vector-lane final adds | 258.682 | +23.9% |
| Omit private-array index arithmetic | 199.031 | -4.6% |
| Union of both sets | 196.638 | -5.8% |

These variants are not production policy changes. The nonadditive timing
effects reflect the existing resource/timeline model; work-count reductions
must not be linearly converted into latency savings.

An independent CUDA 12.9 sm_90a compilation of the captured CUDA contains four
64-bit global loads and four 128-bit global stores per thread, 32 FMULs and
32 integer-to-float conversions, and no local-memory load/store instructions.
The private arrays are scalarized into registers in this compilation. This
supports private static indexing as a major source of overcharged work in this
case, rather than a missing thread or loop multiplicity correction.

A follow-up rule must distinguish statically located private register elements
and vector lane offsets from runtime address computation. In particular, do
not zero all local-buffer indices: dynamic selection, address escape, actual
local-memory accesses and non-unrolled loops need separate evidence. The likely
boundary is S5's source cost classification/counting, retaining operation IDs,
address expressions and S6 dependencies. The static-private-index policy and
its applicability proof have not yet been implemented.

Evidence: external `dequant-index-diagnostic.py` and `dequant-index-diagnostic/`
contain each changed event, complete joint reports, the unchanged observation
association, compilation log and SASS. No new NCU measurement was required.

### Cross-case structural screen before implementing the private-index rule

A read-only screen of the 18 S5 artifacts finds candidates in nine cases.
It follows address-expression children, requires local storage and index leaves
limited to constants or known-bound unrolled/vectorized axes, and excludes
storages with consumers other than direct buffer load/store/locator operations.
This is a structural screen, not a complete production proof or a timing result.

| Case | Candidate integer work per CTA |
| --- | ---: |
| INT8 dequant per-channel | 51200 |
| INT8 dequant per-tensor | 25600 |
| INT8 dequant per-block | 25600 |
| INT8 quant per-block | 6144 |
| INT8 quant per-channel | 16384 |
| SmoothQuant | 65536 |
| Fused Add RMSNorm Quant | 38400 |
| FP8 quant per-block control | 24576 |
| RMSNorm control | 18432 |

The current invariant-integer policy caps work independent of logical-element
coordinates. It does not classify static private-element location separately
from runtime address arithmetic. Thus this proposed change belongs to shared
cost semantics, not operator-name matching. The activation cases have no
candidates under this conservative screen; this is not a common explanation
for every simple-operator outlier.

Implementation acceptance must separate private static indices from global
vector-address accounting. Implement and test the former first; leave the
latter for a separate change. Keep the original arithmetic formula and explicit
assumption, and invalidate the approximation when a later model changes its
proof inputs. Do not use generated CUDA/SASS as a runtime input to this rule.

After directed checks, compare all 206 v0.1.0 cases against the same-input
baseline, including model and matched NCU/joint predictions. Report new analysis
failures, new timeouts, each changed latency, newly out-of-band cases, and
overpredictions that become underpredictions. Accurate controls must not be
excluded. Existing NCU observations may be reused only with normal association
validation; no fixture enlargement or changed inputs should accompany this
cost-rule regression. Legacy-library frontend/assembly compatibility is also
part of acceptance. Screening evidence: `static-private-index-audit.json`.
Implementation and regression status follow below.

### Static private-index trial implementation

Implemented `static_private_element_index/v1` in the common S5 work layer.
It uses direct private-address expression trees, constants and finite known-bound
UNROLLED/VECTORIZED coordinates. Runtime data/thread/CTA coordinates, ordinary
serial/parallel loops, non-private storage and external pointer consumers do
not qualify. The initial arithmetic expression vocabulary is deliberately
limited; unsupported expressions retain the existing price. There is no kernel
name, fixture shape or CUDA/SASS input in eligibility.

The original work integrand remains recorded, and only the priced integrand
becomes zero. Operations remain quantified with their identity and dependency
information. A changed S6 model formula discards the static proof and prices
the rebuilt formula literally rather than reusing the earlier approximation.
Global vector-address pricing is unchanged in this trial.

220 work/assembly/model tests pass, including new negative cases for runtime
indices, thread coordinates, escaping addresses, shared/global storage and
ordinary loops. All 18 directed public model/joint analyses complete against
unchanged, matched NCU observations. The Program root, pipelines/dependencies,
launch facts, operation identities/actors and memory primitives are identical
to the packed-cost baseline in all 18 cases.

| Affected case | Before joint us | After joint us | After error |
| --- | ---: | ---: | ---: |
| INT8 dequant per-channel | 281.597 | 199.031 | -4.6% |
| INT8 dequant per-tensor | 331.497 | 296.510 | +43.1% |
| INT8 dequant per-block | 374.098 | 339.930 | +61.4% |
| INT8 quant per-block | 391.902 | 365.345 | +69.7% |
| INT8 quant per-channel | 501.338 | 467.733 | +115.3% |
| SmoothQuant | 152.955 | 118.280 | +7.9% |
| Fused Add RMSNorm Quant | 378.037 | 325.083 | +43.2% |
| FP8 quant per-block control | 99.912 | 93.356 | +11.6% |
| RMSNorm control | 79.577 | 73.740 | +8.7% |

The other nine predictions are unchanged. Two target outliers enter +/-30%;
no directed case newly leaves that band. This is evidence of a shared pricing
issue but does not solve the remaining quantization errors.

Full regression has been launched: all 206 new-library model/joint cases with
fixed original entries and saved observations, plus paired legacy S1-S7
analysis before/after the change. Existing legacy deferrals remain explicitly
listed; no new-library case is deferred. Completion and error-regression
acceptance are pending. Evidence: `static-index-directed/`,
`static-index-full/`, `static-index-legacy/` and
`static-index-regression-job.json` under the same external run directory.


### Static private-index full regression result (2026-11-30)

All 206 v0.1.0 model/joint runs completed with matched saved NCU observations;
no new analysis failures or timeouts occurred. NCU was reused, not recollected.
The joint error distribution changed from 146 within +/-30%, 25 below -30%,
35 above +30% to 147 / 26 / 33. Twenty predictions changed. Per-channel dequant
and SmoothQuant entered the acceptance band.

One accuracy regression crossed the threshold: CausalConv1D Update changed
from 5.672 us (+23.1%) to 2.876 us (-37.6%), against 4.608 us measured.
BatchNorm inference also worsened, from -2.3% to -22.0%, staying inside the
band (10.400 us measured). Small measurements do not justify discarding these
regressions: inspect applied work and scale sensitivity before full acceptance.
No case-specific exception was introduced.

Legacy paired S1-S7 regression completed 268 scheduled cases: 246 completed
on both versions, 21 failed on both, and one retained requirements on both.
Status, middle digest, requirements and recorded contract diagnostics matched.
Two raw failure messages differ in temporary compiler paths; both fail at entry
with the same system nvcc c++20 incompatibility. Blocked cases do not establish
downstream compatibility. Five existing deferred cases remain excluded.

Evidence: external static-index-final-summary.json, static-index-full/ and
static-index-legacy/. The change remains uncommitted pending review of the
accuracy regression.


### CausalConv1D Update scale check (2026-11-30)

Reproduced both small-case predictions from frozen before/after sources. All
19 changed operations are static private index arithmetic: local st/wraw
indices depending only on finite unrolled/vectorized coordinates. The S5
integer work per CTA changes from 60,544 to 22,400. Program structure,
dependencies, actors, memory primitives, floating work and launch facts are
unchanged within each before/after pair; only scalar counts change.

At the user's direction, enlarged batch from 256 to 32,768, keeping dim=2048,
width=4, vec=8 and 128 threads. Resized x/y and conv_state input recipes;
weights and bias remain unchanged. No catalog fixture or production policy
was changed. Collected a fresh matched NCU observation (one replay).

| Batch | NCU us | Before joint us | After joint us | Before error | After error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 4.608 | 5.672 | 2.876 | +23.1% | -37.6% |
| 32768 | 308.416 | 377.915 | 290.560 | +22.5% | -5.8% |

The larger case does not reproduce the threshold regression; it improves.
The small-case underprediction remains recorded. This experiment does not
establish its precise remaining timing cause, nor justify restoring static
index cost as a compensating term. Evidence: external
causal-update-static-audit/ and causal-update-b32768/comparison-summary.json.


The user accepted the large CausalConv1D Update fixture on 2026-11-30.
The central catalog now fixes batch=32768, x/y=[32768,2048] and
conv_state=[201326592], with unchanged kernel/tile settings and input recipes.
The earlier small fixture remains historical evidence rather than the active
calibration case. Substituting this measured result into the completed 206-case
regression yields 148 within +/-30%, 25 below -30%, and 33 above +30%; this is
the full regression plus the targeted replacement, not a second full scan.


### Remaining INT8 dequant errors: shared address experiments (2026-11-30)

Audited per-tensor and per-block cases after e458b82. Both process 8192 elements
per CTA: 8192 input bytes, 16384 output bytes, 8192 floating subtracts and 8192
floating multiplies. Their output uses shared memory followed by a real TMA
store, unlike per-channel's register-to-global output. TMA selection agrees
with captured CUDA; no duplicate arithmetic binding was found.

The shared output index is r*2048 + tx*8 + j under unroll(4), unroll(8).
Current S5 prices four integer operations per element (32768 per CTA).
The existing invariant-integer policy recognizes parallel/vectorized logical
domains, not these unrolled loops. Thus r*2048 and tx*8 are repeatedly priced.
An independent CUDA 12.9 sm_90a compilation of the captured source emits eight
STS.64 instructions per thread using one base plus immediate offsets. This is
diagnostic compiler evidence, not a new CUDA/SASS dependency for the analyzer.

| Isolated diagnostic | Per-tensor joint us | Per-block joint us |
| --- | ---: | ---: |
| Current model | 296.510 | 339.930 |
| Omit shared address arithmetic (lower-bound test only) | 227.438 | 271.896 |
| Reuse only unroll-invariant address subexpressions | 249.936 | 294.353 |
| Runtime shared base once; fixed offsets assumed folded | 228.123 | 272.372 |
| Omit integer extension | 278.762 | 322.745 |
| Omit conversion integer add and float subtract | 268.110 | 312.206 |
| Omit final float16 cast | 285.833 | 329.491 |
| Omit all conversion operations | 240.357 | 284.348 |
| Zero shared write service, preserve traffic | 296.331 | 339.663 |
| Zero TMA write service, preserve traffic | 191.158 | 213.073 |
| NCU | 207.136 | 210.656 |

The last two tests use a process-local GenericOracle cost wrapper, retaining
traffic facts while zeroing selected service/latency. They are attribution
experiments, not backend changes or proposed models. TMA write cost is dominated
by real DDR payload service; its sensitivity does not justify deleting it.
Scalar experiments preserve the Program dependencies, memory quantities,
launch, residency overlay and matched NCU inputs. Timing changes are not additive.

The base-plus-fixed-offset trial retains one runtime base operation per thread
(256 per CTA), giving +10.1% / +29.3% errors. This is evidence for a generic
address-materialization cost policy, not permission to zero shared addresses.
A production design must distinguish constant-offset folding from reuse of
runtime subexpressions, constrain the participating unrolled axes and access
semantics, retain source formulas and invalidate stale S6 proofs. It must not
match case names, merge unrelated source operations, change numeric work or
read compiler output at analysis time. No production implementation in this step.

External evidence: dequant-stage-diagnostic/summary.json and sibling
memory/unroll/affine diagnostic directories. All reported variants matched the
same existing measurements. Captured source hashes were checked against the
measurement receipts; diagnostic cubins are recompilations, not asserted to be
the exact binaries sampled by NCU.

### Cross-family cost audit and implementation boundaries (2026-11-30)

Status: read-only audit; no new pricing, branch-selection or scheduling policy
has been implemented. The shared-address proposal above is paused pending this
cross-family review. A large error is a symptom, not eligibility for a rule.

Audited 30 fixed, existing fixtures against the e458b82 code snapshot: the 18
activation/quantization targets and controls above, plus Hadamard, both
InstanceNorm variants, ArgMax, ALiBi, Sinusoidal, Welford Std, ReduceProd,
GroupNorm, RoPE position IDs, Fused QK Norm RoPE and FP8 Quant. This run collected
S5 snapshots, not new NCU observations or a new full latency regression. Some
accurate controls remain below 100 us; their purpose is to detect unintended
policy reach, not to calibrate a hardware cost.

All 30 snapshots completed and their source digests match the saved joint
Program identities. For 1,480 source operations with one arithmetic quantity
and a scalar Program output, S5 totals equal the composed S7 totals after
including enclosing loop multiplicities and semantic FLOPs per instruction.
An initial comparison without that FLOP conversion produced 11 apparent
mismatches; all disappear with the correct units. This check excludes memory,
collective, GEMM and omitted/dependency-only operations. It establishes transfer
conservation within that scope, not accuracy of the original quantity or cost.

#### Evidence matrix

| Mechanism | Cases / controls | Evidence and remaining question | Owner |
| --- | --- | --- | --- |
| Finite guarded integration | InstanceNorm affine and non-affine | The retained local tree guard is `c < (8 >> (st+1))`, st=0..2, c=0..3. Each of two addition sites has 1,536 S5 FLOPs instead of 896 (128 threads times 7). Composed Program repeats 128 FLOPs over 3x4 rounds, preserving the wrong total. A standalone integrator reproduces the discrepancy. | S5 formula integration; inspect S6 model consumption after correction |
| Direct shared-address materialization | INT8 dequant per-tensor/per-block; Hadamard as a different access pattern | The first two have isolated pricing experiments above. Hadamard has 33,024 charged direct shared-index integer operations per CTA, but also MMA and bitwise row transforms. Presence in an index tree does not prove folding or reuse. | S5 explicit cost policy, only after eligibility proof |
| Static private indices versus real integer data | INT4 quant, ArgMax, activation controls | INT4 has 60,352 integer operations per CTA; only 8,704 are within direct local index trees. Its shifts/masks also unpack and pack actual numerical data. ArgMax similarly has 97,232 integer operations, only 17,408 within direct local index trees. Do not zero integer work by dtype or operator family. | S5 use-aware classification; retain numeric semantics |
| Packed arithmetic units | INT4 min2/max2, INT8/FP8 packed operations | INT4 S5 explicitly records float16x2, packed mode and two lanes; S7 retains min2/max2 and float16x2. Unit transfer is intact. Next evidence needed is the adapter's hardware issue cost, not another operation-node redesign. Existing unsigned packed-max correction must not spread to all packed calls. | Cost adapter, consuming explicit instruction identity |
| Numerical invariance | ALiBi; Sigmoid and GELU-tanh-and-Mul controls | ALiBi's exp2 input depends on CTA, not either tile-element axis; S5 charges 2,048 exp2 evaluations per CTA. Current integer-only materialization deliberately does not apply. This is a possible separate approximation, not proof that all invariant floating expressions are compile-time constants. | S5 only if a new numerical reuse policy is justified |
| Model-selected numerical branches | INT8 quant block/channel, INT4, ArgMax; INT8 quant tensor, FP8 block and SmoothQuant controls | Eight audited cases use modeled_first, including accurate controls. INT8's tiny-scale arm has existing counterfactual evidence. INT4 selects the equal-extrema scale arm. Neither justifies changing the default globally; prove ranges before S4 selection, otherwise retain the declared model. | Common range query -> S4; S5/S6 consume that choice |
| High-level collective expansion | Welford, GroupNorm | Existing work and ablation evidence in CAL-005/006 distinguishes missing implementation work from residual communication/readiness timing. Their dominant remaining causes differ. | S5 implementation work and, separately, timing backend |
| Explicit lowered reduction | ReduceProd, ArgMax, InstanceNorm | Shuffle/local/shared operations already exist. Do not add a high-level reduction template over those operations. ReduceProd's previously checked work is not missing the same expansion as Welford. | Check existing quantities and timing separately |
| Standard mathematical calls | Sinusoidal | Standard sin/cos and fast intrinsics are not interchangeable cost identities; prior hardware diagnostics support an implementation-cost gap. Keep this separate from workload cardinality. | S7 cost mapping / backend capability, not extra source FLOPs |
| Compiler CSE/fusion | Erf, GELU family, Mish | Repeated arithmetic exists in the captured middle IR and CUDA. Conservation does not make it final machine work. NVCC CSE/fusion remains outside this workstream as agreed. | Deferred; no case multiplier or implicit CSE |

Direct-index counts above are structural screening quantities obtained by
following address expression children and matching operation result IDs.
They neither trace arbitrary pointer-producing calls nor prove an expression
is address-only, invariant, or removable. Categories can overlap. In particular,
Sigmoid still has 12,288 direct local-index integer operations per CTA while
its saved prediction is within 30%; a blanket local/shared-index discount is
not supported. Accurate INT8 tensor quant and SmoothQuant also contain modeled
branches. These are required negative/control samples for the proposed rules.

#### Integration witness

For `128 * sum(st=0..2, c=0..3, c < bound(st))`, independently enumerated
Python counts were compared with the production frozen-formula integrator:

| Bound | Expected | Integrator | Outer coordinate specialized first |
| --- | ---: | ---: | --- |
| `8 >> (st+1)` | 896 | 1536 | inner counts 4, 2, 1, all correct |
| `4-st` | 1152 | 1152 | 4, 3, 2 |
| `8//(st+2)` | 1024 | 1024 | 4, 2, 2 |
| `2` | 768 | 768 | 2, 2, 2 |
| `(st & 1)+1` | 512 | unresolved | also unresolved; separate unsupported folding case |

The shift discrepancy arises while simplifying the clipped symbolic upper
bound produced by `Integrator.restrict`: the installed TVM analyzer reduces
that expression to 4 before st is bound. The original S5 activation expression
is retained correctly. This is not evidence that S4 dropped the guard, nor a
reason to select a different branch. A fix must preserve the dependency of an
inner bound on its outer coordinate, retain closed sums for independent axes,
and specialize only the necessary finite formula coordinates when a safe
symbolic reduction cannot be established. No kernel-state simulation or loop
body expansion is needed. The exact downstream latency effect is not measured
yet; the count discrepancy alone cannot explain the whole InstanceNorm error.

#### Unified implementation sequence

1. **Correct arithmetic facts before introducing pricing assumptions.** Address
   the integrator witness using ordinary formula/domain inputs. Check exact
   counts, partial sums, means and retained outer symbols. Keep affine, constant,
   floor and unsupported bitwise controls. Then re-run both InstanceNorms and
   inspect the S6 model quantities and composed Program, not just latency.
2. **Specify one execution-granularity policy table.** Separate static private
   placement, runtime address-base reuse, fixed-offset encoding and numerical
   computation. Eligibility reads operation semantics/effects, expression uses,
   storage scope, axis kind/bounds, participants and the frozen active-domain
   formula. Only proved eligible uses get a different priced formula; source
   quantity, source formula and assumption evidence remain available. A finite
   unrolled loop is not automatically an invariant computation. Shared/global
   accesses and numerical packing must not inherit private-index rules.
3. **Close semantic cost mappings independently.** Use quantity unit, dtype,
   lane count, arithmetic mode and instruction identity for packed operations;
   use explicit implementation identity for standard versus intrinsic math.
   High-level collective expansion must not also charge an already lowered
   shuffle/shared implementation. Do not use measured latency to select rules.
4. **Retain pass authority.** S4 chooses the modeled path. S5 owns source work
   and declared pricing policies. S6 may produce its own execution model and
   rebind quantities from that model; it must not replay old source branch
   decisions to recover desired costs. S7 translates the resulting units and
   identities; it does not infer invariance or re-integrate conditions. Backend
   scheduling/resource timing experiments remain a separate workstream.
5. **Validate mechanism cohorts, then regress.** Exact count witnesses first;
   more than one eligible access/operation shape and negative cases next;
   then fixed large-fixture model/joint comparisons with matched NCU. Include
   accurate Sigmoid, GELU-tanh-and-Mul, RMSNorm, SmoothQuant, INT8 tensor quant
   and FP8 block controls. Finally scan all 206 new-library cases and the
   applicable legacy contract suite. Record both failures and movements into
   or out of the +/-30% band. Do not accept an apparent improvement caused by
   lost work, changed dependencies or a smaller fixture.

Existing operation/context/work-profile fields cover the immediate work above:
there is no demonstrated need for a new common operation class or a broad pass
interface refactor. Add a field only if the cohort audit establishes that a
consumer needs a semantic fact currently lost across its boundary. Numerical
invariant reuse and standard-library implementation costs remain design items;
the audit does not approve either as an automatic general discount.

Reproduction evidence is external under
`/data3/ang.gao/tilesight-runs/simple-large-20261129/`:
`cross-family-cost-audit/` (30 S5 snapshots, middle IR and fixture references),
`inventory.json`, `scalar-conservation.json` and `integration-witnesses.json`
inside that directory, and sibling `cross-family-inventory.py`,
`cross-family-conservation.py`, `cross-family-integration-witness.py`.
The inventory and comparison scripts do not mutate the production source.

### Cross-family address-cost experiment (2026-11-30)

This experiment was diagnostic only; production at the time was 7196886. The intervening
symbolic-shift integration experiment was withdrawn at the user's request:
its small latency improvement did not address the principal calibration error.
Its external evidence remains available, but its code and tests are not active.

Ran 16 fixed fixtures with four cost-only variants, using the original entries
and matched saved NCU observations. Every baseline prediction reproduced the
saved result. All 64 variants completed. For every changed Program, assertions
check unchanged input identity, root, pipeline/dependency records, launch,
operation IDs/actors, memory primitives and all scalar attributes other than
count. The experiments preserve the S5 source facts; they change only the
diagnostic Program counts used to test a hypothesis. No variant is a production
S7 work-repricing policy.

Candidate admission follows expression result/reference edges from known direct
shared/global indices, not kernel names or source-path suffixes. It excludes
non-address uses, unknown/data-producing expressions and scalar quantities other
than integer address work. Reuse considers finite UNROLLED/VECTORIZED axes only,
requires expression and activation independence of the removed axes, and avoids
reapplying existing vector-axis materialization. The fixed-offset variant is an
additional explicit assumption for single-index direct shared accesses: separate
runtime base and static offset, retaining base work while folding the offset
arithmetic. Its experimental displacement limit is signed 16-bit bytes. This
limit is an admission assumption, not proof of compiler instruction selection.

The first prototype incorrectly required the entire index to be affine before
allowing even invariant-subexpression reuse. It was superseded. The completed
v2 separates pure integer invariance (including division/modulo and bit operations)
from affine offset decomposition. Runtime-only pure subexpressions can remain
opaque bases; finite-axis products with runtime values are not admitted for
offset folding. S5 totals match the composed Program counts for every selected
candidate; none required skipping due to a changed S6 quantity model.

| Case | NCU us | Baseline joint us | Shared reuse only | Global reuse only | Shared reuse + fixed offset | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8 dequant per-tensor | 207.14 | 296.51 | 249.94 | 296.51 | 228.12 | 228.12 |
| INT8 dequant per-block | 210.66 | 339.93 | 289.94 | 339.12 | 259.15 | 258.35 |
| Hadamard | 248.90 | 1034.71 | 898.75 | 1034.71 | 880.67 | 880.67 |
| INT4 quant per-group | 328.93 | 1064.36 | 1064.36 | 1061.12 | 1064.36 | 1061.12 |
| INT8 quant per-block | 215.23 | 365.35 | 365.35 | 354.17 | 365.35 | 354.17 |
| INT8 quant per-channel | 217.22 | 467.73 | 467.73 | 466.04 | 467.73 | 466.04 |
| Fused Add RMSNorm Quant | 227.01 | 325.08 | 325.08 | 324.90 | 325.08 | 324.90 |
| Fused QK Norm RoPE | 203.26 | 315.24 | 315.24 | 315.24 | 315.24 | 315.24 |
| RoPE position IDs | 168.51 | 314.61 | 314.61 | 314.61 | 314.61 | 314.61 |
| INT8 dequant per-channel control | 208.74 | 199.03 | 199.03 | 195.46 | 199.03 | 195.46 |
| INT8 quant per-tensor control | 111.39 | 110.08 | 109.73 | 100.30 | 109.73 | 99.98 |
| SmoothQuant control | 109.66 | 118.28 | 118.28 | 116.71 | 118.28 | 116.71 |
| FP8 quant per-block control | 83.65 | 93.36 | 93.36 | 85.71 | 93.36 | 85.71 |
| Sigmoid control | 66.94 | 79.71 | 79.71 | 79.71 | 79.71 | 79.71 |
| GELU-tanh-and-Mul control | 101.76 | 109.61 | 109.61 | 109.61 | 109.61 | 109.61 |
| RMSNorm control | 67.84 | 73.74 | 73.74 | 73.52 | 73.74 | 73.52 |

Within +/-30%: baseline 7/16; shared reuse 8/16; global reuse 7/16; shared
reuse plus fixed offsets 9/16; combined 9/16. Neither combined nor shared-only
variants move an accurate control outside the band. This does not mean accuracy
never worsens: combined INT8 tensor quant changes from -1.2% to -10.2%, and
per-channel dequant from -4.6% to -6.4%. Three controls remain below 100 us and
are not used to tune hardware prices. Unchanged controls with no admitted
candidate test recognition boundaries, not the accuracy of a changed price.

The generic per-block experiment additionally recognizes the scale read index
`s_shared[r*16 + tx//16]`, whereas the earlier hand-selected diagnostic changed
only the output shared-store index. This explains why the new shared-offset
result is 259.15 us rather than the earlier 272.37 us. The raw result IDs and
per-operation factors are recorded in candidates.json and result.json.

Interpretation and next boundary:

- Shared address materialization has useful multi-case evidence: both dequant
  errors enter the band (+10.1% and +23.0% with shared-only changes), and Hadamard
  drops 14.9%. Hadamard still overpredicts by 253.8%; this is a contributor, not
  a complete explanation of that kernel.
- Global reuse has weak benefit on the major target outliers and increases
  underprediction on two controls. Keep it separate from the shared proposal;
  do not select a different variant per case to optimize the reported errors.
- INT4, INT8 quant and fused quantization are mostly unaffected. Their remaining
  error must not be attributed to the same address mechanism without new evidence.
- Any production implementation belongs in the existing S5 cost-policy layer,
  retaining source work, identity, execution conditions and explicit assumptions.
  S6's changed model must recompute eligibility from its own facts or invalidate
  the proof. S7 remains a translator. No common operation schema change is needed.
- Before promotion, validate base/offset admission with negative cases for
  nonlinear finite offsets, narrowing/wrapping casts, data-loaded addresses,
  mixed numerical/address use, dependent activation and out-of-range offsets.
  Bounds must cover every folded subexpression, including constants hidden in
  opaque runtime bases; the completed cohort contains no runtime-only subtree
  incorrectly classified as a folded add, but that alone is not a general proof.
  Actual immediate encoding and layout constraints remain explicit modeling
  assumptions to review. Then run the full new/legacy regressions without fixture
  or NCU changes. No production promotion or full regression in this experiment.

Evidence: external address-cohort-v2/ (manifest, script SHA256, 16 candidate
inventories, four variant results per case and summary.json), with the sibling
address_cohort_v2.py. The superseded initial prototype remains in address-cohort/
with its termination reason; it is not included in the 16-case statistics.

### Shared-address S5 implementation and regression (2026-11-30)

The implementation follows the shared-only experiment. Global addresses retain
their existing pricing. `frontend/work/shared_indices.py` uses expression/result
identities, direct shared access facts and finite UNROLLED/VECTORIZED domains;
there is no kernel-name matching or CUDA/SASS inspection. It changes integer
address cost only, preserving execution domains, source quantities, memory work
and dependency identities. S7 continues to translate the S5/S6 quantity model.

Two cost approximations share one explicit `shared_address_materialization/v1`
certificate: reuse pure expressions independent of the finite axis, and fold
bounded affine offsets for direct single-index shared loads/stores. The latter
assumes a signed 16-bit byte displacement is representable; it does not assert
that nvcc emits a particular instruction. Bounds cover intermediate expressions
and constants within runtime bases, not just the final index. Nonlinear finite
offsets, data-dependent indices and narrowing/signedness-changing casts cannot
borrow this proof. Activation must be independent of the axes being removed;
existing vector-axis reuse is never applied twice. Mixed numerical/address uses
retain their literal cost. A separate call using the same storage is not a use
of the index expression and does not invalidate its proof.

S5 records both the source integrand and priced integrand, per-use evidence and
the explicit cost assumption. A changed S6 model discards the shared-address
certificate and keeps its rebuilt formula; it does not import a previous
scenario's factor. Existing independent materialization policies keep their own
reprojection behavior. Launch-average profiles currently retain literal shared
address pricing under the existing policies rather than adding a shared-address
approximation based on a representative-CTA proof.

The production path reproduces the directed shared-only predictions: per-tensor
INT8 dequant 228.12 us, per-block dequant 259.15 us, Hadamard 880.67 us. All 16
directed cases complete with unchanged input identity, root, pipeline/dependency
records, launch, memory primitives and scalar metadata other than counts. The
frontend test suite passes 1,191 tests (11 skipped, 2 expected failures); one
temporary-directory setup error passes on rerun with a fresh explicit directory.

Full new/legacy regression evidence is recorded externally in shared-index-full/
and shared-index-legacy/, against the frozen static-index baseline and the same
saved NCU observations. The first integration attempt is retained separately as
superseded r1 evidence: it incorrectly applied a storage-wide escape restriction
to a pure-expression cost proof. It is not included in final acceptance results.

Final regression:

- New TileOps: 206/206 pure-model and joint analyses complete on event_timeline,
  including both persistent fixtures. All NCU associations match. Source,
  structure, launch, memory primitives and dependency multisets are unchanged;
  dependency list ordering is not treated as a semantic change. Operation
  changes are restricted to nonnegative integer scalar counts and never increase
  those counts. No new +/-30% accuracy-band failures occur.
- Against the frozen 206-entry scan, within-band predictions increase 147 to
  150. Replacing its obsolete small CausalConv Update entry with the already
  committed batch-32768 fixture gives the current catalog comparison: **148 to
  151 within band, 33 to 30 overpredictions, 25 underpredictions unchanged**.
  The supplemental large fixture remains exactly 290.56 us versus NCU 308.42 us.
- 189 predictions are unchanged; 10 improve in absolute relative error and 7
  worsen. The largest worsening is TopK Select: 10.315 to 9.803 us against NCU
  12.032 us, error -14.27% to -18.53% (4.26 percentage points). It remains within
  band, but fails a stricter diagnostic screen of at most one percentage point
  worsening. The change affects four shared-address arithmetic operations, not
  the selection computation or memory work: `s*8192 + u*1024 + tx` has a finite
  unrolled `u` offset while the runtime base remains priced. The other six worsen by at most
  0.844 percentage points. Thus acceptance means no new failures/band crossings,
  not monotonic improvement for every fixture; this small TopK timing is retained
  as an explicit calibration limitation rather than given a case-specific rule.
- Legacy: 268 paired frontend/Region checks reproduce the baseline's 246
  completions, 21 failures and one requirement result. No new diagnostics,
  failure types, structure, dependencies or memory-work differences. Three cases
  have permitted integer-address count changes. The five existing full-scan
  deferrals remain listed in the external manifest; they are not counted as
  passes.

No NCU remeasurement or fixture tuning was used to obtain these comparisons.
The remote runtime source was checked against all 487 local source files by
normalized-content SHA256. `acceptance-summary.json`, the current-fixture
supplement, manifests and per-case deltas remain outside the repository.

### Static private indices through non-capturing calls (2026-12-01)

The packed-float pricing and tiny-scale branch counterfactuals were not adopted.
They do not explain the dominant quantization errors. A subsequent observation
of unchanged resident-group timings places INT4's ideal CUDA resource service
at about 863 us versus 329 us measured; scheduling alone cannot eliminate that
gap under the current work and throughput model.

The private-index rule had a separate coverage defect: it treated every local
address operand outside a direct buffer operation as an escape. Both
`address_of` and a registered `load16` therefore disqualified the entire buffer,
including constant/unrolled expressions such as `word * 4 + pair`.

S1 now describes argument-specific pointer uses. The four registered synchronous
16-byte streaming load/store helpers borrow their pointers until return, as
verified in the pinned helper headers; `address_of` derives an address. Absence
of this fact remains unknown. S5 follows expression-use identities before
admitting a derived address. This check includes unknown consumers and stored
pointer values, which need not have resolved `operand.address` facts. Structural
aliases and asynchronous uses are not admitted by this bounded proof. MMA and
arbitrary extern calls receive no new exemption.

Only the eligibility of the existing static-private-index cost approximation
changes. Its finite UNROLLED/VECTORIZED coordinate requirements, source work,
operation identities and S6 proof invalidation remain intact. Transfer bytes,
dependencies, participants and public Program assembly are unchanged.

Directed public model/joint validation covers 16 fixtures, with matched existing
NCU observations. Eight predictions improve and eight are unchanged; all
dependency multisets, memory primitives, launch facts and operation identities
match the committed baseline. Selected joint results, in us:

| Case | Before | After | NCU | After error |
| --- | ---: | ---: | ---: | ---: |
| INT8 quant channel | 467.733 | 365.541 | 217.216 | +68.3% |
| Fused Add RMSNorm quant | 325.083 | 279.551 | 227.008 | +23.1% |
| InstanceNorm affine | 486.329 | 376.082 | 258.208 | +45.7% |
| InstanceNorm non-affine | 515.054 | 408.902 | 259.104 | +57.8% |
| ArgMax | 638.333 | 567.670 | 253.280 | +124.1% |
| INT4 quant | 1064.358 | 992.841 | 328.928 | +201.8% |

The frontend suite has 1,201 passing tests, 11 skips and two expected failures,
including the added pointer-use tests and targeted reruns. Three initial S4
worker failures were caused by a missing subprocess PYTHONPATH; all pass with
the source path supplied. The current CausalConv Update supplement passes with
unchanged work and latency. The 206-fixture regression completes with all model
and joint results available, using matched existing NCU observations. All paired
structure, launch, dependency and memory-work checks pass. With the current
CausalConv Update supplement replacing the obsolete small fixture, within-30%
results increase from 151 to 152; overpredictions decrease from 30 to 29 and
underpredictions remain 25. Nine predictions improve, 188 are unchanged and nine
worsen. Eight comparison/logical cases worsen by at most 0.323 percentage points
and remain within 3.51% error. TopK Mask worsens from -70.16% to -71.93%; its
existing large underprediction remains unresolved. No previously within-band
case leaves the band. Acceptance does not imply monotonic numerical improvement.
Evidence lives outside the repository in `borrowed-private-acceptance` and
`borrowed-private-full`. This change does not resolve the remaining dominant
INT4 or ArgMax error.

### Optional NVCC inference implementation (2026-12-02)

The frontend now exposes `infer_nvcc=True` (CLI `--no-infer-nvcc` disables it).
The implementation is a separate cost pass after sealed S6 facts and before S7.
See [Compiler cost inference](compiler-cost-inference.md) for admission rules,
model authority, evidence scope, and limitations. This first rule set uses no
operator-name filters or fitted timing factors.

Directed validation used the accepted `70235c9` source plus this feature,
excluding the pending compiled-CTA and pool-cost experiments. Existing matched
NCU observations were reused; no GPU timing or compilation options changed.
Disabling inference reproduced all eight accepted joint estimates (relative
comparison tolerance `1e-8`). Both modes completed for every directed case.

| Case | NCU, us | Disabled, us | Enabled, us | Enabled error |
| --- | ---: | ---: | ---: | ---: |
| Erf | 277.120 | 1291.785 | 301.530 | +8.8% |
| Mish | 297.056 | 571.365 | 257.210 | -13.4% |
| GELU | 278.848 | 688.457 | 295.200 | +5.9% |
| GELU-tanh | 303.168 | 407.279 | 258.450 | -14.7% |
| GELU-and-Mul | 102.848 | 215.416 | 132.750 | +29.1% |
| GELU-tanh-and-Mul | 101.760 | 109.611 | 109.611 | +7.7% |
| Sigmoid | 66.944 | 79.707 | 72.060 | +7.6% |
| ArgMax | 253.280 | 567.670 | 497.710 | +96.5% |

Seven of eight are within 30%; ArgMax still has a large unexplained error.
These are generic-rule results, not the earlier manually applied per-case
compiler-count sensitivity experiment. The source graph is retained, so these
results do not establish compiler instruction placement or scheduling accuracy.
Sigmoid remains a small timing control rather than a calibration target.

Checks confirmed identical root regions, pipeline dependencies, launch facts,
operation identities, and non-scalar primitive costs between modes. Inference
itself took 1.2?6.9 ms on this cohort (sealing time is recorded in S6). The focused
and S6 regression sets passed 400 tests with four environment-dependent skips.
The first focused run's three temporary-directory setup errors were resolved by
using an explicit data3 temporary directory, after which the suite passed.

The enabled 206-case new-library regression is recorded separately under
`nvcc-infer-full-v2-20261202`; its coverage and accuracy must be reviewed before
claiming catalog-wide improvement.

### Boolean-storage scale controls with NVCC inference (2026-12-02)

The eleven binary boolean-storage fixtures that regressed in the preceding scan
are now centrally configured for 268,435,456 uint8 elements per input, up from
1,048,576 (256x). Input recipes, kernel selection, 128 threads and 16 elements
per thread are unchanged. Existing case IDs retain their historical size suffix;
the catalog's shapes and factory arguments specify the actual workload. The two
inputs and one output total 768 MiB per large fixture.

Both sizes were measured on the same JP H200, followed by joint prediction with
inference disabled and enabled using the same captured input and observation.
This run used CUDA 13.3 and NCU 2026.2.1; it is a same-host scale control, not a
replacement measurement of the entire prior CUDA 12.9 catalog. No GPU clocks
were changed. All 22 captures completed with one NCU replay, all 44 joint results
completed with matched input association, and all table comparisons preserved
root regions, dependencies, launch, operation identities and non-scalar costs.
The source was accepted `70235c9` plus NVCC inference v2, excluding the unaccepted
compiled-CTA and pool-cost experiments.

| Large fixture | NCU, us | Inference off, us | Inference on, us | On error |
| --- | ---: | ---: | ---: | ---: |
| BitwiseAnd | 186.912 | 196.436 | 196.436 | +5.10% |
| BitwiseOr | 185.696 | 196.446 | 196.446 | +5.79% |
| BitwiseXor | 186.816 | 196.446 | 196.446 | +5.15% |
| Eq | 185.888 | 196.414 | 196.414 | +5.66% |
| Ge | 186.400 | 196.398 | 196.398 | +5.36% |
| Gt | 187.072 | 196.514 | 196.514 | +5.05% |
| Le | 187.040 | 219.227 | 196.417 | +5.01% |
| Lt | 185.248 | 219.184 | 196.412 | +6.03% |
| Ne | 187.296 | 196.551 | 196.551 | +4.94% |
| LogicalAnd | 187.136 | 196.480 | 196.480 | +4.99% |
| LogicalOr | 186.720 | 196.383 | 196.383 | +5.18% |

All eleven large fixtures are within 30% in both modes. Mean absolute error
decreases from 7.52% to 5.30%; Le and Lt improve, while the other nine estimates
are unchanged. Each fixture still hits six same-statement CSE index nodes: equal
latency does not mean inference failed to activate. No boolean operation cost,
memory volume or dependency was removed by these hits.

The small controls measure 2.656-2.816 us. They reproduce the accuracy regression:
mean absolute error increases from 4.67% to 47.49%, and within-30% coverage falls
from 11/11 to 0/11. Large-scale success does not resolve short-kernel latency
modeling or prove every inference rule matches the emitted machine instructions.
Keep this distinction when interpreting the earlier catalog-wide regression.

The two existing large regressions were audited separately using their prior
matched observations. GroupNorm affine hits ten CSE nodes (two FP32 subtractions
and eight integer index nodes) plus one FP32 mul/add contraction; prediction
falls from 185.424 to 150.866 us versus 376.576 us measured. Engram hits only two
FP32 mul/add contractions, falling from 51.999 to 45.967 us versus 105.664 us
measured. Their low estimates predate inference and are not explained by the
short boolean fixtures. These are rule-hit audits, not fresh SASS validation;
both prior observations also retain the existing generated-CUDA-differs notice.

External evidence: `bool-large-20261202/` contains the fixed case manifest,
measurement/model runner, source/configuration provenance, all matched results,
off/on tables, invariant checks, final summary and the two large rule audits.
Raw NCU reports remain on the measurement host. No inference rule was changed
for this scale experiment.

Replacing only these eleven rows in the completed 206-case v0.1.0 report gives
155/206 (75.24%) within +/-30% with inference enabled, versus 151/206 (73.30%)
with inference disabled. Mean absolute error with inference is 37.72%. This is
an updated aggregate combining the preceding full scan with this directed
same-host large-fixture rerun, not a fresh measurement of all 206 fixtures on JP.
