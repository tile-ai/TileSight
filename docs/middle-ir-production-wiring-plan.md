# Production Dependency Wiring

Baseline: `4ed373e`. Scope revised on 2026-10-20 following the user's
instruction to prioritize production consumption over further protocol checks.
Status: the WGMMA queue checkpoint has passed independent code review and
the final combined regression.

## Objective

Connect the recursive interpreter's source-qualified relationships to the
official TileSight Program and analyze entry. Success means emitted dependencies
are consumed in analysis, not merely serialized as additional report evidence.

The four frozen primary examples remain GEMM, GQA, GELU and Sum. Their requests
and versions are fixed by `middle-ir-recursive-acceptance-manifest.md`.
The extra `gemm_pipelined` example is not a substitute for frozen GEMM.

## Scope discipline

- Reuse operation/work translation and actual source/product identities.
  Do not introduce a second tile vocabulary or compare two dependency solvers.
- Do not expand counter-validity, overflow, liveness or kernel-correctness checks.
  Uninterpreted semantics remain localized records.
- Retain existing dependency behavior until its replacement actually reaches
  the target. Retire each replaced production interpretation explicitly.
- Source observations, scheduling relations, and report records are distinct.
  An observation alone is not an emitted dependency or a finite wait latency.
- Preserve unrelated worktree changes. Do not push automatically.

## Ordered integration

1. **Source and target identity bridge.** Retain original operation products
   before normalization; pair them with recursive effective domains and actual
   Builder products. No name-only source reconstruction. Project a bounded
   supported dependency into a real Program and exercise official analyze.
2. **Completion and handoff.** Connect queue and transaction completion endpoints
   to consumer starts and buffer reuse. Use existing symbolic source coordinates;
   do not rebuild a global event simulation. Keep initialization, loop boundary
   and nonzero-distance relationships explicit.
3. **Production cutover.** Use the new result for covered mechanisms instead of
   the old protocol verifier. Unsupported projection stays visible; report
   generation must not conceal missing latency-relevant relations.
4. **Four-example and report acceptance.** Check model outputs, reused compatible
   runtime/joint outputs, JSON/HTML/CSV/Perfetto, work totals, meaningful overlap,
   latency magnitude and elapsed analysis time. Missing runtime observations
   are recorded, not recollected or substituted without a separate decision.

Each implementation checkpoint requires a bounded independent review. Final
acceptance records results and issues; fixes return to the implementation stage.

## Immediate baseline

Run the existing committed production path before wiring so intentional changes
can be distinguished from existing behavior. This is a reference run, not
acceptance of the recursive path. Record exact source/backend versions.

The candidate transaction-observation implementation is not yet tested or
committed. It is not part of the baseline and must not be presented as complete.

## First checkpoint: WGMMA queue consumer

Independent review selected frozen GEMM's queue as the first real consumer.
Ordinary data transfers would also require element-group, multi-product and
participation-vocabulary integration, and are not a smaller first checkpoint.

Save detached original products before normalization. Bind the same source
tree's leaves to these products, then consume the existing recursive queue
completion/owner result. Project covered same-occurrence waits to actual
successor, reuse or next-iteration endpoints. Replace the old queue interpreter
only for an epoch whose entire completion set was projected.

Unsupported coordinate/target mappings retain the existing production behavior
and an explicit migration record; this transitional checkpoint is not the final
single-interpreter cutover. It must not turn legacy success into claimed new-path
coverage. The untested transaction-observation slice is excluded.

Acceptance requires the exact GEMM request to reach official analyze, public
Program dependencies and lowered DAG inspection, unchanged work/traffic/resource
declarations, and measured elapsed time. A synthetic Pipeline test alone is
insufficient. GELU/Sum and unconverted GQA mechanisms remain explicitly pending.

Pre-wiring production model results on the pinned remote baseline:
GEMM 1399.53 us; GQA 448.34 us; GELU 67.97 us; Sum 36.05 us.
Artifacts: `/tmp/recursive-wiring-baseline-20261020` on `tileops-jp`.

## Implemented checkpoint

The source bridge retains detached original vocabulary products and binds them
to recursive owner identities and actual emitted operation sites. The production
protocol consumer now projects covered WGMMA completion relationships into
explicit Program dependencies. Projection is transactional: an unsupported
endpoint leaves neither partial edges nor partial effect accounting.

The selected boundary is a complete same-occurrence queue epoch in one retained
canonical loop, with fully mapped participant cells. Source coordinate identity,
full iteration domains, canonical loop counts and next-iteration entry effects
are checked before replacing the old queue interpretation. These are migration
selection conditions, not new kernel-validity checks. An unsupported projection
retains existing behavior and records `legacy_retained` with its reason.

Frozen GEMM now records `recursive_consumed`. Its queue no longer calls the old
`group_relations`; its explicit distance-one completion edge is present in the
actual lowered PeriodicDAG consumed by analyze. The dependency is compatible with
the existing accumulator recurrence, so a latency change is not expected merely
because its completion source is now explicit.

Frozen GQA still retains the existing consumer: original-product retention and
canonical iteration mappings for its transformed boundaries are not yet covered
by this projector. GELU and Sum have no WGMMA queue to migrate. Their successful
regression runs are not evidence that ordinary data-transfer cutover is complete.
Transaction observation/closure (B3), general data-transfer cutover, and final
reused-runtime joint acceptance remain outside this checkpoint.

## Validation

- Independent code review: PASS; independently executed queue-wiring suite:
  9 passed in 4.42 seconds, no skips.
- Production interface regression on R4: 78 passed in 144.32 seconds.
- Final R5 combined parser, production interface and wiring regression:
  979 passed in 541.46 seconds, no failures or skips.
- Final R5 candidate: `/tmp/queue-wiring-r5.1Obf50` on `tileops-jp`.
  TileLang 0.1.12; TileSight `75428c41b7a1127497151a3db4316a1223d342cf`.
- Model example execution: 36.822 seconds total, including the additional
  `gemm_pipelined` example. All four frozen primary examples produced JSON,
  HTML and Perfetto files; their complete `estimate` objects equal the baseline.
- R5 artifacts: `/tmp/queue-wiring-r5-reports`.

| Frozen primary example | Model latency (us) | New queue consumer |
| --- | ---: | --- |
| GEMM | 1399.53 | Consumed |
| GQA | 448.34 | Existing consumer retained |
| GELU | 67.97 | Not applicable |
| Sum | 36.05 | Not applicable |

The focused integration test also compares operation counts, useful FLOPs,
executed bytes and traffic against the retained consumer on the same request.
These quantities are unchanged. Feedback plumbing tests use labelled synthetic
observations; they are not fresh NCU measurements or final joint acceptance.
