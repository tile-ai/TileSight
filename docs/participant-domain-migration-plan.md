# Participant Domain Migration Plan

## Milestones

The audit is committed as `1df0076`. The active goal preserves production code
unchanged during stage 1, uses its verified findings for a reviewed stage 2 plan,
requires independent code reviews after stages 2 and 3, and ends with frozen
example and repository validation. The original audit is linked in
[the capability matrix](participant-domain-migration-audit.md).

| Stage | Deliverable | Required review / validation |
| --- | --- | --- |
| 1 | Public-path capability tests; recorded baseline failures | Independent validation-design review; no production changes |
| 2 | Unified structural participant resolution | Plan review before implementation; code review after implementation |
| 3 | Consumer precision rules and reports | Plan review; separate code review after implementation |
| 4 | Targeted cases, primary examples, frozen full scan | Record regressions and remaining gaps; no post-scan hotfixes |

## Stage 1: verified failures

The first permanent-test run on unchanged production code produced 28 failures
and 18 passes in 2.91 s. Seven predicate families fail at all four stages:
quotient, alias-to-quotient, cast, nested quotient, modulo with complement,
nested stride intersection and multidimensional partition. The failures assert
actual membership precision; they do not reconstruct correct answers by applying
the retained predicate to an unrefined box. Independent review approved this
approach and requested inactive, single-arm modulo, arithmetic-safety and
instance-binding obligations. These extend the initial matrix before repair.

Baseline evidence: `/data/home/ang.gao/development/participant-migration-20261027-s1/`.
The tests use structure → selection → P1 → P2, specify expected sets independently,
and reject overlapping duplicates. They never call the legacy parser. Known
failures are not permanently marked `xfail`.

The extended baseline (`participant-migration-20261027-s1b`) produced 32 failures
and 23 passes in 3.23 s. Single-arm modulo adds four failures; inactive-domain
and unsafe-cast retention checks pass. Production code was unchanged.
Independent stage 1 review approved the validation. Stage 2 plan review approved
bounded enumeration with actual variable identity, physical-axis classification,
literal Boolean evaluation, inherited-predicate validation, deterministic exact
compaction and explicit budget exhaustion tests. No temporal enumeration is allowed.

## Stage 2: structural resolution design

Retain `dependencies/domains.py::partition` as the owner of exact conditional
domains. Keep its existing simplified interval and Boolean-union path first.
When that path cannot partition a safe expression, a small dedicated helper in
the same package may evaluate bounded physical thread coordinates only:

- First use the existing `resolve` and finite-width arithmetic safety checks.
  Do not reinterpret unsafe casts, unchecked loads or unsupported calls.
- All free variables in the resolved predicate must be physical thread axes with
  known finite bounds. Unknown runtime values and protected temporal variables
  retain their predicates; never enumerate or substitute a pipeline variable.
- Enumerate at most 4096 coordinate tuples, then compress selected tuples into
  disjoint boxes. Merge adjacent intervals without including unselected points.
  At most 256 emitted boxes are permitted per partition. Exceeding either budget
  retains the original domain and a specific reason; no partial partition.
- Preserve parent bounds, complements, nested restrictions, source identity and
  occurrence multiplicity. Exact output must continue to satisfy the existing
  `domain_gaps` checks. Boxes use the existing immutable context/range contract;
  no new source traversal or parallel parser is introduced.
- Run the same permanent capability assertions after implementation. Add tests
  for finite budgets, nonzero minima and arithmetic safety. Check scalar work
  remains per invocation and split occurrences cover each thread exactly once.

The helper's scope is physical participation, not a general loop solver. The
new structure remains a union of contextual occurrences already supported by
the interval path. P1 and P2 consume these outputs. Existing unresolved reasons
will be exposed by the stage 3 report contract, without a global admission gate.

## Stage 3: consumer and reporting design

Keep identity binding distinct from membership precision. Expose exact,
possible-envelope and unavailable membership, with reasons and residual
conditions, in structural/selected reports and P2 participant records. This is
additional information, not a reinterpretation of structural completeness.

P2 reads structural domains; it must not call the source parser or rederive
aliases. P1's concrete expanded-instance bindings may specialize existing
participant facts, while representative/capped instances and the pipeline axis
remain symbolic. Validate this case explicitly before claiming propagation.

Named barrier identity, participant count and collective lane checks retain their
exact requirements. An ordinary memory access with a reliable possible envelope
contained in an exact barrier domain can receive conservative whole-endpoint
ordering. Record the assumption. Do not convert its conditional write coverage
or workload into a definite fact. Partial overlap or unknown envelopes retain
their separate policy; do not use a blanket `definite=True` conversion.

Stage 3 details must be reviewed against the stage 2 result before implementation.

### Stage 3 implementation boundaries

- Move the immutable `ParticipantDomain` and snapshot projection from P2 into
  `semantics/participant_domains.py`. Keep the existing P2 import as a compatibility
  re-export. Structural reports and P1 consume this common fact projection; no
  source visitor is called by the projection.
  Structural assembly records this immutable fact on each contextual snapshot;
  reports serialize it without rebuilding analyzers or rerunning predicate checks.
- Add `reliable`, `reasons` and residual condition text to the fact. Precision is
  exact when definite, a possible envelope when bounds are reliable, and otherwise
  unavailable. Unknown contexts must not acquire reliable implicit participants.
  Preserve partition-failure reasons separately on structural snapshots, without
  turning them into a new admission gate or changing issuer identity status.
- Add an optional participant fact to P1 `OperationInstance`. P1 binds concrete
  expansion coordinates against existing contextual expressions using the shared
  domain resolver; it does not reinterpret source operations. Only actual values
  are bound. A single resolved box can specialize the instance. Multiple boxes
  which would require further instance splitting retain a possible envelope and
  an explicit reason in this stage; no convex hull is called exact. A bounded
  instance-specialization budget prevents combinatorial expansion.
- P2 reads the instance fact, with snapshot projection only for legacy manually
  constructed test fixtures. P2 does not run partitioning or source traversal.
  Reports include precision and reasons at structure, selected structure, P1
  instance and P2 operation boundaries.
- For named barriers only, a non-definite ordinary memory endpoint with reliable
  envelope contained in the exact barrier domain can receive conservative ordering.
  Its fact remains non-definite. Emit the existing whole-endpoint assumption and
  a protocol record explaining possible participation. Unknown envelopes and
  partial overlap of uncertain envelopes remain unresolved. Do not relax async
  submit/commit/wait membership or collective lane/count validation.

Tests must cover both directions around a named barrier, cross-round behavior,
unknown and partially overlapping possible envelopes, exact-count negative cases,
P1-expanded serial-loop participation, retained cap16 representatives, and report
serialization of exact/possible/unavailable facts. These supplement the stage 2
matrix rather than replacing its assertions.

## Final validation

Run native capability and surrounding structural/domain/issuer/workload/P1/P2
tests; targeted ArgMax, ArgMin and TopK selector; all four primary examples;
then a frozen full scan using the same pinned repositories and case manifest as
the preceding P2 acceptance. Compare source coverage, counts, precision,
assumptions and relations, not only successful report creation. Preserve WS and
entrance/capture limitations as separate statuses. Summarize new findings without
editing the frozen implementation during acceptance.

## Execution record

Stage 2 implementation passed independent code review. The final native targeted
suite in `participant-migration-20261027-s2d/membership-tests.log` reports
252 passed in 61.51 s. It includes the original 55 membership obligations, four
per-invocation workload/multiplicity checks, partition budgets, nonzero parent
bounds, temporal retention, unknown-parent handling, and surrounding structural,
issuer, P1/P2, protocol and conditional-domain safety tests.

Stage 3 design review approved the boundaries above, requiring zero selected
boxes to become inactive, concrete expansion bindings only, unknown-context
envelopes to remain unreliable, and the may-access relaxation to be gated on a
named barrier plus an ordinary memory endpoint. Async queues and collective
participants are explicitly excluded from that relaxation.

Stage 2 is committed as `3dce66c`. Stage 3 implementation passed its separate
independent code review after correcting report purity: structural assembly now
captures facts once and reports only serialize them. Native validation in
`participant-migration-20261027-s3b/membership-tests.log` reports 222 passed in
59.06 s, including concrete/empty/representative instance specialization, report
purity and precision, named-barrier conservative edges and negative async/domain
cases. The implementation is ready for frozen example and full-scan acceptance;
those results are not implied by the unit-test results.

### Frozen final acceptance (2026-10-27)

Revision `b6002f0` was validated in
`/data/home/ang.gao/development/participant-migration-20261027-final`.
Native regression: 591 passed in 101.12 s. ArgMax and ArgMin have no remaining
P2 unresolved requirements. TopK has two ordinary Add participation diagnostics;
the subsequent design is recorded in `protocol-participation-normalization-plan.md`.
GEMM, the explicit-pipelined GEMM variant, GQA, GELU and Sum completed with model
estimates and source coverage equal to the previous frozen baseline.

The 273-case P2 scan finished in 890.02 s (899.9 s including worker overhead).
Artifact audit verified all 267 report bundles (JSON/Markdown/HTML), manifest
identity, recomputed summaries and unchanged source hashes. There were no new
failure cases relative to `p2-five-20261027-r2`.

| Outcome | Cases |
| --- | ---: |
| Completed with recorded assumptions | 89 |
| Completed without reported diagnostics | 18 |
| Completed with local unresolved diagnostics (TopK) | 1 |
| Analyzed ordinary scopes and retained deferred scopes | 5 |
| Deferred scopes only (WS) | 31 |
| No applicable Pipeline scope | 108 |
| Capture failed | 15 |
| Source construction failed | 6 |

Scope count increased from 222 to 237 (203 innermost Serial and 34 explicit
Pipelined). Capture failures comprise 14 multi-kernel inputs and one WGMMA
lowering limitation. Construction failures comprise two sm_50/cp.async conflicts,
two nvcc sm_50/__hfma failures and two imports requiring a visible GPU. These
failures were already present in the baseline. Original structure/P1 findings
remain preserved separately from unresolved P2 obligations. This is stage-level
acceptance, not P3/Program emission or whole-repository latency validation.

Deployment note: the first targeted invocation failed because the archive lacked
Git metadata required by `adapter_revision()`. Its result remains in `targeted/`.
After installing the actual shallow Git metadata and checking frozen source
hashes, targets resumed in `targeted-r2/`. The failed deployment record was not
overwritten, and the already-passed native regression was not rerun.
