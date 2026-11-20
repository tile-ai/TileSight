# Frontend open questions

This index records deferred frontend validation work. Backend capabilities and
cost models are tracked separately in
[TileSight backend open questions](tilesight-backend-open-questions.md).

## FE-01: semantic correctness of dependencies submitted to analyze

Decision (2026-11-06): record this item and validate it at a later date. This is
not authorization for an immediate dependency refactor, new scan or backend
workaround. Scope includes both ordinary and WS paths.

### What is established and what remains unverified

The [12-case periodic-search audit](periodic-search-failure-audit.md) establishes
that each failing input graph has a feasible resource ordering while the default
backend search fails. Its candidate checks preserve the submitted constraints,
costs and iteration distances. This is evidence for backend search incompleteness.

It does **not** establish that every submitted dependency faithfully represents
the kernel. A graph can be feasible while omitting a dependency, containing an
unnecessary dependency, or using an incorrect distance or event type. A
successful report, accepted Program, feasible witness or numeric latency is not
a substitute for frontend semantic validation. No current dependency defect is
asserted merely by opening this question.

### Future validation, in two separate layers

1. **Transfer fidelity:** trace P2/P3 dependency facts through PipelinePlan,
   Program-table construction, operation normalization and public Program
   binding. Track stable source/instance identities, source and target events,
   launch versus completion semantics, iteration coordinates/distances and
   explicit synchronization. Check that declared operation splitting/merging and
   zero-cost event replacements preserve the intended constraints, without
   losing edges or inventing stronger ordering. Use semantic correspondence for
   transformed graphs rather than requiring identical raw edge lists.
2. **Source semantics:** independently derive representative required orderings
   from middle IR and the selected structure under the recorded modeling
   assumptions, then compare with the frontend output. Cover RAW/WAR/WAW,
   partial writes and views, actor participation/overlap, launch order, async
   submit/wait, barrier contributions/generations, buffer reuse, cross-round
   distances and loop entry/exit state. Include WS first/last-round and serial
   boundary treatment. Check both missing and excessive constraints.

### Initial sample set

Start with the 12 cases already isolated by the audit, whose frozen Program
inputs and failing regions are identified in its evidence:

- P3 single-execution segments: BatchNorm, DeltaNet Raw, Gated DeltaNet Raw,
  MoE Align Count, and the tails of Shared Expert Down/Gate-Up.
- WS main loops: DeltaNet Native, GLA Native, W4A16 Decode/Dense, and Attention
  Backward KV4/KV16.

Use the four established examples as regression controls if implementation
changes follow. Expand validation according to affected contracts rather than
assuming one feasible schedule validates all kernels.

### Expected result

For each audited relation or region, retain the source evidence, expected event
ordering, emitted relation and result: confirmed, explained by an accepted
approximation, frontend defect, or unresolved. Attribute any defect to the
responsible pass before designing a fix. Keep the backend TS-01 finding and
this frontend verification status independent; neither closes the other.

Status: **deferred; full source-to-Program dependency audit not yet performed**.

## FE-02: TopKTopP frontend analysis timeout

Decision (2026-11-18): defer investigation and optimization of
`v010-topktoppmaskfwdkernel-large`. This is a frontend performance question,
not evidence of a semantic failure or a TileSight scheduling failure.

The directed `frontend-work-binding-rest-r2` run exceeded its 240-second
frontend limit. Earlier runs completed: approximately 212 seconds in the
`cd6983f` full scan and 195 seconds in the first work-binding run. In the
completed first work-binding run, S4 took approximately 136.5 seconds,
S3 12 seconds, S5 1.7 seconds and S6 0.36 seconds. These are different runs,
not a controlled performance comparison; a regression has not been established.

Future work should reproduce under fixed code, input and resource conditions,
then profile S4 condition classification, representative selection and context
rebinding, including repeated queries and cache invalidation. Preserve the
existing semantic policies while investigating. Do not infer the timeout's
cause from the stage totals alone.

Status: **deferred by request; no timeout optimization or scan exclusion added**.

## FE-03: persistent causal GQA work-formula integration time

The 2026-11-20 directed v0.1.0 run of
`v010-gqa-persistent-causal-s8192-d128` completed S1–S5 with no findings or
source-audit errors. Metadata publication uses the explicitly approved,
reported `warp_metadata_publication_assumed` rule. Loop-count and causal-mask
formulas are now available; this is no longer an unresolved metadata query.

S5 took approximately 446 seconds (589 seconds for the complete directed run).
The noncausal case completed S5 in approximately 2.5 seconds in its separate
run. These timings are observations, not a controlled speed comparison.
Stack samples locate the remaining causal cost in finite mask counting and
per-axis work-view integration. Main-loop instructions are not expanded.

Future optimization should preserve exact prepared formulas, domain membership,
work totals and the existing integration budgets. Current integration reuses
identical expression/domain results and retries closed sums after outer-coordinate
substitution. A tested attempt to reorder all temporal domains before lanes was
discarded: it increased coordinate visits and introduced budget failures in four
previously resolved work profiles. Enumeration-order changes need real causal
mask coverage, not only synthetic timing tests.

Status: **remaining performance optimization deferred; no scan exclusion changed**.
This S5 result does not certify persistent S6/assembly or final latency.
