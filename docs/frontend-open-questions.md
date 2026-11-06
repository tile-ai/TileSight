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
