# Access Representation and Exact On-Chip Selected Reads

## Architecture revision (2026-10-21)

The completed A1 slice and its validation evidence are retained. Further
independent A2-A4 patches are paused in favor of the
[Middle-IR pass architecture](middle-ir-pass-architecture.md), pending review.
That design separates semantic/work extraction, dependency resolution and
official Program conversion. The incremental plan below is historical planning
context, not the current implementation sequence.

## Current delivery plan (2026-10-21)

This section extends the earlier selected-read design below. It records the
previous access-representation workstream; the older read-only slice is not a claim that
all selected writes, predicates, or index forms are implemented.

The frozen scan at `gate-scan-20261021.a5Leq0/full-scan` has 37
`ACCESS_REGION_UNSUPPORTED`, 22 `VOCABULARY_DOMAIN_UNSUPPORTED`, and 20
`INDEX_UNSUPPORTED` first blockers. These 79 case identities are the initial
reconciliation set, not a promised increase of 79 successful predictions.
Value-capture/materialization failures (19 cases) are a separate workstream.
Do not change the catalog, kernel source, or measured observations.

### Single representation and ownership

Use the existing chain, not a second expression parser:

```text
recursive context / EffectiveDomain
  -> ParticipationDomain + original and normalized index expressions
  -> AccessFact (storage, mode, selected image, counts, source)
  -> TileRegion for dependency geometry
  -> existing mapped operand / transfer descriptor for Program
```

An allocation shape is not an access shape. Keep three quantities separate:
executed element accesses, unique addresses in one operation/iteration, and
the address union across iterations. The current temporal coordinate stays
symbolic. Only already-bound outer coordinates are substituted. Original
storage/view identity and correlated quotient/remainder expressions survive
normalization; independent bounding boxes must not replace a correlated image.

`AccessFact` already stores the relevant identities, expressions, participation,
extents, counts and predicates. Reuse it, including `coverage`, rather than add
a parallel access registry. A selected region uses `coverage="selected"`, not
`"full"`. The existing `projection` field continues to describe a producing
global load; it must not be repurposed for on-chip selection.

### Reviewed implementation increments

**A1: exact selected on-chip element reads.** This is the first implementation
slice requested for review, not approval for all later increments.

- In `_element_access`, keep the full-coverage path unchanged. For a shared or
  fragment read which is not full, use existing original-axis bounds
  handling and `linear_footprint` over the actual operation lanes. Retain the
  original address map, exact unique footprint and executed lane count in a
  selected `AccessFact`. Selected `local`/`local.var` accesses are not in A1:
  their physical storage and logical per-thread operand have different ranks.
  A subsequent slice must carry the thread-owner-to-logical-coordinate map and
  check the actual target reference shape; prefixing a thread axis only for
  counting would not supply that mapping or close private dependency gaps.
  The existing `_buf` unit-axis removal is supported explicitly: bounds on the
  original axes establish zero on removed unit axes, while the exported map
  retains physical coordinates plus projected operand coordinates. Check the
  actual target shape against this projection. No arbitrary reshape or ring
  stage removal is introduced.
- Put the mapped-access contract in `accesses.py`; both semantic validation and
  `target.mapped_input_descriptor` consume it. Check actual expression/rank,
  storage, mode, participation and counts, not a proof-label-only exception.
  Do not rerun a temporal solver from printed indices at target export.
- In `materialization.mapped_for`, any selected read requires its actual map,
  even if allocation and output shapes broadcast. Mapping takes precedence over
  the row-input shortcut. Preserve multiple distinct maps of the same buffer.
- Keep selected writes and pure on-chip captured values out of A1. Keep partial
  facts visible through the existing diagnostic/report path; do not add another
  all-gaps-empty check. Do not relax `_mark_carried`, `_ssa`, or
  `full_write_satisfies` just to recover an end-to-end count.
- Export through official Program/analyze. A mapping is not an invented timed
  copy or a claim that every scalar shared-memory request has an official cost.

**A2: shared index normalization.** Extend the existing access/expression owners
for offsets, reverse affine axes, and correlated division/remainder images.
Unify global transfer descriptors with the retained map rather than requiring
every expression to have the spelling `axis * tile + lane`. Specify actual
backend transfer consumption before changing global-load shapes. Data-dependent
gathers retain their input requirements and are not treated as affine maps.

**A3: predicate-aware participation.** Preserve the predicate with its axes;
normalize/count supported finite domains without turning a nonrectangular set
into a full rectangle. Work counts, memory counts and target activation must
agree. Removing the vocabulary's rectangle restriction alone is insufficient.
Branch-to-Program composition remains an explicit consumer obligation, not a
new source-tree traversal. Review this increment before implementation.

**A4: selected writes and transfer regions.** Represent written regions without
marking the whole allocation initialized. Preserve unchanged regions, storage
reuse and version ownership through the existing recursive state. Update target
partial-output/transfer consumers together with source facts. Review separately;
this is not permission to alias a partial result to an entire old value.

### Acceptance and retirement

Each increment needs plan review, implementation, code review and real target
verification. Tests cover symbolic `Q[i,k]`, repeated/broadcast reads, nonzero
outer/temporal origins, multiple maps of one input, private-thread coordinates,
full-access compatibility, and read/write distinctions. Inspect actual Program
operands and dependency facts as well as numeric counts. Include a real catalog
case; if the next blocker is value capture or state projection, record it rather
than calling the case recovered. Retire only the obsolete whole-buffer/index/
rectangle restriction superseded by that increment's real consumer.

Run focused native tests and the four primary examples after A1; preserve their
work/protocol/timing baselines unless a source-explained correction is reviewed.
Rescan the frozen catalog after the workstream and reconcile exact case IDs,
newly exposed blockers, diagnostics and report paths. Local dependency skips are
not native passes. No commits or pushes are implied by this plan.

### A1 implementation and verification

Implemented selected shared/fragment element reads, including the existing
unit-axis compression, through one mapped-read contract and official mapped
operands. Full accesses retain their prior behavior. Multiple maps of one input
are retained; any selected map overrides the row/broadcast shortcut for that
input. All maps of a selected input carry their physical and operand-coordinate
representations, including full maps paired with selected maps.

Independent A1 plan and code review: PASS (`barrier_handoff_code_review`). The
review found and resolved the mixed full/selected unit-axis export omission.
This closes the bounded A1 implementation, not G07/G10 or the whole workstream.

Final frozen native checkout and results:
`/data/home/ang.gao/development/selected-access-a1-r3.KGF4SF` on `tileops-jp`.
It copies the prior frozen scan checkout and overlays this slice; the baseline
was not modified. Overlay SHA256:
`f5a4e9925860653f2757963b20a434aa03fcb0b5ed34206a1ff287ef921ca13b`.
The detached scan's `run.json` records source hashes and pinned dependencies.
TileLang 0.1.12, TileSight `75428c4`, fixed TileOps `ec7637d9`; GPU hidden.

- `focused.log`: **66 passed**, 2.11 seconds. Includes actual official mapped
  operands, distinct storage identities, two maps, broadcast-compatible shapes,
  both unit-axis positions and both access orders, invalid unit coordinates,
  incompatible operand shapes, and unchanged partial-write behavior.
- `examples.log`: **4 passed**, 168.20 seconds. Public GEMM/GQA/GELU/Sum preserve
  work/protocol digests, residency-1 timing baselines and report outputs.
- `access-scan/`: all 37 original access-region failures rerun; finished, exit 0,
  132.03 seconds including worker orchestration. No catalog changes.

| Final first result in the fixed 37-case subset | Cases |
| --- | ---: |
| Latency with reported semantic gaps | 1 |
| Still an access-region gap | 22 |
| Next blocker: GEMM layout | 6 |
| Next blocker: captured value materialization | 5 |
| Next blocker: target construction | 2 |
| Next blocker: dtype mapping | 1 |

Thus 15 cases crossed their original access blocker, but only one gained a
latency: `gla-fwd-output-s8192`, **373.981262 microseconds**, a qualified estimate
of the represented Program. Its report records four selected maps (`q_s`,
`k_s`, two `g_cumsum_s` maps), each with 4,096 executed reads and 64 unique
elements per iteration; `i_k` remains symbolic. It records seven ordinary
relation consumptions and zero operand-binding gaps, while retaining eleven
source limitations including varying-loop closure. No claim of full dependency
closure or measured prediction accuracy is made. JSON/HTML and CSV tables are
retained; bulk scanning intentionally does not emit Perfetto timelines.

This is a subset recovery result, not a fresh 273-case coverage total. A2-A4,
private coordinate frames, captured values and subsequent target-state gaps
remain open. No commit or push has been performed for A1.

## Earlier bounded selected-read design

The text below records the earlier bounded design. Current A1 implementation and
verification supersede its original "implementation pending" status only for
the explicitly supported shared/fragment selected-read slice.

> Integration update (2026-10-21): this investigation is technical input to
> stage C of [Recursive Capability and Output Contracts](recursive-capability-and-output-contract-plan.md).
> Its earlier bounded review does not authorize retaining legacy semantic
> admission checks or resuming the suspended protocol-test migration.

Status: independently reviewed plan, PASS; implementation pending.
Implement separately from compiler-plan binding
and protocol test-observation migration.

## Observed contract mismatch

The recursive interpreter retains the temporal `i_k` loop of the fixed
`gla-fwd-output-s8192` case. An element operation reads `q_s[i_t,i_k]` from
shared storage shaped `(64,128)` over element lanes `i_t,i_j` of extent 64.
The source facts are present, but `_element_access` requires the element image
to cover the entire on-chip buffer. This confuses complete interpretation of
an access with whole-buffer coverage.

The selected region is `[0,64) x [i_k,i_k+1)`. In one iteration its footprint
is 64 elements and its execution count is 4,096 scalar reads. The 128-iteration
execution count is 524,288; the address union is 8,192. These quantities have
different meanings. Temporal coordinates remain symbolic in single-iteration
analysis; their extents must not be multiplied into that iteration's footprint.

## Representation and ownership

Reuse `AccessFact`, existing bounds/layout checks, `linear_footprint` and
`TileRegion` normalization. Do not introduce another index parser, writer
search, loop-union solver or per-iteration buffer.

- Preserve original allocation identity, dtype, shape, layout, original and
  normalized index expressions, participation, point extents and source.
- Preserve whole-buffer read and write behavior unchanged.
- Add an explicit selected-read coverage state only for an exactly expressed,
  bounded on-chip region with its per-operation footprint and execution count.
  It is not `full`, not a declaration that every buffer element is used, and
  not permission to consume an unknown region.
- Do not extend selected writes in this slice. Do not weaken repeated-write,
  alias/view, lifetime or physical-slot checks.
- Share the selected-read contract check between semantic validation and
  target descriptor export rather than maintaining two independent criteria.
  Keep this check in the access-contract module, not in report code.
  Construction uses the real expression context to establish bounds and the
  image; later consumers validate the retained contract, not reconstruct a
  temporal context from printed strings.

## Producer and consumer changes

1. `semantics/analyze.py::_element_operand/_element_access`: construct selected
   read facts from the existing expression context. Use the exact image for
   footprint, the actual element domain for execution count and the original
   buffer for identity. Do not use the declared buffer size as the selected
   footprint and do not silently reuse the global-load projection contract.
2. `semantics/materialization.py::mapped_for`: select mapped operands whenever
   the input has selected-read facts, even if its declared shape happens to
   broadcast to the output. Shape compatibility alone does not express which
   addresses are read. Retain every distinct read map of one logical input;
   deduplicating its input name must not discard its access facts.
   Selected mapping takes precedence over both `row_inputs` and ordinary
   broadcast, including when an earlier read of the same name was a row input.
3. `semantics/accesses.py::validate_value_projection` and
   `semantics/target.py::mapped_input_descriptor`: consume the same selected-read
   contract. Preserve the existing full-input and producing-load checks.
4. Use the existing `emit.py` mapped-operand path. The official builder retains
   the original BufferRef and declared shape; the compute operand's work shape
   comes from its output, with an explicit index-map descriptor. Add neither
   an independent synthetic 64-element buffer nor a timed copy/move.
5. Existing ordinary-access aggregation and region normalization consume the
   symbolic selected facts. Preserve ordinary structure, producer ordering,
   accumulator recurrence and distinct `g_cumsum_s` mappings. Do not claim an
   asynchronous write completed merely because its region contains the read.

The `program.py` callers of `accesses.full_write_satisfies` must not gain a
broad selected-read exception. These are active through
`recursive_program.prepare -> prepare_program -> _mark_carried/_ssa`, not
retired visitor code. A loop-invariant read of externally initialized storage differs
from a loop containing a writer of that storage. Any remaining partial-writer,
scope-exit or recurrence gap must be localized and diagnosed separately; it
must not be erased to make the catalog case complete.

## Official cost boundary

TileSight records the mapped index descriptor; it does not solve or verify our
index expressions. Arithmetic work must remain based on the actual compute
domain, not the smaller selected footprint. Its Compute on-chip traffic is
still unknown. This slice therefore establishes correct access representation
and dependency/operand consumption, not independent pricing of every scalar
shared-memory read. Preserve that limitation in the existing report evidence.

## Verification and retirement

- Exact single-column read, repeated broadcast read and two distinct maps of
  one buffer: check source identity, indices, temporal axis, footprint and
  executed count, not merely `complete` status.
- Nonzero temporal start and a selected input whose declared shape broadcasts
  to the output: retain the actual selected mapping.
- Unknown/out-of-bounds indices, incompatible alias/view, selected writes,
  repeated writes, missing producer and asynchronous producer: preserve their
  own semantic diagnostics; selection is not a universal acceptance rule.
- Whole-buffer accesses retain their existing behavior. Loop-local writes,
  conditional writes and accumulator RMW must not lose dependencies when an
  input becomes mapped.
- Real GLA public path: inspect all newly exposed gaps, actual official mapped
  operands, work counts, recurrence, and the absence of added load/move work.
  Reconcile the earlier serial-element-plus-reduction abstraction explicitly;
  its historical latency is not an unproved invariant of the temporal loop.
- Run relevant access, materialization, ordinary-dependency and target tests,
  then the four primary examples and report assertions. Independent code
  review precedes a separate commit. No kernel/catalog changes or new catalog
  configurations. Final unchanged 273-case scan/full suite remain required.

Retire the whole-buffer-only read gate only for selected accesses that the new
shared contract actually represents and exports. Do not retain an alternate
old-parser path or make a diagnostic object executable.
