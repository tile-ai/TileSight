# P3-A reduction chains and loop reconstruction records

Status: independently reviewed; clarifications below accepted for implementation,
2026-10-28.

This replaces the partition-first A contract in
`p3-staged-composition-design.md`. The present milestone implements and validates
A only. B and C remain frozen; no latency or Program-emission claim is made.

## Input and output

A consumes the in-memory `PipelineAnalysis` and its immutable P1 execution
product. It does not read source IR again, solve dependencies, select new branch
paths, solve workload, or change P2 results. Reduction proceeds inside out.
Each enclosing temporal loop retains its repetition domain and owns a body
chain. The parent chain contains a hard boundary referring to a loop record.
P2 loop bodies are opaque and referenced directly, never expanded or re-solved.

The output has a root chain and immutable tables:

- `chains`: ordered structural positions containing operation bundles or hard
  boundaries. An operation bundle retains all original expression endpoints;
  tuple order is not an operand evaluation schedule.
- `loops`: source/occurrence identity, parent loop, source minimum/extent/axis,
  effective and P2-resolved domain, header evaluation placement, body-chain or
  P2-scope reference, body instance inventory and P3 completion assumption.
- `contexts`: lexical scope, participant and retained execution conditions.
  Items reference their enclosing contexts, including child role and replica
  ordinal. These annotate operations, not an extra branch for C to interpret.
- `groups`: a single structural boundary for a retained group with multiple loop
  variants. Same-source participant replicas are explicitly identified as
  participant variants, never serialized. Grouping follows the exact P1
  participant-group ancestor, child role and replica ordinal, never source-name
  equality. Each of the 16 MoE replicas retains its own loop/P2 reference,
  instance inventory, participation and repetition count; none are merged.
  Original complete variant chains (including pre/post operations), roles and
  scopes remain available for reconstruction. Unresolved heterogeneous or
  guarded alternatives are explicitly recorded as unresolved composition, not
  silently converted to Sequence or assumed true.
- `ownership`: every P1 instance has exactly one owner: chain operation, loop
  header, opaque P2 body, deferred or inactive. Upstream IDs, workload references,
  instance weights and participant domains are unchanged.
- `reductions`: source node -> chain/item/loop/group record mapping, including
  empty/elided wrappers, reason, original child roles, and resulting positions.

Multi-arm groups without loops stay one original operation-tree bundle, so
expression/participant/alternative ordering is not fabricated by flattening.
Groups with loops reference complete per-arm chains and declare
`unordered_participant_variants` or `guarded_alternatives` explicitly.
Plain lexical/sequence wrappers are flattened into chains with context records.
Headers and local evaluations keep their original position and multiplicity:
loop headers execute once per invocation, outside body repetition. Conditional
evaluations remain before the annotated body. Zero-trip loops and their headers
remain distinct. Empty structure has a reconstruction record, not a fake op.

A known single active participant arm becomes its body chain with the original
participation context. It does not require a group-composition diagnostic.
Its empty complement is recorded. An unresolved execution guard remains an
explicit condition on its items and loop records: A must not choose a path or
claim the guard was solved. Such upstream uncertainty is reported separately
from successful structural reduction.

## Boundaries and compatibility

Loop compression is structural: no timing is assigned and no work/byte count is
scaled. A hard boundary models completion for future B/C; it does not assert
that the compiler emitted a CUDA barrier. WS stays deferred with source and
ownership intact. No cross-loop dependency or protocol-state propagation occurs.

Implement a dedicated `reduction.py` and small reduction contract module in
`semantics/scheduling_plan/composition`. The `region-layout` stop point consumes
`reduce_regions` directly and reports `tilesight-region-reduction/v1` without
running the old partitioner. During this A-only milestone, frozen B/C entry
points retain their old layout marked `frozen_legacy_layout_for_B_C`.
Do not feed the new contract into old B/C silently. The two routes never use
each other as fallback. Retire that projection and old A segmentation after B/C
migrate in their own reviewed milestones. There is one upstream semantic
extraction path; neither representation reparses source IR.

Reports must make canonical reduction, legacy projection, inherited findings,
and deferred WS distinguishable. CLI/catalog stage results must not count a
successful A reduction as backend or dependency success.

## Verification

1. Independently review the output contract before implementation.
2. Test nested and sequential loops, P2 opaque bodies, header placement,
   zero/unknown counts, exact operation ownership and stable reconstruction.
3. Test expression operand bundles, lexical/local evaluations, one-arm
   participant loops, repeated disjoint participant replicas and retained
   guards. Assert no participant replicas are serialized or counted twice.
4. Review code independently. Re-run four main examples (WS deferred explicitly),
   Abs smoke, then the frozen 273-case catalog through A.
5. Audit every chain reference, loop parent/child reconstruction, scope mapping,
   context reference and instance coverage. Compare P2 products unchanged.
   Examine all 27 previous C group markers using the new A records.
6. Report remaining gaps without scan-time fixes. B's branch-state-difference
   bug is not fixed or hidden in this milestone. No GPU/NCU run is required.

## Implemented interface

`reduce_regions(PipelineAnalysis) -> ReductionPlan` performs the inside-out
reduction. `validate_reduction(plan)` checks loop/chain/group reachability and
parent links. `reduction_report(plan)` creates the detached
`tilesight-region-reduction/v1` artifact. In-memory operation bundles retain the
exact P1 `ExecutionNode` for future B traversal; the report records source-node
mapping and instance facts instead of copying compiler objects.

`CompressionRecord` keeps the original source domain, P1 effective domain and
P2-resolved domain separately. Its parent chain and loop, header item, body
chain or opaque P2 scope, and body instance inventory permit C to reconstruct
nesting without revisiting source IR. Compression does not multiply work.

`ReductionContext` records both parent and child identities, the original child
role/ordinal, captured child participant domain and predicates. Thus even a
zero-operation participant-loop variant has an explicit participation record.
Normal loop-free groups remain one original P1 operation-tree bundle; A does
not infer issue or completion order between their operations.

Run the new A independently:

```sh
python examples/run.py all --mode model --stop-after region-layout --output-dir reports/reduction
python -m tools.tileops_cases.run coverage --stop-after region-layout --jobs 4 --output reports/reduction-scan
```

JSON/Markdown/HTML reports show chains, loop records, contexts, groups, source
reductions and instance ownership. CSV has `region_chains`, `region_loop_records`,
`region_groups` and `region_product`. B/C reports explicitly identify their
`frozen_legacy_layout_for_B_C` input; they have not migrated in this milestone.

## Frozen validation (2026-10-28)

The A-only snapshot was validated against TileOPs
`ec7637d9bc886aceb861a4c99782ac9b42c614cf` and TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`. Runtime source hashes were fixed
before the scan and checked again afterwards.

| Check | Result |
| --- | --- |
| Related native tests | 673 passed in 113.74 seconds |
| GEMM, GQA, GELU and Sum | A reports generated; upstream P1/P2 products unchanged |
| Abs smoke case | Passed in 12.69 seconds |
| Fixed 273-case catalog | 252 A reports; 15 capture failures and 6 build failures, identical to the baseline failure set |
| A diagnostics and report failures | 0 new A diagnostics; 0 report failures |
| Reconstruction inventory | 315 chains, 268 loop records, 13,191 operation instances, each owned exactly once |
| Catalog elapsed time | 1,040.51 seconds |

Of the 252 reports, 216 completed without deferred regions and 36 retained
deferred regions. These are structural-reduction results, not claims of complete
dependency analysis or latency estimation. GEMM/GQA WS regions remain explicitly
deferred. Inherited upstream findings remain available in the reports.

Full artifact comparison verified unchanged P1/P2 products, source-node mapping,
loop domains, P2 scope bindings, header ownership and chain reconstruction.
Process-specific TVM object addresses were normalized only for artifact
comparison; their object types were retained.

The independent audit passed with the limitations below. It checked all 252
catalog reports and four main-example reports, original ancestor relationships,
adjacent header placement, context placement, participant variants, the fixed
case inventory, baseline failure stages, report formats and source hashes.
The 27 former C group markers across 16 cases map to 19 single-arm participant
contexts, seven single-arm guarded contexts and one multi-variant participant
group. This establishes their A representation; it does not claim that frozen
B/C already consume it.
Two pooling-case child contexts lack an independently exported, same-stage
participant/predicate value for field-by-field comparison. Their identities,
ancestor placement and source conditions are checked. Direct context retention
in the implementation and dedicated participant-domain tests provide mechanism
coverage, but do not constitute an independent per-value check of those two
contexts.

Detailed artifacts are retained on the development server under
`/data/home/ang.gao/development/p3-reduction-20261028-r1`, including scan reports,
source provenance, source hashes and audit records. B/C migration, the known
legacy B branch-exit-state issue, and backend timing remain subsequent milestones.
