# Non-WS staged timing acceptance

Status: implemented and validated, 2026-11-03.

Validation completed on 2026-11-03.  The authoritative remote artifact is
`/data/home/ang.gao/development/nonws-staged-full-20261103-r4`.

## Objective

Run the non-WS TileOps catalog through the same explicit staged route used by
the accepted examples:

```
structure -> selection -> workload -> P1 -> P2 -> P2-output
          -> P3-A -> P3-B -> P3-C -> ProgramTable -> analyze
```

This is not a return to the legacy translator.  The first milestone is an
auditable latency result or a pass-local requirement for every capturable
non-WS case.  A requirement is reported; it is not converted into a global
refusal and is not silently erased.

## Existing evidence

The frozen region-composition scan at
`ws-timing-20261103-r58/full-repo-region-composition-20261103-r3` contains 273
cases.  Classifying a case as WS only when P2 actually prepared a WS scope gives:

- 32 analyzed WS cases;
- 231 non-WS cases that reached P2 and P3;
- zero non-WS P2 unresolved requirements;
- zero non-WS P3 local diagnostics;
- one non-WS backend target-requirement case, `moe-fused-topk`, with 114
  requirements;
- ten cases that did not reach P2: six build failures, two expensive non-WS
  timeouts and two persistent-WS timeouts.

Therefore this milestone does not redesign P2.  It exercises and completes the
consumer path after the already accepted P2/P3 products.

## Entry contract

The staged profiler must accept either a source `KernelRequest` or an already
constructed PrimFunc.  Both forms execute the same implementation.  A PrimFunc
entry supplies exactly:

- target architecture;
- TileLang pass configuration;
- explicit scalar/input bindings;
- the PrimFunc identity used in reports.

It must not re-import or rebuild a TileOps kernel after the catalog builder has
already produced the audited PrimFunc.

The TileOps runner gains an explicit `--model-route staged` switch.  The legacy
route remains available only for comparison and is not called by the staged
route.

## Result contract

Each staged catalog result records separately:

- build/capture or staged pass failure;
- last completed pass and the failing pass;
- whether a detached `ProgramTable` was produced;
- backend requirement count and values;
- whether analyze produced a latency;
- modeling assumptions;
- source findings carried in the table ledger.

`status=complete` means analyze returned a result.  It does not by itself claim
that source semantics are complete.  The coverage classification is:

- `latency_complete_semantics`: latency exists and no requirement or retained
  source finding limits the result;
- `latency_with_gaps`: latency exists, but requirements/findings remain;
- `no_latency`: build, staged pass, binding or backend analysis failed before a
  timing result.

The runner must never turn a requirement into a fabricated operation or edge.

## Implementation sequence

1. Factor the staged entry so source and PrimFunc requests share one pipeline.
2. Add staged-route support to the TileOps isolated worker and background
   scanner, including route provenance.
3. Add unit tests for route forwarding, result classification and preservation
   of requirements/failure stage.
4. Run GELU and Sum through the catalog staged route and compare their detached
   table digests and latency with the accepted example route.
5. Run the four examples to exclude WS regression.
6. Run the full 273-case catalog.  Report non-WS results separately from WS,
   build failures and timeouts.  Do not fix discovered semantic gaps in the
   validation run.

## Acceptance boundary

This milestone is accepted when every non-WS case that can build and capture
produces one of the three explicit outcomes above, the stage responsible for
every no-latency result is visible, and the four examples do not regress.
Multi-kernel capture remains a separate scope.  Persistent-WS audit performance,
Grouped Tight, external FP8 semantics and WS-only workload gaps remain in their
existing open-question ledgers.

## Validation result

The complete 273-case staged scan finished in 2239.35 seconds.  Scope and
entry failures are kept separate from the non-WS denominator: 31 cases were
classified as WS, 16 stopped before scope classification, and 10 timed out or
failed while building before the staged worker could publish its scope.

Exactly 216 cases were classified as non-WS and reached the explicit staged
route.  Every one completed P2; no non-WS case failed in P1 or P2.  Their final
outcomes were:

- 114 `latency_complete_semantics`;
- 56 stopped before analyze with explicit backend requirements;
- 46 reached analyze and failed in backend validation or scheduling;
- zero latency results with silently retained semantic gaps.

The 56 requirement cases are dominated by operation/workload representation,
not dependency extraction.  The largest families are
`operation_fields_unresolved` (28 cases),
`copy_conversion_needs_explicit_endpoint_mapping` (24 cases), and one case with
`cross_region_target_constraint_pending`.  Smaller registered gaps cover
atomic-scalar, RNG, scan, numeric trip counts and fill mappings.

The original 46 analyze failures comprised 37 missing CUDA throughput mappings,
three infeasible periodic resource orderings, four modeling-validation failures
and two ProgramTable contract failures.  The 2026-11-04 integer throughput
mapping resolves all 37 mapping failures.  Current non-WS coverage is therefore
151 complete latency results, 56 explicit pre-analyze requirements and nine
post-analyze failures.  See `non-ws-gap-ledger.md` for the classified ledger.
