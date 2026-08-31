# TileLang / H200 Surface Matrix

> 本页由 compatibility manifest 与 catalog 自动生成；JSON manifest/catalog 是权威事实源。

- Profile: `tilelang-v0.1.12-sm90a-v1`
- Target: `sm_90a`
- Catalog digest: `sha256:9237ec4b6e949e9bb3c833dd835d254fdbcc1a54fce9045e1589e64f7c102928`
- Inventory digest: `sha256:fd3377475ec6793f3abb8ad5b5401cb8b95cd81cc2508d8502aa63b75430b99f`
- Capture mode: `published`

| Surface | Revision | Layer | Selectors | Providers | Fallback | Emitted facts | Relations | Components | Gates | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| TL.PHY.HOPPER.ALLREDUCE.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | generated_cuda | tl::AllReduce<...>::run | tilesight_for_tilelang.physical_extractors.tilelang_cuda._ALL_REDUCE | physical_unknown_partial | physical.instruction_group, physical.reduction | REL.TL.REDUCE.ALLREDUCE.HOPPER.V1=proved | PHY.EXTRACTOR.GENERATED_CUDA.V1 | — | matched |
| TL.PHY.HOPPER.LAUNCH_BOUNDS.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | generated_cuda | __launch_bounds__(threads,min_blocks) | tilesight_for_tilelang.physical_extractors.tilelang_cuda._KERNEL_DEFINITION | physical_unknown_partial | physical.launch, physical.occupancy_constraint | — | PHY.EXTRACTOR.GENERATED_CUDA.V1 | GATE.H200.ATTENTION.V1, GATE.H200.GEMM.V1 | matched |
| TL.PHY.HOPPER.REGISTER_POLICY.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | generated_cuda_inline_ptx | warpgroup_reg_{alloc,dealloc}<registers> | tilesight_for_tilelang.physical_extractors.tilelang_cuda._SETMAXNREG | physical_unknown_partial | physical.register_policy, physical.thread_group | REL.TL.GEMM.REGISTER_POLICY.HOPPER.V1=proved, REL.TL.WGMMA_GEMM.REGISTER_POLICY.HOPPER.V1=proved | PHY.EXTRACTOR.GENERATED_CUDA.V1 | GATE.H200.ATTENTION.V1, GATE.H200.GEMM.V1 | matched |
| TL.PHY.HOPPER.TMA.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | generated_cuda | tl::tma_load(...) call occurrence, tl::tma_store(...) call occurrence | tilesight_for_tilelang.physical_extractors.tilelang_cuda._TMA_LOAD, tilesight_for_tilelang.physical_extractors.tilelang_cuda._TMA_STORE | physical_unknown_partial | physical.instruction_group, physical.transport | REL.TL.COPY.TMA.HOPPER.V1=proved, REL.TL.TMA_COPY.TMA.HOPPER.V1=unresolved | PHY.EXTRACTOR.GENERATED_CUDA.V1 | GATE.H200.ATTENTION.V1, GATE.H200.GEMM.V1 | matched |
| TL.PHY.HOPPER.WGMMA.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | generated_cuda_inline_ptx | tl::wgmma_{ss,rs}<...> | tilesight_for_tilelang.physical_extractors.tilelang_cuda._WGMMA | physical_unknown_partial | physical.instruction_group | REL.TL.GEMM.WGMMA.HOPPER.V1=unresolved, REL.TL.WGMMA_GEMM.WGMMA.HOPPER.V1=unresolved | PHY.EXTRACTOR.GENERATED_CUDA.V1 | GATE.H200.ATTENTION.V1, GATE.H200.GEMM.V1 | matched |
| TL.SEM.COPY.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | semantic | tl.tileop.copy | tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names | semantic_opaque_partial | semantic.operation.copy, semantic.access, semantic.logical_domain | REL.TL.COPY.TMA.HOPPER.V1=proved | SEM.DECODER.COPY.V1 | GATE.H200.ATTENTION.V1, GATE.H200.GEMM.V1 | matched |
| TL.SEM.FILL.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | semantic | tl.tileop.fill | tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names | semantic_opaque_partial | semantic.operation.fill, semantic.access, semantic.logical_domain | — | SEM.DECODER.FILL.V1 | — | matched |
| TL.SEM.GEMM.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | semantic | tl.tileop.gemm | tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names | semantic_opaque_partial | semantic.operation.contraction, semantic.access, semantic.logical_domain, semantic.mma_lowering_policy | REL.TL.GEMM.REGISTER_POLICY.HOPPER.V1=proved, REL.TL.GEMM.WGMMA.HOPPER.V1=unresolved | SEM.DECODER.GEMM.V1 | GATE.H200.ATTENTION.V1, GATE.H200.GEMM.V1 | matched |
| TL.SEM.REDUCE.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | semantic | tl.tileop.reduce | tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names | semantic_opaque_partial | semantic.operation.reduction, semantic.access, semantic.logical_domain | REL.TL.REDUCE.ALLREDUCE.HOPPER.V1=proved | SEM.DECODER.REDUCE.V1 | — | matched |
| TL.SEM.TMA_COPY.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | semantic | tl.tileop.tma_copy | tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names | semantic_opaque_partial | semantic.operation.copy, semantic.access, semantic.transport_intent, semantic.logical_domain | REL.TL.TMA_COPY.TMA.HOPPER.V1=unresolved | SEM.DECODER.TMA_COPY.V1 | — | matched |
| TL.SEM.WGMMA_GEMM.V1 | 2d63708c8ad57196051c4636a1167c5453c73a48 | semantic | tl.tileop.wgmma_gemm | tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names | semantic_opaque_partial | semantic.operation.contraction, semantic.access, semantic.logical_domain, semantic.mma_lowering_policy | REL.TL.WGMMA_GEMM.REGISTER_POLICY.HOPPER.V1=proved, REL.TL.WGMMA_GEMM.WGMMA.HOPPER.V1=unresolved | SEM.DECODER.WGMMA_GEMM.V1 | GATE.H200.ATTENTION.V1 | matched |

## Reconciliation Summary

Matched `138`; info `9`; warning `688`; error `0`.
