"""Hopper generated-CUDA surfaces backed by executable extractor patterns."""

from __future__ import annotations

from ...physical_extractors.tilelang_cuda import (
    _ALL_REDUCE,
    _KERNEL_DEFINITION,
    _SETMAXNREG,
    _TMA_LOAD,
    _WGMMA,
)
from ..tilelang.v0_1_12 import TILELANG_REVISION
from ..types import (
    ArtifactInstructionSurface,
    ArtifactLevel,
    FallbackPolicy,
    ProviderMode,
    SelectorKind,
    SelectorRef,
    SourceLocator,
)

_REPOSITORY = "tile-ai/tilelang"
_PROVIDER = "tilesight_for_tilelang.physical_extractors.tilelang_cuda"


def _source(path: str, symbol: str) -> SourceLocator:
    return SourceLocator(_REPOSITORY, TILELANG_REVISION, path, symbol)


def _pattern(name: str, value: str, attribute: str) -> SelectorRef:
    return SelectorRef(
        f"SELECTOR.TL.PHY.HOPPER.{name}.V1",
        SelectorKind.EXECUTABLE_PATTERN,
        value,
        f"{_PROVIDER}.{attribute}",
        ProviderMode.PYTHON_OBJECT,
    )


def _fallback(provider: object) -> FallbackPolicy:
    return FallbackPolicy(provider.fallback_policy)


STAGE_A_HOPPER_ARTIFACT_SURFACES = (
    ArtifactInstructionSurface(
        _WGMMA.surface_id,
        "sm_90a",
        ArtifactLevel.GENERATED_CUDA_INLINE_PTX,
        "generated_cuda",
        (_pattern("WGMMA", "tl::wgmma_{ss,rs}<...>", "_WGMMA"),),
        (
            _source("src/cuda/codegen/codegen_cuda.cc", "ptx_wgmma_ss/ptx_wgmma_rs"),
            _source("src/tl_templates/cuda/instruction/wgmma.h", "wgmma_ss/wgmma_rs"),
        ),
        _WGMMA.fingerprint_families,
        _WGMMA.emitted_physical_kinds,
        ("PHY.EXTRACTOR.GENERATED_CUDA.V1",),
        _fallback(_WGMMA),
    ),
    ArtifactInstructionSurface(
        _TMA_LOAD.surface_id,
        "sm_90a",
        ArtifactLevel.GENERATED_CUDA,
        "generated_cuda",
        (
            _pattern("TMA_LOAD", "tl::tma_load(...) call occurrence", "_TMA_LOAD"),
            _pattern("TMA_STORE", "tl::tma_store(...) call occurrence", "_TMA_STORE"),
        ),
        (
            _source("src/cuda/op/copy.cc", "tma_load/tma_store lowering"),
            _source("src/cuda/codegen/codegen_cuda.cc", "tma_load/tma_store rendering"),
        ),
        _TMA_LOAD.fingerprint_families,
        _TMA_LOAD.emitted_physical_kinds,
        ("PHY.EXTRACTOR.GENERATED_CUDA.V1",),
        _fallback(_TMA_LOAD),
    ),
    ArtifactInstructionSurface(
        _ALL_REDUCE.surface_id,
        "sm_90a",
        ArtifactLevel.GENERATED_CUDA,
        "generated_cuda",
        (_pattern("ALLREDUCE", "tl::AllReduce<...>::run", "_ALL_REDUCE"),),
        (
            _source("src/backend/common/op/reduce.h", "AllReduce lowering"),
            _source("src/cuda/op/reduce.cc", "MakeBatchAllReduce/MakeScalarAllReduce"),
        ),
        _ALL_REDUCE.fingerprint_families,
        _ALL_REDUCE.emitted_physical_kinds,
        ("PHY.EXTRACTOR.GENERATED_CUDA.V1",),
        _fallback(_ALL_REDUCE),
    ),
    ArtifactInstructionSurface(
        _SETMAXNREG.surface_id,
        "sm_90a",
        ArtifactLevel.GENERATED_CUDA_INLINE_PTX,
        "generated_cuda",
        (
            _pattern(
                "REGISTER_POLICY",
                "warpgroup_reg_{alloc,dealloc}<registers>",
                "_SETMAXNREG",
            ),
        ),
        (
            _source(
                "src/cuda/transform/annotate_warp_group_reg_alloc.cc",
                "AnnotateWarpGroupRegAlloc",
            ),
            _source("src/cuda/codegen/codegen_cuda.cc", "set_max_nreg rendering"),
        ),
        _SETMAXNREG.fingerprint_families,
        _SETMAXNREG.emitted_physical_kinds,
        ("PHY.EXTRACTOR.GENERATED_CUDA.V1",),
        _fallback(_SETMAXNREG),
    ),
    ArtifactInstructionSurface(
        _KERNEL_DEFINITION.surface_id,
        "sm_90a",
        ArtifactLevel.GENERATED_CUDA,
        "generated_cuda",
        (
            _pattern(
                "LAUNCH_BOUNDS",
                "__launch_bounds__(threads,min_blocks)",
                "_KERNEL_DEFINITION",
            ),
        ),
        (_source("src/cuda/codegen/codegen_cuda.cc", "__launch_bounds__ rendering"),),
        _KERNEL_DEFINITION.fingerprint_families,
        _KERNEL_DEFINITION.emitted_physical_kinds,
        ("PHY.EXTRACTOR.GENERATED_CUDA.V1",),
        _fallback(_KERNEL_DEFINITION),
    ),
)


__all__ = ["STAGE_A_HOPPER_ARTIFACT_SURFACES"]
