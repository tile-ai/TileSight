"""TileLang v0.1.12 semantic surface baseline."""

from __future__ import annotations

from ..types import (
    FallbackPolicy,
    ProviderMode,
    SelectorKind,
    SelectorRef,
    SourceLocator,
    TileLangSurface,
)

TILELANG_REVISION = "2d63708c8ad57196051c4636a1167c5453c73a48"
_REPOSITORY = "tile-ai/tilelang"
_HANDLER_PROVIDER = (
    "tilesight_for_tilelang.semantic_handler_registry.registered_semantic_tileop_names"
)


def _source(path: str, symbol: str) -> SourceLocator:
    return SourceLocator(_REPOSITORY, TILELANG_REVISION, path, symbol)


def _selector(name: str, value: str) -> SelectorRef:
    return SelectorRef(
        f"SELECTOR.TL.SEM.{name}.CALL.V1",
        SelectorKind.TIR_CALL,
        value,
        _HANDLER_PROVIDER,
        ProviderMode.CALLABLE_MEMBERSHIP,
    )


STAGE_A_TILELANG_SURFACES = (
    TileLangSurface(
        "TL.SEM.ASYNC_COPY.V1",
        TILELANG_REVISION,
        (_selector("ASYNC_COPY", "tl.tileop.async_copy"),),
        (
            _source("tilelang/language/copy_op.py", "async_copy"),
            _source("src/op/copy.cc", 'TVM_REGISTER_OP("tl.tileop.async_copy")/TLOpBuilder'),
        ),
        ("semantic.operation.copy", "semantic.access", "semantic.transport_intent", "semantic.logical_domain"),
        ("SEM.DECODER.ASYNC_COPY.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.ATOMICADD.V1",
        TILELANG_REVISION,
        (_selector("ATOMICADD", "tl.tileop.atomicadd"),),
        (
            _source("tilelang/language/atomic.py", "atomic_add"),
            _source("src/op/atomic_add.cc", "TIR_REGISTER_TL_TILE_OP(AtomicAdd, atomicadd)"),
        ),
        ("semantic.operation", "semantic.access", "semantic.logical_domain"),
        ("SEM.DECODER.ATOMICADD.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.COPY.V1",
        TILELANG_REVISION,
        (_selector("COPY", "tl.tileop.copy"),),
        (
            _source("tilelang/language/copy_op.py", "copy"),
            _source("src/op/copy.cc", "TIR_REGISTER_TL_TILE_OP(Copy, copy)"),
        ),
        ("semantic.operation.copy", "semantic.access", "semantic.logical_domain"),
        ("SEM.DECODER.COPY.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.TMA_COPY.V1",
        TILELANG_REVISION,
        (_selector("TMA_COPY", "tl.tileop.tma_copy"),),
        (
            _source("tilelang/language/copy_op.py", "tma_copy"),
            _source(
                "src/op/copy.cc", 'TVM_REGISTER_OP("tl.tileop.tma_copy")/TLOpBuilder'
            ),
        ),
        (
            "semantic.operation.copy",
            "semantic.access",
            "semantic.transport_intent",
            "semantic.logical_domain",
        ),
        ("SEM.DECODER.TMA_COPY.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.FILL.V1",
        TILELANG_REVISION,
        (_selector("FILL", "tl.tileop.fill"),),
        (
            _source("tilelang/language/fill_op.py", "fill"),
            _source("src/op/fill.cc", "TIR_REGISTER_TL_TILE_OP(Fill, fill)"),
        ),
        ("semantic.operation.fill", "semantic.access", "semantic.logical_domain"),
        ("SEM.DECODER.FILL.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.GEMM.V1",
        TILELANG_REVISION,
        (_selector("GEMM", "tl.tileop.gemm"),),
        (
            _source("tilelang/language/gemm_op.py", "gemm"),
            _source("src/op/gemm.cc", "TIR_REGISTER_TL_TILE_OP(Gemm, gemm)"),
        ),
        (
            "semantic.operation.contraction",
            "semantic.access",
            "semantic.logical_domain",
            "semantic.mma_lowering_policy",
        ),
        ("SEM.DECODER.GEMM.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.WGMMA_GEMM.V1",
        TILELANG_REVISION,
        (_selector("WGMMA_GEMM", "tl.tileop.wgmma_gemm"),),
        (
            _source("tilelang/language/gemm_op.py", "wgmma_gemm"),
            _source(
                "src/op/gemm.cc", 'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")/TLOpBuilder'
            ),
        ),
        (
            "semantic.operation.contraction",
            "semantic.access",
            "semantic.logical_domain",
            "semantic.mma_lowering_policy",
        ),
        ("SEM.DECODER.WGMMA_GEMM.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
    TileLangSurface(
        "TL.SEM.REDUCE.V1",
        TILELANG_REVISION,
        (_selector("REDUCE", "tl.tileop.reduce"),),
        (
            _source("tilelang/language/reduce_op.py", "reduce"),
            _source("src/op/reduce.cc", "TIR_REGISTER_TL_TILE_OP(ReduceOp, reduce)"),
        ),
        (
            "semantic.operation.reduction",
            "semantic.access",
            "semantic.logical_domain",
        ),
        ("SEM.DECODER.REDUCE.V1",),
        FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
    ),
)


__all__ = ["STAGE_A_TILELANG_SURFACES", "TILELANG_REVISION"]
