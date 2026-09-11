"""Narrow compatibility boundary around version-sensitive TileLang APIs."""

from __future__ import annotations

from typing import Any


def semantic_cuda_arch(arch: str) -> str:
    """Return the base SM token used by TileLang's semantic GEMM queries.

    CUDA's ``a``/``f`` suffixes control code-generation compatibility. TileLang's
    GEMM instruction selection and warp partitioning depend on the base compute
    capability, and TileLang 0.1.12's TVM-FFI can crash while destroying a
    feature-suffixed Target object.
    """

    if arch.startswith("sm_") and arch.endswith(("a", "f")):
        return arch[:-1]
    return arch


def get_tileop_builder(call: Any) -> Any | None:
    """Return TileLang's registered builder for a tile-op call, when present."""

    return call.op.get_attr("TLOpBuilder")


def build_tileop(call: Any) -> Any:
    """Materialize a typed TileLang tile-op object from a TIRX call."""

    builder = get_tileop_builder(call)
    if builder is None:
        raise LookupError(f"{getattr(call.op, 'name', call.op)} has no TLOpBuilder")
    return builder(call.args, call.annotations)


def select_gemm_instruction(gemm: Any, thread_count: int, target: Any) -> str:
    """Use the same target-dependent instruction selection as TileLang lowering."""

    selector = getattr(gemm, "_select_gemm_instruction", None)
    if callable(selector):
        return str(selector(thread_count, target))

    # Compatibility fallback for TileLang revisions that expose only explicit
    # variant flags. Generic GEMM in those revisions lowers through cuda.mma.
    if bool(getattr(gemm, "isTcgen05", False)):
        return "cuda.tcgen05"
    if bool(getattr(gemm, "isWgmma", False)):
        return "cuda.wgmma"
    return "cuda.mma"


def tilesight_mma_type(instruction: str) -> str:
    """Translate a TileLang instruction key to TileSight's model vocabulary."""

    mapping = {
        "cuda.mma": "wmma",
        "cuda.wgmma": "wgmma",
        "cuda.tcgen05": "utcmma_cta1",
    }
    if instruction not in mapping:
        raise ValueError(f"TileSight GEMM model does not support {instruction!r}")
    return mapping[instruction]
