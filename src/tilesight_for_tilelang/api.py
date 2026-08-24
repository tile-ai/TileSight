"""Public orchestration API."""

from __future__ import annotations

from typing import Any

from .census import census_snapshot
from .ir_utils import structural_hash
from .models import IRSnapshot, Provenance
from .tilelang_decoder import decode_gemm_plan
from .tilesight_bridge import make_tilesight_arch, profile_gemm_plan


def _as_primfunc(value: Any) -> Any:
    if type(value).__name__ == "PrimFunc":
        return value
    functions = getattr(value, "functions", None)
    if functions is not None:
        primfuncs = [item for item in functions.values() if type(item).__name__ == "PrimFunc"]
        if len(primfuncs) == 1:
            return primfuncs[0]
        if len(primfuncs) != 1:
            raise ValueError(f"Expected one PrimFunc in IRModule, found {len(primfuncs)}")
    raise TypeError(f"Expected a TIRX PrimFunc or single-function IRModule, got {type(value)!r}")


def analyze_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
) -> tuple[Any, Any, Any]:
    import tilelang

    prim_func = _as_primfunc(prim_func)
    script = prim_func.script()
    provenance = Provenance(
        tilelang_version=str(getattr(tilelang, "__version__", "unknown")),
        tilelang_commit=tilelang_commit,
        target_arch=target_arch,
        checkpoint="semantic_tir",
        specialization=dict(specialization or {}),
        structural_hash=structural_hash(prim_func, script),
        source_ref=source_ref,
    )
    snapshot = IRSnapshot(
        prim_func=prim_func,
        entry_name=str(prim_func.attrs.get("global_symbol", "main")),
        provenance=provenance,
        script=script,
    )
    census = census_snapshot(snapshot)
    plan = decode_gemm_plan(snapshot, census, kernel_id=kernel_id)
    return snapshot, census, plan


def profile_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    tilesight_arch: str,
    calibration: str = "microbench",
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    strict: bool = True,
) -> tuple[Any, Any, Any, Any]:
    snapshot, census, plan = analyze_primfunc(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
    )
    arch = make_tilesight_arch(tilesight_arch, calibration=calibration)
    outcome = profile_gemm_plan(
        plan,
        arch=arch,
        arch_profile_name=f"{tilesight_arch}:{calibration}",
        strict=strict,
    )
    return snapshot, census, plan, outcome


def profile_tilelang_kernel(
    kernel: Any,
    *,
    specialization: dict[str, Any],
    kernel_id: str,
    target_arch: str,
    tilesight_arch: str,
    calibration: str = "microbench",
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    strict: bool = True,
) -> tuple[Any, Any, Any, Any]:
    prim_func = kernel.get_tir(**specialization)
    return profile_primfunc(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        tilesight_arch=tilesight_arch,
        calibration=calibration,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
        strict=strict,
    )
