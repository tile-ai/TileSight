"""High-level TIR snapshot, census and semantic extraction; no compilation."""
from __future__ import annotations
from typing import Any, Literal
from tilesight_for_tilelang.model.frontend.census import census_snapshot
from tilesight_for_tilelang.model.frontend.ir import structural_hash
from tilesight_for_tilelang.model.frontend.occurrence import OccurrenceIndex
from tilesight_for_tilelang.contracts.core import IRSnapshot, Provenance

def _as_primfunc(value: Any) -> Any:
    if type(value).__name__ == "PrimFunc":
        return value
    functions = getattr(value, "functions", None)
    if functions is not None:
        primfuncs = [
            item for item in functions.values() if type(item).__name__ == "PrimFunc"
        ]
        if len(primfuncs) == 1:
            return primfuncs[0]
        raise ValueError(
            f"Expected one PrimFunc in IRModule, found {len(primfuncs)}; "
            "select the PrimFunc explicitly"
        )
    raise TypeError(
        f"Expected a TIRX PrimFunc or single-function IRModule, got {type(value)!r}"
    )


def _snapshot_and_census(
    prim_func: Any,
    *,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    occurrence_index: OccurrenceIndex | None = None,
) -> tuple[Any, Any]:
    import tilelang

    prim_func = _as_primfunc(prim_func)
    script = prim_func.script()
    snapshot = IRSnapshot(
        prim_func=prim_func,
        entry_name=str(prim_func.attrs.get("global_symbol", "main")),
        provenance=Provenance(
            tilelang_version=str(getattr(tilelang, "__version__", "unknown")),
            tilelang_commit=tilelang_commit,
            target_arch=target_arch,
            checkpoint="semantic_tir",
            specialization=dict(specialization or {}),
            structural_hash=structural_hash(prim_func, script),
            source_ref=source_ref,
        ),
        script=script,
    )
    return snapshot, census_snapshot(snapshot, occurrence_index=occurrence_index)


def analyze_semantic_primfunc_vnext(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    extern_mode: Literal["audit", "strict"] = "audit",
) -> tuple[Any, Any, Any]:
    """Build the validated Semantic Fact IR without invoking a legacy projector."""

    from tilesight_for_tilelang.model.semantics.extract import extract_semantic_analysis_bundle

    prim_func = _as_primfunc(prim_func)
    occurrence_index = OccurrenceIndex(prim_func.body)
    occurrence_index.require_bounded_expression_uses()
    snapshot, census = _snapshot_and_census(
        prim_func,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
        occurrence_index=occurrence_index,
    )
    bundle = extract_semantic_analysis_bundle(
        snapshot,
        census,
        kernel_id=kernel_id,
        extern_mode=extern_mode,
        occurrence_index=occurrence_index,
    )
    return snapshot, census, bundle

__all__ = ["analyze_semantic_primfunc_vnext"]
