"""Public Python/TIR-only entry into the official TileSight H200 models."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .backends.tilesight_h200 import (
    CompositeContractEvidence,
    CompositeLatencyEvidence,
    SourceNativeLatencyProjection,
    TileSightCompositeProjection,
    TileSightPeriodicProjection,
    model_source_composite,
    model_source_native_latency,
    schedule_source_dag,
)
from .entry import resolve_kernel_entry
from .models import KernelEntry
from .source_dag import SourceDAG, build_source_dag
from .source_regions import (
    ExecutionRegionPlan,
    SourceBindingContext,
    build_execution_region_plan,
    build_source_binding_context,
)

SOURCE_PROFILE_SCHEMA_VERSION = "tilesight-tilelang-source-profile/v1"
SourceProfileStatus = Literal[
    "complete", "semantic_incomplete", "projection_unsupported"
]


@dataclass(frozen=True)
class SourceTileSightProfile:
    status: SourceProfileStatus
    entry: dict[str, Any]
    source_dag: SourceDAG
    periodic: TileSightPeriodicProjection
    native: SourceNativeLatencyProjection
    composite: TileSightCompositeProjection
    binding_context: SourceBindingContext | None = None
    execution_region_plan: ExecutionRegionPlan | None = None

    def payload(self) -> dict[str, Any]:
        semantic = self.source_dag.bundle.semantic
        return {
            "schema_version": SOURCE_PROFILE_SCHEMA_VERSION,
            "status": self.status,
            "entry": self.entry,
            "semantic_summary": {
                "operations": len(semantic.operations),
                "accesses": len(semantic.accesses),
                "loops": len(semantic.loops),
                "phases": self.source_dag.assessment.phase_count,
                "dependencies": self.source_dag.assessment.dependency_count,
                "carries": self.source_dag.assessment.carry_count,
                "pipeline_buffers": self.source_dag.assessment.pipeline_buffer_count,
                "periodic_regions": self.source_dag.assessment.periodic_region_count,
            },
            "source_dag": asdict(self.source_dag.assessment),
            "source_binding_context": (
                None if self.binding_context is None else asdict(self.binding_context)
            ),
            "execution_region_plan": (
                None
                if self.execution_region_plan is None
                else asdict(self.execution_region_plan)
            ),
            "tilesight_periodic": self.periodic.payload(),
            "tilesight_native_latency": self.native.payload(),
            "tilesight_composite": self.composite.payload(),
            "results": {
                "periodic_ii": [
                    {
                        "annotation_id": item.annotation_id,
                        "best_s": item.best_ii_s,
                        "worst_s": item.worst_ii_s,
                        "owner": "tilesight.periodic_schedule.schedule_periodic_dag",
                    }
                    for item in self.periodic.loops
                ],
                "kernel_body_latency": {
                    "seconds": (
                        None
                        if self.native.periodic_best_order is None
                        else self.native.periodic_best_order.kernel_body_s
                    ),
                    "periodic_best_order_s": (
                        None
                        if self.native.periodic_best_order is None
                        else self.native.periodic_best_order.kernel_body_s
                    ),
                    "periodic_worst_order_s": (
                        None
                        if self.native.periodic_worst_order is None
                        else self.native.periodic_worst_order.kernel_body_s
                    ),
                    "ordered_range_s": self.native.ordered_range_s,
                    "owner": (
                        None
                        if self.native.periodic_best_order is None
                        else self.native.periodic_best_order.official_callable
                    ),
                    "status": self.native.status,
                    "reason": self.native.reason,
                },
            },
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def profile_source_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    model_parameters: Mapping[str, Any],
    specialization: Mapping[str, Any] | None = None,
    source_ref: str | None = None,
    tilesight_source_root: str | None = None,
    runtime_arguments: tuple[Any, ...] = (),
) -> SourceTileSightProfile:
    """Profile one PrimFunc without compiling or querying a CUDA device."""

    source = build_source_dag(
        prim_func,
        kernel_id=kernel_id,
        specialization=dict(specialization or {}),
        source_ref=source_ref,
    )
    binding_context = build_source_binding_context(
        source,
        scalar_parameters=model_parameters,
        runtime_arguments=runtime_arguments,
        prim_func=prim_func,
    )
    buffer_shape_overrides = {
        item.buffer_fact_id: item.shape for item in binding_context.buffer_shapes
    }
    scalar_buffer_values = {
        item.buffer_fact_id: int(item.value)
        for item in binding_context.scalar_buffer_values
    }
    periodic = schedule_source_dag(
        source,
        source_root=tilesight_source_root,
        parameter_bindings=dict(model_parameters),
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    execution_region_plan = build_execution_region_plan(
        source,
        parameter_bindings=dict(model_parameters),
        scalar_buffer_values=scalar_buffer_values,
        lift_periodic_axes=periodic.status == "complete",
    )
    native = model_source_native_latency(
        source,
        source_root=tilesight_source_root,
        parameter_bindings=dict(model_parameters),
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
        periodic_projection=periodic,
        execution_region_plan=execution_region_plan,
    )
    execution_region_plan = (
        native.effective_execution_region_plan or execution_region_plan
    )
    declared_scenarios = tuple(
        item.buffer_fact_id
        for item in binding_context.scalar_buffer_values
        if item.fidelity == "declared_scenario"
    )
    if declared_scenarios:
        native = replace(
            native,
            assumptions=(
                *native.assumptions,
                "source integer-buffer values use the declared Python workload scenario: "
                + ", ".join(declared_scenarios),
            ),
        )
    try:
        composite = model_source_composite(
            source,
            source_root=tilesight_source_root,
            model_parameters=model_parameters,
        )
    except Exception as error:  # noqa: BLE001 - comparison-only third-party boundary
        contract = CompositeContractEvidence(
            "comparison.unavailable",
            False,
            (),
            (),
            (),
            reason=str(error),
        )
        composite = TileSightCompositeProjection(
            native.upstream_revision,
            native.architecture,
            "unsupported",
            CompositeLatencyEvidence(
                "comparison.unavailable",
                "unsupported",
                contract,
                (),
                reason=str(error),
            ),
        )
    if source.assessment.status != "complete":
        status = "semantic_incomplete"
    elif native.status != "complete":
        status = "projection_unsupported"
    else:
        status = "complete"
    return SourceTileSightProfile(
        status=status,
        entry={
            "kernel_id": kernel_id,
            "source_ref": source_ref,
            "model_parameters": dict(model_parameters),
            "specialization": dict(specialization or {}),
        },
        source_dag=source,
        periodic=periodic,
        native=native,
        composite=composite,
        binding_context=binding_context,
        execution_region_plan=execution_region_plan,
    )


def profile_source_file(
    file: str | Path,
    *,
    function: str,
    factory_args: Mapping[str, Any],
    specialization: Mapping[str, Any] | None = None,
    prim_func_name: str | None = None,
    kernel_id: str | None = None,
    tilesight_source_root: str | None = None,
) -> SourceTileSightProfile:
    """Load ``FILE:FUNCTION``, call ``get_tir()``, and run the source-only path."""

    entry = KernelEntry(
        file=str(Path(file).expanduser().resolve()),
        function=function,
        factory_args=dict(factory_args),
        specialization=dict(specialization or {}),
        prim_func_name=prim_func_name,
    )
    resolved = resolve_kernel_entry(entry)
    profile = profile_source_primfunc(
        resolved.prim_func,
        kernel_id=kernel_id or function,
        model_parameters=entry.factory_args,
        specialization=entry.specialization,
        source_ref=resolved.artifact.canonical_file,
        tilesight_source_root=tilesight_source_root,
    )
    return SourceTileSightProfile(
        status=profile.status,
        entry={
            **asdict(resolved.artifact),
            "factory_args": dict(entry.factory_args),
            "specialization": dict(entry.specialization),
        },
        source_dag=profile.source_dag,
        periodic=profile.periodic,
        native=profile.native,
        composite=profile.composite,
        binding_context=profile.binding_context,
        execution_region_plan=profile.execution_region_plan,
    )


__all__ = [
    "SOURCE_PROFILE_SCHEMA_VERSION",
    "SourceTileSightProfile",
    "profile_source_file",
    "profile_source_primfunc",
]
