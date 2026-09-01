"""Cost-free Work component selection for the new lowering path."""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Diagnostic
from .contracts import (
    CostBindingDescriptor,
    JsonFields,
    LogicalWorkSpec,
    PhaseTopologyCostContext,
)

_COMMON_ATTRS = (
    "tl.work.schema",
    "tl.work.dtype",
    "tl.work.source_operation_ids",
)


@dataclass(frozen=True)
class WorkComponentDescriptor:
    component_id: str
    accepted_work_schema: str
    accepted_kind: str
    required_attrs: tuple[str, ...]
    accepted_attrs: tuple[str, ...]
    logical_resources: tuple[str, ...]
    calibration_key_attrs: tuple[str, ...]
    context_fields: tuple[str, ...]
    required_attr_values: JsonFields = ()
    topology_key_fields: tuple[str, ...] = ()
    conflict_policy: str = "exclusive_component"
    composition_policy: str = "calibrated_workload_timing"

    def __post_init__(self) -> None:
        for label, value in (
            ("component_id", self.component_id),
            ("accepted_work_schema", self.accepted_work_schema),
            ("accepted_kind", self.accepted_kind),
        ):
            if type(value) is not str or not value:
                raise ValueError(f"{label} must be a non-empty string")
        for label, values in (
            ("required_attrs", self.required_attrs),
            ("accepted_attrs", self.accepted_attrs),
            ("logical_resources", self.logical_resources),
            ("calibration_key_attrs", self.calibration_key_attrs),
            ("context_fields", self.context_fields),
            ("topology_key_fields", self.topology_key_fields),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} cannot contain duplicates")
        if not self.logical_resources:
            raise ValueError("a Work component must declare logical resources")
        if not set(self.required_attrs).issubset(self.accepted_attrs):
            raise ValueError("required_attrs must be included in accepted_attrs")
        if not set(self.calibration_key_attrs).issubset(self.accepted_attrs):
            raise ValueError("calibration_key_attrs must be included in accepted_attrs")
        if self.accepted_kind not in {
            "transfer",
            "contraction",
            "pointwise",
            "reduction",
        }:
            raise ValueError(f"unknown accepted Work kind: {self.accepted_kind!r}")
        required_value_names = tuple(item[0] for item in self.required_attr_values)
        if len(required_value_names) != len(set(required_value_names)):
            raise ValueError("required_attr_values cannot contain duplicate keys")
        if not set(required_value_names).issubset(self.required_attrs):
            raise ValueError("required_attr_values must be required attrs")
        if self.conflict_policy != "exclusive_component":
            raise ValueError("unsupported component conflict policy")
        if self.composition_policy != "calibrated_workload_timing":
            raise ValueError("unsupported component composition policy")

    def accepts(self, work: LogicalWorkSpec) -> bool:
        attrs = {key for key, _value in work.attrs}
        return (
            work.schema_version == self.accepted_work_schema
            and work.kind == self.accepted_kind
            and set(self.required_attrs).issubset(attrs)
            and attrs.issubset(self.accepted_attrs)
            and all(
                dict(work.attrs).get(key) == value
                for key, value in self.required_attr_values
            )
        )

    def bind(
        self,
        *,
        phase_id: str,
        work: LogicalWorkSpec,
        topology_context: PhaseTopologyCostContext,
    ) -> CostBindingDescriptor:
        attrs = dict(work.attrs)
        missing = set(self.calibration_key_attrs) - set(attrs)
        if missing:
            raise ValueError(
                f"component {self.component_id} lacks calibration attrs {sorted(missing)}"
            )
        topology_fields = {
            "tl.topology.semantic_threads": topology_context.semantic_threads,
            "tl.topology.pipeline_stages": topology_context.pipeline_stages,
            "tl.topology.dependency_pattern": topology_context.dependency_pattern,
        }
        missing_topology = set(self.topology_key_fields) - set(topology_fields)
        if missing_topology:
            raise ValueError(
                f"component {self.component_id} lacks topology calibration fields "
                f"{sorted(missing_topology)}"
            )
        return CostBindingDescriptor(
            phase_id=phase_id,
            component_id=self.component_id,
            accepted_work_schema=self.accepted_work_schema,
            logical_resources=self.logical_resources,
            calibration_key_fields=(
                ("tl.work.kind", work.kind),
                ("tl.work.flops", work.flops),
                ("tl.work.bytes", work.bytes),
            )
            + tuple(
                (name, attrs[name]) for name in self.calibration_key_attrs
            )
            + tuple((name, topology_fields[name]) for name in self.topology_key_fields),
            context_fields=self.context_fields,
            conflict_policy=self.conflict_policy,
            composition_policy=self.composition_policy,
        )


@dataclass(frozen=True)
class ComponentSelection:
    binding: CostBindingDescriptor | None
    status: str
    diagnostics: tuple[Diagnostic, ...]

    def __post_init__(self) -> None:
        if self.status not in {"complete", "partial", "unsupported", "failed"}:
            raise ValueError(f"unknown component selection status: {self.status!r}")
        if (self.binding is not None) != (self.status == "complete"):
            raise ValueError("only a complete component selection may carry a binding")
        if (self.status == "complete") == bool(self.diagnostics):
            raise ValueError("component selection diagnostics disagree with status")


class WorkComponentRegistry:
    """Versioned registry whose selection depends only on Work kind/attrs."""

    def __init__(self) -> None:
        self._descriptors: dict[str, WorkComponentDescriptor] = {}

    def register(self, descriptor: WorkComponentDescriptor) -> None:
        if descriptor.component_id in self._descriptors:
            raise ValueError(f"duplicate Work component: {descriptor.component_id}")
        self._descriptors[descriptor.component_id] = descriptor

    def descriptors(self) -> tuple[WorkComponentDescriptor, ...]:
        return tuple(self._descriptors[key] for key in sorted(self._descriptors))

    def select(
        self,
        *,
        phase_id: str,
        work: LogicalWorkSpec,
        topology_context: PhaseTopologyCostContext,
    ) -> ComponentSelection:
        candidates = tuple(item for item in self.descriptors() if item.accepts(work))
        if len(candidates) == 1:
            try:
                return ComponentSelection(
                    candidates[0].bind(
                        phase_id=phase_id,
                        work=work,
                        topology_context=topology_context,
                    ),
                    "complete",
                    (),
                )
            except ValueError as error:
                return ComponentSelection(
                    None,
                    "partial",
                    (_diagnostic("DAG_COMPONENT_KEY_INCOMPLETE", str(error)),),
                )
        if not candidates:
            return ComponentSelection(
                None,
                "unsupported",
                (
                    _diagnostic(
                        "DAG_COMPONENT_UNREGISTERED",
                        f"no component accepts {work.schema_version}/{work.kind}",
                    ),
                ),
            )
        return ComponentSelection(
            None,
            "failed",
            (
                _diagnostic(
                    "DAG_COMPONENT_AMBIGUOUS",
                    f"multiple components accept the Work: "
                    f"{[item.component_id for item in candidates]}",
                ),
            ),
        )


def builtin_work_component_registry() -> WorkComponentRegistry:
    """Return the cost-free Stage 4 component declarations.

    These descriptors freeze Work acceptance, logical resources and key
    projection only. They contain no calibration payload or Timing.
    """

    registry = WorkComponentRegistry()
    wave_context = (
        "wave_kind",
        "physical_sm_count",
        "logical_slot_count",
        "active_physical_sms",
        "active_logical_slots",
        "resident_work_units_per_slot",
        "work_units",
        "topology",
    )
    topology_keys = (
        "tl.topology.semantic_threads",
        "tl.topology.pipeline_stages",
        "tl.topology.dependency_pattern",
    )
    transfer_attrs = (
        *_COMMON_ATTRS,
        "tl.work.engine",
        "tl.work.request_bytes",
        "tl.work.read_bytes",
        "tl.work.write_bytes",
        "tl.work.source_scope",
        "tl.work.target_scope",
        "tl.work.access_footprints",
    )
    for engine, resources in (("tma", ("tma",)), ("copy", ("memory_copy",))):
        registry.register(
            WorkComponentDescriptor(
                component_id=f"tilelang.transfer.{engine}.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="transfer",
                required_attrs=transfer_attrs,
                accepted_attrs=transfer_attrs,
                logical_resources=resources,
                calibration_key_attrs=(
                    "tl.work.dtype",
                    "tl.work.engine",
                    "tl.work.request_bytes",
                    "tl.work.source_scope",
                    "tl.work.target_scope",
                ),
                context_fields=wave_context,
                topology_key_fields=topology_keys,
                required_attr_values=(("tl.work.engine", engine),),
            )
        )
    contraction_attrs = (
        *_COMMON_ATTRS,
        "tl.work.shape",
        "tl.work.operand_dtypes",
        "tl.work.transpose_a",
        "tl.work.transpose_b",
        "tl.work.mma_variant",
        "tl.work.clear_accum",
    )
    registry.register(
        WorkComponentDescriptor(
            component_id="tilelang.contraction.tensor.v1",
            accepted_work_schema="tl.work/v1",
            accepted_kind="contraction",
            required_attrs=contraction_attrs,
            accepted_attrs=contraction_attrs,
            logical_resources=("tensor",),
            calibration_key_attrs=(
                "tl.work.dtype",
                "tl.work.shape",
                "tl.work.operand_dtypes",
                "tl.work.transpose_a",
                "tl.work.transpose_b",
                "tl.work.mma_variant",
                "tl.work.clear_accum",
            ),
            context_fields=wave_context,
            topology_key_fields=topology_keys,
        )
    )
    pointwise_attrs = (
        *_COMMON_ATTRS,
        "tl.work.domain_shape",
        "tl.work.logical_elements",
        "tl.work.expression_signature",
        "tl.work.operation_histogram",
        "tl.work.has_sfu",
        "tl.work.read_bytes",
        "tl.work.write_bytes",
        "tl.work.access_footprints",
    )
    for has_sfu, resources, suffix in (
        (False, ("scalar_cuda",), "cuda"),
        (True, ("scalar_cuda", "sfu"), "cuda_sfu"),
    ):
        registry.register(
            WorkComponentDescriptor(
                component_id=f"tilelang.pointwise.{suffix}.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="pointwise",
                required_attrs=pointwise_attrs,
                accepted_attrs=pointwise_attrs,
                logical_resources=resources,
                calibration_key_attrs=(
                    "tl.work.dtype",
                    "tl.work.logical_elements",
                    "tl.work.expression_signature",
                    "tl.work.has_sfu",
                ),
                context_fields=wave_context,
                topology_key_fields=topology_keys,
                required_attr_values=(("tl.work.has_sfu", has_sfu),),
            )
        )
    reduction_attrs = (
        *_COMMON_ATTRS,
        "tl.work.domain_shape",
        "tl.work.reduction_axis",
        "tl.work.reduced_elements",
        "tl.work.output_elements",
        "tl.work.combine_count",
        "tl.work.finalize_count",
        "tl.work.reduction_kind",
        "tl.work.clear",
    )
    registry.register(
        WorkComponentDescriptor(
            component_id="tilelang.reduction.cuda.v1",
            accepted_work_schema="tl.work/v1",
            accepted_kind="reduction",
            required_attrs=reduction_attrs,
            accepted_attrs=reduction_attrs,
            logical_resources=("scalar_cuda",),
            calibration_key_attrs=(
                "tl.work.dtype",
                "tl.work.domain_shape",
                "tl.work.reduction_axis",
                "tl.work.reduction_kind",
                "tl.work.combine_count",
                "tl.work.finalize_count",
                "tl.work.clear",
            ),
            context_fields=wave_context,
            topology_key_fields=topology_keys,
        )
    )
    return registry


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category="internal" if code.endswith("AMBIGUOUS") else "unsupported",
        stage="work_component_select",
        boundary="adapter.lowering.component_select",
    )


__all__ = [
    "ComponentSelection",
    "WorkComponentDescriptor",
    "WorkComponentRegistry",
    "builtin_work_component_registry",
]
