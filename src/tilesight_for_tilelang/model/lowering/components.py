"""Cost-free Work component selection for the new lowering path."""

from __future__ import annotations

from dataclasses import dataclass

from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.work import (
    AccessProjectionSet,
    CostBindingDescriptor,
    JsonFields,
    PhaseTopologyCostContext,
    PhaseWorkProjection,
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
    required_facets: tuple[str, ...] = ("compute",)
    consumed_access_scopes: tuple[str, ...] = ()
    facet_calibration_key_fields: tuple[str, ...] = ()
    required_attr_values: JsonFields = ()
    topology_key_fields: tuple[str, ...] = ()
    conflict_policy: str = "exclusive_component"
    composition_policy: str = "calibrated_workload_timing"
    calibration_model_kind: str | None = None
    projects_access_services: bool = False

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
            ("required_facets", self.required_facets),
            ("consumed_access_scopes", self.consumed_access_scopes),
            ("facet_calibration_key_fields", self.facet_calibration_key_fields),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} cannot contain duplicates")
        if not self.logical_resources:
            raise ValueError("a Work component must declare logical resources")
        if not self.required_facets or not set(self.required_facets).issubset(
            {"compute", "access"}
        ):
            raise ValueError(
                "required_facets must name facets with implemented cost projection"
            )
        if not set(self.required_attrs).issubset(self.accepted_attrs):
            raise ValueError("required_attrs must be included in accepted_attrs")
        if not set(self.calibration_key_attrs).issubset(self.accepted_attrs):
            raise ValueError("calibration_key_attrs must be included in accepted_attrs")
        supported_facet_fields = {
            "tl.work.request_bytes",
            "tl.work.read_bytes",
            "tl.work.write_bytes",
            "tl.work.source_scope",
            "tl.work.target_scope",
            "tl.work.access_footprints",
        }
        if not set(self.facet_calibration_key_fields).issubset(supported_facet_fields):
            raise ValueError("unknown facet calibration key field")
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
        if self.calibration_model_kind is not None and self.calibration_model_kind not in {
            "tensor_workload",
            "transfer_bandwidth",
            "pointwise_operation_mix",
            "reduction_workload",
        }:
            raise ValueError("unsupported component calibration model kind")

    def accepts(self, projection: PhaseWorkProjection) -> bool:
        work = projection.work
        attrs = {key for key, _value in work.attrs}
        access_facets = projection.facet_alternatives("access")
        access_values = tuple(
            item.value
            for item in access_facets
            if isinstance(item.value, AccessProjectionSet)
        )
        observed_scopes = {
            scope for value in access_values for scope in value.access_scopes
        }
        required_access_is_uniform = (
            "access" not in self.required_facets
            and not self.projects_access_services
        ) or (
            len(access_facets) == len(projection.alternatives)
            and all(item.status == "complete" for item in access_facets)
            and len(access_values) == len(access_facets)
            and len(set(access_values)) == 1
        )
        access_scope_facts_are_total = len(access_facets) == len(
            projection.alternatives
        ) and len(access_values) == len(access_facets)
        synchronization_facets = projection.facet_alternatives("synchronization")
        synchronization_is_consumed = not synchronization_facets
        return (
            work.schema_version == self.accepted_work_schema
            and work.kind == self.accepted_kind
            and set(self.required_facets).issubset(projection.complete_facets)
            and required_access_is_uniform
            and access_scope_facts_are_total
            and observed_scopes.issubset(self.consumed_access_scopes)
            and synchronization_is_consumed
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
        projection: PhaseWorkProjection,
        topology_context: PhaseTopologyCostContext,
    ) -> CostBindingDescriptor:
        work = projection.work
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
        facet_fields: dict[str, object] = {}
        projected_resources: list[str] = list(self.logical_resources)
        if work.kind == "pointwise":
            signature = attrs.get("tl.work.expression_signature", ())
            has_sfu_operations = any(item[0] == "sfu" for item in signature)
            has_cuda_operations = any(item[0] != "sfu" for item in signature)
            projected_resources = [
                resource
                for resource in projected_resources
                if (resource != "sfu" or has_sfu_operations)
                and (resource != "scalar_cuda" or has_cuda_operations)
            ]
            if not projected_resources:
                # A semantically empty pointwise phase still needs one finite
                # scheduling resource; ordinary stores are classified below.
                projected_resources = ["scalar_cuda"]
        dynamic_facet_fields: tuple[str, ...] = ()
        if self.facet_calibration_key_fields or self.projects_access_services:
            access_facets = projection.facet_alternatives("access")
            access_values = tuple(
                item.value
                for item in access_facets
                if item.status == "complete"
                and isinstance(item.value, AccessProjectionSet)
            )
            if (
                len(access_values) != len(projection.alternatives)
                or len(set(access_values)) != 1
            ):
                raise ValueError("access facet is not complete and uniform")
            access = access_values[0]
            assert access.read_bytes is not None and access.write_bytes is not None
            footprints = access.access_footprints
            source_scopes = {
                record[1]
                for record in footprints
                if record[0] in {"read", "read_write", "atomic"}
            }
            target_scopes = {
                record[1]
                for record in footprints
                if record[0] in {"write", "read_write", "atomic"}
            }
            needs_source_target = bool(
                {"tl.work.source_scope", "tl.work.target_scope"}
                & set(self.facet_calibration_key_fields)
            )
            if needs_source_target and (
                len(source_scopes) != 1 or len(target_scopes) != 1
            ):
                raise ValueError(
                    "transfer access requires one source and one target scope"
                )
            facet_fields = {
                "tl.work.request_bytes": max(access.read_bytes, access.write_bytes),
                "tl.work.read_bytes": access.read_bytes,
                "tl.work.write_bytes": access.write_bytes,
                "tl.work.access_footprints": footprints,
            }
            if len(source_scopes) == 1:
                facet_fields["tl.work.source_scope"] = next(iter(source_scopes))
            if len(target_scopes) == 1:
                facet_fields["tl.work.target_scope"] = next(iter(target_scopes))
            if self.projects_access_services:
                for direction, scope, _dtype, _amount in footprints:
                    resource_prefix = (
                        "hbm"
                        if scope == "global"
                        else "smem"
                        if scope in {"shared", "dynamic_shared"}
                        else None
                    )
                    if resource_prefix is None or direction == "atomic":
                        continue
                    if direction in {"read", "read_write"}:
                        projected_resources.append(f"{resource_prefix}_read")
                    if direction in {"write", "read_write"}:
                        projected_resources.append(f"{resource_prefix}_write")
                if len(projected_resources) > len(self.logical_resources):
                    dynamic_facet_fields = (
                        "tl.work.read_bytes",
                        "tl.work.write_bytes",
                        "tl.work.access_footprints",
                    )
            if (
                work.kind == "transfer"
                and work.bytes != facet_fields["tl.work.request_bytes"]
            ):
                raise ValueError("transfer Work bytes disagree with access facet")
        return CostBindingDescriptor(
            phase_id=projection.phase_id,
            component_id=self.component_id,
            accepted_work_schema=self.accepted_work_schema,
            logical_resources=tuple(dict.fromkeys(projected_resources)),
            calibration_key_fields=(
                ("tl.work.kind", work.kind),
                ("tl.work.flops", work.flops),
                ("tl.work.bytes", work.bytes),
            )
            + tuple((name, attrs[name]) for name in self.calibration_key_attrs)
            + tuple(
                (name, facet_fields[name]) for name in self.facet_calibration_key_fields
            )
            + tuple((name, facet_fields[name]) for name in dynamic_facet_fields)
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
    """Versioned registry over canonical compute, facet, and topology facts."""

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
        projection: PhaseWorkProjection,
        topology_context: PhaseTopologyCostContext,
    ) -> ComponentSelection:
        candidates = tuple(
            item for item in self.descriptors() if item.accepts(projection)
        )
        if len(candidates) == 1:
            try:
                return ComponentSelection(
                    candidates[0].bind(
                        projection=projection,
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
                        f"no component accepts {projection.work.schema_version}/"
                        f"{projection.work.kind} and its access services",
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
                ),
                facet_calibration_key_fields=(
                    "tl.work.request_bytes",
                    "tl.work.source_scope",
                    "tl.work.target_scope",
                ),
                context_fields=wave_context,
                required_facets=("compute", "access"),
                consumed_access_scopes=(
                    "global",
                    "shared",
                    "dynamic_shared",
                    "local",
                    "fragment",
                ),
                topology_key_fields=topology_keys,
                required_attr_values=(("tl.work.engine", engine),),
                calibration_model_kind="transfer_bandwidth",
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
            consumed_access_scopes=(
                "shared",
                "dynamic_shared",
                "local",
                "fragment",
            ),
            topology_key_fields=topology_keys,
            calibration_model_kind="tensor_workload",
        )
    )
    pointwise_attrs = (
        *_COMMON_ATTRS,
        "tl.work.domain_shape",
        "tl.work.logical_elements",
        "tl.work.expression_signature",
        "tl.work.operation_histogram",
        "tl.work.has_sfu",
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
                accepted_attrs=(
                    *pointwise_attrs,
                    "tl.work.expression_reuse_policy",
                    "tl.work.expression_reuse_map",
                    "tl.work.expression_reuse_assumption",
                ),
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
                required_facets=("compute",),
                consumed_access_scopes=(
                    "global",
                    "shared",
                    "dynamic_shared",
                    "local",
                    "fragment",
                    "scalar_state",
                ),
                projects_access_services=True,
                calibration_model_kind="pointwise_operation_mix",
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
            consumed_access_scopes=(
                "shared",
                "dynamic_shared",
                "local",
                "fragment",
            ),
            topology_key_fields=topology_keys,
            calibration_model_kind="reduction_workload",
        )
    )
    return registry


def consumed_access_scopes_by_work_kind(
    registry: WorkComponentRegistry,
) -> dict[str, frozenset[str]]:
    """Derive each Work kind's closed access service set from its components.

    All variants of one Work kind must advertise the same closure.  This keeps
    production selection and offline audit gates on one executable policy.
    """

    observed: dict[str, set[frozenset[str]]] = {}
    for descriptor in registry.descriptors():
        observed.setdefault(descriptor.accepted_kind, set()).add(
            frozenset(descriptor.consumed_access_scopes)
        )
    disagreements = {
        kind: values for kind, values in observed.items() if len(values) != 1
    }
    if disagreements:
        raise ValueError(
            "components of one Work kind disagree on consumed access scopes: "
            f"{sorted(disagreements)}"
        )
    return {kind: next(iter(values)) for kind, values in observed.items()}


def calibration_contract_for_component(component_id: str) -> str | None:
    """Return the production cost contract owned by a builtin descriptor."""

    matches = tuple(
        item
        for item in builtin_work_component_registry().descriptors()
        if item.component_id == component_id
    )
    if len(matches) != 1:
        raise KeyError(component_id)
    return matches[0].calibration_model_kind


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
    "calibration_contract_for_component",
    "consumed_access_scopes_by_work_kind",
]
