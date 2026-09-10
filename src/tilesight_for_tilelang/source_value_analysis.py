"""Project required quantities onto the existing model-facing semantic tree.

Original expressions and operations are retained, including every charged load
and arithmetic operation. Only quantity fields and predicate evidence change.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from .source_dag import assess_periodic_readiness, assess_source_dag
from .workload_values import SourceValueError, WorkloadValueResolver, parse_input_values


@dataclass(frozen=True)
class QuantityResolution:
    fact_id: str
    field: str
    region_id: str
    expression_id: str | None
    original_value: Any
    selected_value: Any
    selection_policy: str
    lower: int | float | None = None
    upper: int | float | None = None
    evidence_ids: tuple[str, ...] = ()
    input_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkloadValueAnalysis:
    schema_version: str
    original_digest: str
    model_digest: str
    inputs: tuple[dict[str, Any], ...]
    resolutions: tuple[QuantityResolution, ...]
    assumptions: tuple[str, ...]

    def payload(self):
        return asdict(self)


def prepare_source_values(source, parameters: Mapping[str, Any], input_values=None):
    """Return model view, bindings and reproducible evidence; never mutate source."""
    from .schedule_resolver import resolve_schedule

    original = source.bundle.semantic
    parameters, tensors, inputs = parse_input_values(original, parameters, input_values)
    resolver = WorkloadValueResolver(original, parameters, tensors)
    resolutions = []
    assumptions = []
    known_conditions = {}
    ancestors = resolver.ancestors

    def enabled(region):
        for control in original.controls:
            truth = known_conditions.get(control.id)
            if truth is None:
                continue
            inactive = control.false_region_id if truth else control.true_region_id
            if inactive in ancestors.get(region, set()):
                return False
        return True

    def needs_uniform_input_condition(expression_id):
        """A read-only external selector at invariant indices is not divergence.

        This proof deliberately excludes per-lane, loop-varying and mutable
        predicates; their existing participation/bounded-work policies remain.
        """
        dependencies = resolver.values.value_dependencies(expression_id)
        if any(
            "bound_axis_fact_id" in resolver.expressions[ref].source.details
            or resolver.expressions[ref].expression_class == "unknown"
            for ref in dependencies
        ):
            return False
        if any(
            set(call.result_expr_ids) & set(dependencies)
            and not set(call.effect_set).issubset({"pure_arithmetic", "conversion"})
            for call in original.calls
        ):
            return False
        leaves = [
            resolver.accesses[e.access_leaf_id]
            for ref in dependencies
            if (e := resolver.expressions[ref]).access_leaf_id
        ]
        if not leaves:
            return False
        for access in leaves:
            buffer = resolver.buffers[access.buffer_id]
            if "parameter_index" not in buffer.source.details:
                return False
            if any(
                a.buffer_id == buffer.id and a.access_kind != "read"
                for a in original.accesses
            ):
                return False
            for index_id in access.index_root_ids:
                for ref in resolver.values.value_dependencies(index_id):
                    expr = resolver.expressions[ref]
                    if (
                        expr.access_leaf_id
                        or "bound_axis_fact_id" in expr.source.details
                    ):
                        return False
        return True

    for control in sorted(
        original.controls, key=lambda c: resolver.preorder.get(c.region_id, 0)
    ):
        if (
            control.kind != "conditional_branch"
            or not control.condition_expr_id
            or not enabled(control.region_id)
        ):
            continue
        value = resolver.evaluate(control.condition_expr_id, control.region_id)
        if value.exact is None and needs_uniform_input_condition(
            control.condition_expr_id
        ):
            missing = [
                name
                for name in value.inputs
                if name not in parameters
                and not any(
                    b.name == name and b.id in tensors for b in original.buffers
                )
            ]
            raise SourceValueError(
                "SOURCE_INPUT_REQUIRED" if missing else "SOURCE_VALUE_UNSUPPORTED",
                "uniform external branch selector must be resolved before modeling mutually exclusive work",
                fact_id=control.id,
                region_id=control.region_id,
                expression_id=control.condition_expr_id,
                required_inputs=missing,
                evidence_ids=value.facts,
                reason=value.reason,
            )
        if value.exact is not None:
            known_conditions[control.id] = bool(value.exact)
            resolutions.append(
                QuantityResolution(
                    control.id,
                    "condition",
                    control.region_id,
                    control.condition_expr_id,
                    None,
                    bool(value.exact),
                    "exact",
                    value.lower,
                    value.upper,
                    value.facts,
                    value.inputs,
                )
            )

    def quantity(fact, field, raw, expr_id, region):
        if type(raw) is int:
            return raw
        if not enabled(region):
            selected, proof, policy = 0, None, "inactive_region"
        elif expr_id:
            selected, proof, policy = resolver.require_count(expr_id, region)
        else:
            raise SourceValueError(
                "SOURCE_VALUE_UNSUPPORTED",
                "required quantity lacks expression identity; re-extract TIR",
                fact_id=fact.id,
                field=field,
                region_id=region,
                original_value=raw,
            )
        resolutions.append(
            QuantityResolution(
                fact.id,
                field,
                region,
                expr_id,
                raw,
                selected,
                policy,
                None if proof is None else proof.lower,
                None if proof is None else proof.upper,
                () if proof is None else proof.facts,
                () if proof is None else proof.inputs,
            )
        )
        if policy == "maximum_workload":
            assumptions.append(
                f"{fact.id}.{field}: use finite workload upper bound {selected}; not an observed execution count"
            )
        return selected

    loops_by_axis = {loop.axis_id: loop for loop in original.loops if loop.axis_id}
    domains_by_id = {d.id: d for d in original.domains}
    axis_use_regions = {}
    for operation in original.operations:
        if operation.domain_id in domains_by_id:
            for axis_id in domains_by_id[operation.domain_id].axis_ids:
                axis_use_regions.setdefault(axis_id, set()).add(operation.region_id)
    axes = []
    for axis in original.axes:
        loop = loops_by_axis.get(axis.id)
        region = (
            loop.region_id
            if loop
            else axis.source.details.get("quantity_region_id", original.root_region_id)
        )
        if loop is None and len(axis_use_regions.get(axis.id, ())) == 1:
            region = next(iter(axis_use_regions[axis.id]))
        expression_id = (
            loop.trip_count_expr_id
            if loop
            else axis.source.details.get("extent_expr_id")
        )
        extent = quantity(axis, "extent", axis.extent, expression_id, region)
        details = dict(axis.source.details)
        start = details.get("axis_min")
        if start is not None and type(start) is not int:
            expr_id = details.get("axis_min_expr_id")
            value = resolver.evaluate(expr_id, region) if expr_id else None
            if value is None or type(value.exact) is not int:
                raise SourceValueError(
                    "SOURCE_VALUE_UNSUPPORTED",
                    "loop origin must be exact",
                    fact_id=axis.id,
                    expression_id=expr_id,
                )
            details["axis_min"] = value.exact
            resolutions.append(
                QuantityResolution(
                    axis.id,
                    "axis_min",
                    region,
                    expr_id,
                    start,
                    value.exact,
                    "exact",
                    value.lower,
                    value.upper,
                    value.facts,
                    value.inputs,
                )
            )
        axes.append(
            replace(axis, extent=extent, source=replace(axis.source, details=details))
        )
        # Outer axes are available at the next use, by fact identity.
        resolver.axes[axis.id] = axes[-1]
    axis_by_id = {a.id: a for a in axes}
    loops = []
    for loop in original.loops:
        if loop.axis_id:
            count = axis_by_id[loop.axis_id].extent
        else:
            count = quantity(
                loop,
                "trip_count",
                loop.trip_count,
                loop.trip_count_expr_id,
                loop.region_id,
            )
        loops.append(replace(loop, trip_count=count, trip_count_expr_id=None))
        if loop.exit_control_ids:
            assumptions.append(
                f"{loop.id}: model at most {count} iterations; early exits are not used to reduce workload"
            )
    domains = tuple(
        replace(d, shape=tuple(axis_by_id[a].extent for a in d.axis_ids))
        if len(d.shape) == len(d.axis_ids)
        else d
        for d in original.domains
    )
    buffers = []
    for buffer in original.buffers:
        refs = buffer.source.details.get("shape_expr_ids", ())
        shape = tuple(
            quantity(
                buffer,
                f"shape[{i}]",
                n,
                refs[i] if i < len(refs) else None,
                original.root_region_id,
            )
            for i, n in enumerate(buffer.shape)
        )
        if buffer.id in tensors and shape != tensors[buffer.id].shape:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "resolved tensor shape conflicts with explicit contents",
                input=buffer.name,
            )
        buffers.append(replace(buffer, shape=shape))
    accesses = []
    for access in original.accesses:
        refs = access.source.details.get("region_shape_expr_ids", ())
        owner = resolver.operation_by_access.get(access.id)
        region = owner.region_id if owner else original.root_region_id
        shape = tuple(
            quantity(
                access,
                f"region_shape[{i}]",
                n,
                refs[i] if i < len(refs) else None,
                region,
            )
            for i, n in enumerate(access.region_shape)
        )
        accesses.append(replace(access, region_shape=shape))
    launch = original.launch
    if launch:
        dimensions = {}
        for field, prefix in (("grid", "blockIdx."), ("block", "threadIdx.")):
            dims = []
            for i, (suffix, current) in enumerate(zip("xyz", getattr(launch, field))):
                matches = [a.extent for a in axes if a.binding_tag == prefix + suffix]
                if len(set(matches)) > 1:
                    raise SourceValueError(
                        "SOURCE_VALUE_UNSUPPORTED",
                        "multiple incompatible launch domains",
                        fact_id=launch.id,
                    )
                dims.append(
                    matches[0]
                    if matches
                    else quantity(
                        launch, f"{field}[{i}]", current, None, original.root_region_id
                    )
                )
            dimensions[field] = tuple(dims)
        launch = replace(launch, **dimensions)
    controls = tuple(
        replace(
            c,
            source=replace(
                c.source,
                details={
                    **dict(c.source.details),
                    "workload_condition_truth": known_conditions[c.id],
                },
            ),
        )
        if c.id in known_conditions
        else c
        for c in original.controls
    )
    regions = tuple(
        replace(
            r,
            source=replace(
                r.source,
                details={
                    **dict(r.source.details),
                    "workload_value_schema": "1",
                    "workload_input_values": {
                        entry["name"]: entry.get("description", entry.get("value"))
                        for entry in inputs
                    },
                    "workload_parameters": {
                        k: v
                        for k, v in parameters.items()
                        if type(v) in (int, float, bool, str)
                    },
                },
            ),
        )
        if r.id == original.root_region_id
        else r
        for r in original.regions
    )
    semantic = replace(
        original,
        axes=tuple(axes),
        loops=tuple(loops),
        domains=domains,
        buffers=tuple(buffers),
        accesses=tuple(accesses),
        launch=launch,
        controls=controls,
        regions=regions,
    )
    bundle = resolve_schedule(
        replace(source.bundle, semantic=semantic, resolved_schedule=None)
    )
    model = replace(
        source,
        bundle=bundle,
        assessment=assess_source_dag(bundle),
        periodic_readiness=assess_periodic_readiness(bundle),
    )
    analysis = WorkloadValueAnalysis(
        "workload-value-analysis/v1",
        source.assessment.bundle_digest,
        model.assessment.bundle_digest,
        inputs,
        tuple(resolutions),
        tuple(dict.fromkeys(assumptions)),
    )
    return replace(model, quantity_context=analysis), parameters, analysis


__all__ = ["QuantityResolution", "WorkloadValueAnalysis", "prepare_source_values"]
