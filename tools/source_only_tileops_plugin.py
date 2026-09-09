"""Temporary read-only TileOps source-DAG census probe.

This file lives outside the repository under test.  It replaces only the
observation callback of the existing TileOps pytest interception plugin; it
does not alter adapter routing or TileOps code.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace
from typing import Any

import pytest


def _structured(value: Any, *, base: Any) -> Any:
    """Serialize typed evidence without collapsing nested dataclasses to repr."""

    if is_dataclass(value) and not isinstance(value, type):
        return base._json_value(asdict(value))
    return base._json_value(value)


def _evidence_digest(value: Any, *, base: Any) -> str:
    payload = _structured(value, base=base)
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _diagnostics(value: Any) -> list[dict[str, Any]]:
    result = []
    for item in value or ():
        result.append(
            {
                "code": getattr(item, "code", None),
                "boundary": getattr(item, "boundary", None),
                "message": getattr(item, "message", str(item))[:800],
            }
        )
    return result


def _execution_plan_record(plan: Any, *, base: Any) -> dict[str, Any]:
    """Serialize the exact plan used by native lowering."""

    return {
        "root_region_id": plan.root_region_id,
        "finite_region_axis_ids": list(plan.finite_region_axis_ids),
        "periodic_axis_ids": list(plan.periodic_axis_ids),
        "multiplicity_entry_ids": list(plan.multiplicity_entry_ids),
        "multiplicity_digest": plan.multiplicity_digest,
        "topology_expected_fact_ids": list(plan.topology_expected_fact_ids),
        "topology_disposition_ids": [
            item.source_fact_id for item in plan.topology
        ],
        "topology_digest": plan.topology_digest,
        "plan_digest": plan.digest(),
        "nodes": [_structured(item, base=base) for item in plan.nodes],
        "topology": [_structured(item, base=base) for item in plan.topology],
        "segments": [_structured(item, base=base) for item in plan.segments],
        "scenarios": [_structured(item, base=base) for item in plan.scenarios],
        "serial_policy_reasons": list(plan.serial_policy_reasons),
        "persistent_policy": plan.persistent_policy,
        "persistent_policy_evidence_ids": list(
            plan.persistent_policy_evidence_ids
        ),
        "persistent_policy_reason": plan.persistent_policy_reason,
    }


def _probe_cost_readiness(
    source: Any,
    *,
    parameter_bindings: dict[str, Any],
    base: Any,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Observe downstream cost closure even when only periodicity is absent.

    This is deliberately a census-only relaxation.  It does not mutate the
    canonical bundle and is never installed into the adapter under test.
    """

    blockers = set(source.assessment.blocking_reasons)
    if blockers and blockers != {"no_periodic_region"}:
        return {"cost_probe_status": "not_attempted_upstream_partial"}
    probe_source = source
    if blockers == {"no_periodic_region"}:
        probe_source = replace(
            source,
            assessment=replace(
                source.assessment,
                status="complete",
                blocking_reasons=(),
            ),
        )
    try:
        from tilesight_for_tilelang.backends.tilesight_h200 import (
            bind_source_memory_costs,
            bind_source_operation_costs,
        )
        from tilesight_for_tilelang.source_work import (
            _resolved_integer_bindings,
            project_source_work,
        )

        source_work = project_source_work(
            probe_source,
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
        )
        serialized_work = project_source_work(
            probe_source,
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=False,
        )
        resolved_integer_bindings = _resolved_integer_bindings(
            probe_source.bundle.semantic,
            parameter_bindings,
            scalar_buffer_values,
        )
        operation_costs = bind_source_operation_costs(
            probe_source,
            source_root=os.environ.get("TILESIGHT_SOURCE_ROOT"),
            parameter_bindings=parameter_bindings,
            source_work=source_work,
            buffer_shape_overrides=buffer_shape_overrides,
        )
        memory_costs = bind_source_memory_costs(
            probe_source,
            source_root=os.environ.get("TILESIGHT_SOURCE_ROOT"),
            parameter_bindings=parameter_bindings,
            source_work=source_work,
            buffer_shape_overrides=buffer_shape_overrides,
        )
        unsupported_operations = [
            {
                "phase_id": item.phase_id,
                "status": item.status,
                "reason": item.reason,
                "operations": [
                    {
                        "semantic_operation_id": operation.semantic_operation_id,
                        "source_work_kind": operation.source_work_kind,
                        "status": operation.status,
                        "reason": operation.reason,
                        "source_attrs": base._json_value(dict(operation.source_attrs)),
                    }
                    for operation in item.operations
                    if operation.status == "unsupported"
                ],
            }
            for item in operation_costs.phases
            if item.status == "unsupported"
        ]
        unsupported_memory = [
            {
                "phase_id": item.phase_id,
                "reason": item.reason,
                "semantic_operation_ids": list(item.semantic_operation_ids),
                "semantic_access_ids": list(item.semantic_access_ids),
            }
            for item in memory_costs.phases
            if item.status == "unsupported"
        ]
        work_readiness_issues = []
        serialized_work_readiness_issues = []
        operations_by_id = {
            item.id: item for item in probe_source.bundle.semantic.operations
        }
        domains_by_id = {
            item.id: item for item in probe_source.bundle.semantic.domains
        }
        accesses_by_id = {
            item.id: item for item in probe_source.bundle.semantic.accesses
        }
        buffers_by_id = {
            item.id: item for item in probe_source.bundle.semantic.buffers
        }
        for item in source_work.interpreted_operations:
            facets = tuple(
                facet
                for facet in (item.compute, item.access, item.synchronization)
                if facet is not None and facet.status != "complete"
            )
            if not facets:
                continue
            semantic_operation = operations_by_id[item.operation_id]
            domain = domains_by_id.get(semantic_operation.domain_id)
            work_readiness_issues.append(
                {
                    "semantic_operation_id": item.operation_id,
                    "semantic_kind": semantic_operation.kind,
                    "primitive_identity": semantic_operation.primitive_identity,
                    "primitive_payload": None
                    if semantic_operation.primitive_payload is None
                    else [
                        {
                            "name": argument.name,
                            "literal": base._json_value(argument.literal),
                            "value_expr_ids": list(argument.value_expr_ids),
                        }
                        for argument in semantic_operation.primitive_payload.arguments
                    ],
                    "domain": None if domain is None else {
                        "axis_ids": list(domain.axis_ids),
                        "shape": base._json_value(domain.shape),
                    },
                    "accesses": [
                        {
                            "access_id": access_id,
                            "kind": accesses_by_id[access_id].access_kind,
                            "region_shape": base._json_value(
                                accesses_by_id[access_id].region_shape
                            ),
                            "buffer_id": accesses_by_id[access_id].buffer_id,
                            "buffer_shape": base._json_value(
                                buffers_by_id[
                                    accesses_by_id[access_id].buffer_id
                                ].shape
                            ),
                            "buffer_dtype": buffers_by_id[
                                accesses_by_id[access_id].buffer_id
                            ].dtype,
                        }
                        for access_id in semantic_operation.access_ids
                    ],
                    "facets": [
                        {
                            "facet": facet.facet,
                            "status": facet.status,
                            "diagnostics": _diagnostics(facet.diagnostics),
                        }
                        for facet in facets
                    ],
                }
            )
        for item in serialized_work.interpreted_operations:
            facets = tuple(
                facet
                for facet in (item.compute, item.access, item.synchronization)
                if facet is not None and facet.status != "complete"
            )
            if not facets:
                continue
            operation = operations_by_id[item.operation_id]
            domain = domains_by_id.get(operation.domain_id)
            serialized_work_readiness_issues.append(
                {
                    "semantic_operation_id": item.operation_id,
                    "semantic_kind": operation.kind,
                    "domain": None if domain is None else {
                        "axis_ids": list(domain.axis_ids),
                        "shape": base._json_value(domain.shape),
                    },
                    "facets": [
                        {
                            "facet": facet.facet,
                            "status": facet.status,
                            "diagnostics": _diagnostics(facet.diagnostics),
                        }
                        for facet in facets
                    ],
                }
            )
        return {
            "cost_probe_status": (
                "complete"
                if not unsupported_operations and not unsupported_memory
                else "unsupported"
            ),
            "source_work_operation_count": len(source_work.interpreted_operations),
            "source_work_phase_count": len(source_work.phases),
            "source_work_operation_ids": sorted(
                item.operation_id for item in source_work.interpreted_operations
            ),
            "source_work_phase_ids": sorted(item.phase_id for item in source_work.phases),
            "source_work_accounting": [
                _structured(item, base=base)
                for item in source_work.accounting_dispositions
            ],
            "source_work_multiplicity": _structured(
                source_work.multiplicity, base=base
            ),
            "source_work_multiplicity_digest": _evidence_digest(
                source_work.multiplicity, base=base
            ),
            "operation_cost_digest": operation_costs.digest(),
            "operation_cost_phases": [
                _structured(item, base=base) for item in operation_costs.phases
            ],
            "memory_cost_digest": memory_costs.digest(),
            "memory_cost_phases": [
                _structured(item, base=base) for item in memory_costs.phases
            ],
            "memory_access_dispositions": [
                _structured(item, base=base)
                for item in memory_costs.access_dispositions
            ],
            "operation_cost_phase_status_counts": {
                state: sum(item.status == state for item in operation_costs.phases)
                for state in ("complete", "not_applicable", "unsupported")
            },
            "memory_cost_phase_status_counts": {
                state: sum(item.status == state for item in memory_costs.phases)
                for state in ("complete", "not_applicable", "unsupported")
            },
            "unsupported_operation_costs": unsupported_operations,
            "unsupported_memory_costs": unsupported_memory,
            "work_readiness_issues": work_readiness_issues,
            "serialized_work_readiness_issues": serialized_work_readiness_issues,
            "input_parameter_bindings": base._json_value(parameter_bindings),
            "resolved_integer_bindings": base._json_value(
                resolved_integer_bindings
            ),
            "variable_definitions": [
                {
                    "id": expression.id,
                    "opcode": expression.opcode,
                    "operands": [
                        {
                            "id": child_id,
                            "opcode": next(
                                child.opcode
                                for child in probe_source.bundle.semantic.expressions
                                if child.id == child_id
                            ),
                        }
                        for child_id in expression.operand_ids
                    ],
                }
                for expression in probe_source.bundle.semantic.expressions
                if expression.opcode.startswith("var:") and expression.operand_ids
            ],
            "expression_facts": [
                {
                    "id": expression.id,
                    "opcode": expression.opcode,
                    "literal": base._json_value(expression.literal),
                    "operands": list(expression.operand_ids),
                    "access_leaf_id": expression.access_leaf_id,
                }
                for expression in probe_source.bundle.semantic.expressions
            ],
        }
    except Exception as error:  # noqa: BLE001 - observational probe boundary
        return {
            "cost_probe_status": "probe_exception",
            "cost_probe_exception_type": type(error).__name__,
            "cost_probe_reason": str(error)[:1200],
        }


def _profile_kernel(
    kernel: Any,
    *,
    numeric: bool,
    call_args: tuple[Any, ...] = (),
    call_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    import tileops_scan_pytest_plugin as base

    from tilesight_for_tilelang._tileops.entry_provider import (
        SUPPORTED_TILEOPS_REVISION,
        TileOpsEntryProviderV1,
    )

    kernel_class = base._type_id(kernel)
    config = dict(getattr(kernel, "config", {}) or {})
    record: dict[str, Any] = {
        "test_id": base._CURRENT_TEST,
        "kernel_class": kernel_class,
        "kernel_config": base._json_value(config),
        "kernel_call_arguments": {
            "positional": base._json_value(call_args),
            "keyword": base._json_value(dict(call_kwargs or {})),
        },
        "probe": "source_dag_official_tilesight_h200",
        "numeric_device_execution": False,
        "kernel_boundary_policy": "stop_at_first_kernel_call",
    }
    stage = "entry_resolution"
    started = time.perf_counter()
    try:
        resolution = TileOpsEntryProviderV1(
            tileops_revision=SUPPORTED_TILEOPS_REVISION
        ).resolve(kernel, call_args=call_args, call_kwargs=call_kwargs)
        record["entry_provider_status"] = resolution.status
        record["entry_candidate_count"] = len(resolution.candidates)
        if resolution.status != "single":
            return {
                **record,
                "disposition": "entry_unavailable",
                "failure_stage": stage,
                "reason": f"entry provider returned {resolution.status}",
                "scan_elapsed_s": time.perf_counter() - started,
            }
        candidate = resolution.candidates[0]
        periodic = None
        try:
            forward_arguments = dict(
                inspect.signature(kernel.forward)
                .bind_partial(*call_args, **dict(call_kwargs or {}))
                .arguments
            )
        except (TypeError, ValueError):
            forward_arguments = {}
        parameter_sources = (
            (
                "kernel_attribute",
                {
                    key: value
                    for key, value in vars(kernel).items()
                    if type(value) in {int, bool, str}
                },
            ),
            ("kernel_config", config),
            (
                "builder_keyword",
                dict(getattr(candidate, "builder_kwargs", {}) or {}),
            ),
            ("forward_argument", forward_arguments),
        )
        parameter_bindings = {}
        parameter_owners = {}
        for owner, values in parameter_sources:
            for key, value in values.items():
                if type(value) not in {int, bool, str}:
                    continue
                if key in parameter_bindings and parameter_bindings[key] != value:
                    raise ValueError(
                        f"conflicting source binding {key!r}: "
                        f"{parameter_owners[key]}={parameter_bindings[key]!r}, "
                        f"{owner}={value!r}"
                    )
                parameter_bindings[key] = value
                parameter_owners[key] = owner

        stage = "source_dag"
        from tilesight_for_tilelang.source_dag import build_source_dag

        source = build_source_dag(
            candidate.prim_func,
            kernel_id=kernel_class,
            specialization=parameter_bindings,
            source_ref=getattr(candidate, "entry_id", None),
        )
        from tilesight_for_tilelang.source_regions import build_source_binding_context

        binding_context = build_source_binding_context(
            source,
            scalar_parameters=parameter_bindings,
            runtime_arguments=call_args,
            prim_func=candidate.prim_func,
        )
        parameter_bindings = {
            **parameter_bindings,
            **binding_context.scalar_values,
        }
        buffer_shape_overrides = {
            item.buffer_fact_id: item.shape for item in binding_context.buffer_shapes
        }
        scalar_buffer_values = {
            item.buffer_fact_id: int(item.value)
            for item in binding_context.scalar_buffer_values
        }
        record.update(
            {
                "source_dag_status": source.assessment.status,
                "source_phase_count": len(source.graph.phases),
                "source_dependency_count": len(source.graph.dependencies),
                "source_carry_count": len(source.graph.carries),
                "source_pipeline_buffer_count": len(source.graph.pipeline_buffers),
                "source_phase_ids": sorted(item.id for item in source.graph.phases),
                "source_dependency_ids": sorted(
                    item.id for item in source.graph.dependencies
                ),
                "source_carry_ids": sorted(item.id for item in source.graph.carries),
                "source_pipeline_buffer_ids": sorted(
                    item.id for item in source.graph.pipeline_buffers
                ),
                "semantic_operation_ids": sorted(
                    item.id for item in source.bundle.semantic.operations
                ),
                "semantic_access_ids": sorted(
                    item.id for item in source.bundle.semantic.accesses
                ),
                "semantic_control_ids": sorted(
                    item.id for item in source.bundle.semantic.controls
                ),
                "physical_overlay_present": source.bundle.physical_overlay is not None,
                "source_blocking_reasons": list(
                    source.assessment.blocking_reasons
                ),
                "source_graph_diagnostics": _diagnostics(
                    source.graph.diagnostics
                ),
                "semantic_coverage_state": source.bundle.semantic.coverage_state,
                "semantic_diagnostics": _diagnostics(
                    source.bundle.semantic.diagnostics
                ),
                "unresolved_semantic_fact_ids": list(
                    source.bundle.unresolved_semantic_fact_ids
                ),
                "opaque_occurrences": [
                    {
                        "occurrence_id": item.occurrence_id,
                        "source_path": item.source_path,
                    }
                    for item in source.bundle.semantic.dispositions
                    if item.state == "opaque_executable"
                ],
                "opaque_calls": [
                    {
                        "id": item.id,
                        "operator_identity": item.operator_identity,
                        "callee_identity": item.callee_identity,
                        "effect_set": list(item.effect_set),
                    }
                    for item in source.bundle.semantic.calls
                    if item.resolution == "opaque"
                ],
                "opaque_operations": [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "call_identity": item.call_identity,
                    }
                    for item in source.bundle.semantic.operations
                    if item.kind == "opaque"
                ],
                "unknown_expressions": [
                    {
                        "id": item.id,
                        "opcode": item.opcode,
                        "dtype": item.dtype,
                    }
                    for item in source.bundle.semantic.expressions
                    if item.expression_class == "unknown"
                ],
                "source_digest": source.assessment.bundle_digest,
                "resolved_regions": [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "parent_id": item.parent_id,
                        "child_ids": list(item.child_ids),
                        "semantic_region_ids": list(item.semantic_region_ids),
                        "phase_ids": list(item.phase_ids),
                        "periodic_annotation_id": item.periodic_annotation_id,
                    }
                    for item in source.graph.execution_regions
                ],
                "semantic_loops": [
                    {
                        "id": item.id,
                        "region_id": item.region_id,
                        "axis_id": item.axis_id,
                        "loop_kind": item.loop_kind,
                        "trip_count": item.trip_count,
                        "trip_count_expr_id": item.trip_count_expr_id,
                    }
                    for item in source.bundle.semantic.loops
                ],
                "semantic_axes": [
                    {
                        "id": item.id,
                        "name": item.name,
                        "extent": item.extent,
                        "binding_tag": item.binding_tag,
                    }
                    for item in source.bundle.semantic.axes
                ],
                "semantic_operations": [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "primitive_identity": item.primitive_identity,
                        "call_identity": item.call_identity,
                        "domain_id": item.domain_id,
                        "access_ids": list(item.access_ids),
                        "value_root_ids": list(item.value_root_ids),
                        "region_id": item.region_id,
                    }
                    for item in source.bundle.semantic.operations
                ],
                "semantic_buffers": [
                    {
                        "id": item.id,
                        "name": item.name,
                        "shape": list(item.shape),
                        "dtype": item.dtype,
                        "scope": item.scope,
                        "role": item.role,
                    }
                    for item in source.bundle.semantic.buffers
                ],
                "semantic_accesses": [
                    {
                        "id": item.id,
                        "buffer_id": item.buffer_id,
                        "access_kind": item.access_kind,
                        "index_expr_ids": list(item.index_root_ids),
                        "value_root_id": item.value_root_id,
                    }
                    for item in source.bundle.semantic.accesses
                ],
            }
        )
        record.update(
            _probe_cost_readiness(
                source,
                parameter_bindings=parameter_bindings,
                base=base,
                buffer_shape_overrides=buffer_shape_overrides,
                scalar_buffer_values=scalar_buffer_values,
            )
        )
        if source.assessment.status != "complete":
            return {
                **record,
                "disposition": "source_dag_incomplete",
                "failure_stage": stage,
                "reason": "source DAG assessment is not complete",
                "scan_elapsed_s": time.perf_counter() - started,
            }

        stage = "official_native_latency"
        from tilesight_for_tilelang.backends.tilesight_h200 import (
            model_source_native_latency,
            schedule_source_dag,
        )
        from tilesight_for_tilelang.source_regions import build_execution_region_plan

        try:
            periodic = schedule_source_dag(
                source,
                source_root=os.environ.get("TILESIGHT_SOURCE_ROOT"),
                parameter_bindings=parameter_bindings,
                buffer_shape_overrides=buffer_shape_overrides,
                scalar_buffer_values=scalar_buffer_values,
            )
            record["periodic_projection"] = {
                "status": periodic.status,
                "loops": [
                    {
                        "annotation_id": item.annotation_id,
                        "status": item.status,
                        "iterations": item.iterations,
                        "stages": item.stages,
                        "phase_ids": list(item.phase_ids),
                        "reason": item.reason,
                    }
                    for item in periodic.loops
                ],
            }
        except Exception as error:  # noqa: BLE001 - diagnostic-only observation
            record["periodic_projection"] = {
                "status": "diagnostic_exception",
                "reason": f"{type(error).__name__}: {error}",
                "loops": [],
            }

        execution_plan = build_execution_region_plan(
            source,
            parameter_bindings=parameter_bindings,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=(
                periodic is not None and periodic.status == "complete"
            ),
        )
        record["execution_region_plan"] = _execution_plan_record(
            execution_plan, base=base
        )

        native = model_source_native_latency(
            source,
            source_root=os.environ.get("TILESIGHT_SOURCE_ROOT"),
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            periodic_projection=periodic,
            execution_region_plan=execution_plan,
        )
        effective_plan = native.effective_execution_region_plan or execution_plan
        record["execution_region_plan"] = _execution_plan_record(
            effective_plan, base=base
        )
        record.update(
            {
                "native_status": native.status,
                "execution_kind": native.execution_kind,
                "native_reason": native.reason,
                "native_phase_timing_count": len(native.phase_timings),
                "native_assumptions": list(native.assumptions),
                "native_digest": native.digest(),
                "native_region": (
                    None
                    if native.region is None
                    else _structured(native.region, base=base)
                ),
                "native_phase_timings": [
                    _structured(item, base=base) for item in native.phase_timings
                ],
                "native_operation_cost_digest": native.operation_cost_digest,
                "native_memory_cost_digest": native.memory_cost_digest,
                "native_periodic_digest": native.periodic_digest,
                "native_execution_plan_digest": native.execution_plan_digest,
                "native_persistent_assignment": (
                    None
                    if native.persistent_assignment is None
                    else _structured(native.persistent_assignment, base=base)
                ),
                "native_scenario_results": [
                    _structured(item, base=base) for item in native.scenario_results
                ],
            }
        )
        if native.status != "complete":
            return {
                **record,
                "disposition": "latency_unsupported",
                "failure_stage": stage,
                "reason": native.reason,
                "scan_elapsed_s": time.perf_counter() - started,
            }
        record["latency_best_s"] = native.periodic_best_order.kernel_body_s
        record["latency_worst_s"] = native.periodic_worst_order.kernel_body_s
        record["latency_scope"] = native.periodic_best_order.estimate_scope
        record["disposition"] = "latency_complete"
        record["failure_stage"] = None
        record["reason"] = None
        record["scan_elapsed_s"] = time.perf_counter() - started
        return record
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:  # noqa: BLE001 - observational third-party boundary
        return {
            **record,
            "disposition": "probe_exception",
            "failure_stage": stage,
            "exception_type": type(error).__name__,
            "reason": str(error)[:1200],
            "scan_elapsed_s": time.perf_counter() - started,
        }


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    import tileops_scan_pytest_plugin as base

    base._profile_kernel = _profile_kernel
