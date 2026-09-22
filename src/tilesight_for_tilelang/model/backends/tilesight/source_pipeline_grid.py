"""Official native spatial composition of an already scheduled finite CTA.

The CTA summary is an interface adapter, not a new semantic operation or cost
model. Original phase, memory and dependency evidence remains authoritative.
"""

import json
from collections import defaultdict
from dataclasses import asdict, replace
from math import ceil, isclose, prod

from tilesight_for_tilelang.contracts import canonical_json, content_digest
from tilesight_for_tilelang.gpu_registry import DEFAULT_GPU_REGISTRY
from tilesight_for_tilelang.model.frontend.ir import dtype_bytes
from tilesight_for_tilelang.model.work.source import resolve_source_dimension, resolve_source_integer_bindings
from tilesight_for_tilelang.contracts.schema import MmaLoweringPolicyEvidence

SOURCE_RESIDENCY_ASSUMPTIONS = (
    "selected execution environment and a separate legacy 1 KiB model margin bound capacity; register limits are unknown",
    "WGMMA evidence uses the H200 one-CTA residency assumption, not a measured register limit",
    "multi-CTA resource_bound is nonconstructive, not an exact concurrent CTA schedule",
    "phase Timing and resource service remain per CTA at nominal per-SM capacity; no additional SM or CTA scaling",
    "nominal per-SM memory service is reused in the tail; no wave-specific throughput calibration",
)


def _h200_wgmma_residency_evidence(source):
    """Reuse source instruction selection; never classify a kernel or read CUDA.

    Missing, ambiguous and non-exact selection does not establish WGMMA. The
    policy is a modeling assumption, not an architectural occupancy constraint.
    """
    operations = {
        operation.id
        for operation in source.bundle.semantic.operations
        if operation.kind == "contraction"
    }
    selections = defaultdict(list)
    for record in getattr(source.bundle, "derived_evidence", ()):
        policy = record.payload
        if (
            isinstance(policy, MmaLoweringPolicyEvidence)
            and policy.operation_id in operations
        ):
            selections[policy.operation_id].append(record)
    return tuple(
        {
            "operation_id": operation_id,
            "evidence_id": records[0].id,
            "instruction_identity": records[0].payload.instruction_identity,
            "target_arch": records[0].payload.target_arch,
        }
        for operation_id, records in sorted(selections.items())
        if len(records) == 1
        and records[0].payload.status == "exact"
        and records[0].payload.target_arch in {"sm_90", "sm_90a"}
        and records[0].payload.instruction_identity == "cuda.wgmma"
    )


def source_launch_residency(source, arch, parameters=None, scalar_buffer_values=None, buffer_shape_overrides=None):
    from tilesight_for_tilelang.model.frontend.device_execution import validate_device_execution
    compiled = validate_device_execution(source, parameters, buffer_shape_overrides, scalar_buffer_values)
    semantic = source.bundle.semantic
    if semantic.launch is None:
        raise ValueError("source pipeline requires a single static launch")
    values = resolve_source_integer_bindings(
        semantic, dict(parameters or {}), scalar_buffer_values
    )
    grid = compiled.grid if compiled else tuple(resolve_source_dimension(n, values) for n in semantic.launch.grid)
    block = compiled.block if compiled else tuple(resolve_source_dimension(n, values) for n in semantic.launch.block)
    if any(type(n) is not int or n <= 0 for n in (*grid, *block)):
        raise ValueError("source pipeline launch dimensions remain unknown")
    allocations = []
    compiler_shared = compiled is not None and compiled.field_source("shared")[0] == "compiler_device_ir"
    for buffer in (() if compiler_shared else semantic.buffers):
        if buffer.scope not in {"shared", "dynamic_shared", "barrier"}:
            continue
        shape = tuple(resolve_source_dimension(n, values) for n in buffer.shape)
        if any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f"unknown_source_shared_allocation:{buffer.id}")
        allocations.append((buffer.id, ceil(prod(shape) * dtype_bytes(buffer.dtype))))
    if compiler_shared:
        allocations = [(a.allocation_id, a.declared_bytes) for a in compiled.allocations]
    shared = sum(size for _, size in allocations)
    if compiled and shared != compiled.selected_shared_bytes:
        raise ValueError("selected shared input differs from prepared execution context")
    reserved = 1024
    allocated = shared + reserved
    threads = prod(block)
    limits = DEFAULT_GPU_REGISTRY.resolve("h200").physical_limits
    capacities = {
        "threads": limits.max_threads_per_sm // threads,
        "warps": (limits.max_threads_per_sm // 32) // ceil(threads / 32),
        "blocks": limits.max_ctas_per_sm,
    }
    capacities["shared_declarations"] = (
        int(arch.configurable_smem_capacity) // allocated
    )
    source_capacity = min(capacities.values())
    if source_capacity <= 0:
        raise ValueError("source launch exceeds configured H200 capacity")
    wgmma_evidence = _h200_wgmma_residency_evidence(source)
    device_wgmma = compiled is not None and "cuda.wgmma" in compiled.mechanisms
    if device_wgmma:
        wgmma_evidence = ({"device_symbol": compiled.device_symbol, "instruction_identity": "cuda.wgmma",
                          "target_arch": compiled.target_arch, "scope": "kernel_presence"},)
    residency = 1 if wgmma_evidence else source_capacity
    source_limiting_resources = tuple(
        k for k, v in capacities.items() if v == source_capacity
    )
    result = (
        grid,
        block,
        residency,
        {
            "scope": ("compiler IR declarations with explicit model margin and H200 residency policy; not measured occupancy"
                      if compiled else "source capacity estimate with explicit H200 WGMMA residency policy; not measured occupancy"),
            "environment_source": ("compiler_device_ir" if compiled.status == "complete" else "compiler_and_middle_ir") if compiled else "source_estimate",
            "device_execution": None if compiled is None else asdict(compiled),
            "execution_selection": (None if getattr(source.bundle, "execution_selection", None) is None
                                    else asdict(source.bundle.execution_selection)),
            "compiler_ir_shared_bytes": None if compiled is None else compiled.declared_shared_bytes,
            "model_shared_margin_bytes": reserved,
            "modeled_shared_capacity_bytes": allocated,
            "grid": grid,
            "block": block,
            "threads": threads,
            "shared_declarations": allocations,
            "shared_bytes": shared,
            "capacity_limits": capacities,
            "selected_ctas_per_sm": residency,
            "source_capacity_ctas_per_sm": source_capacity,
            "modeled_ctas_per_sm": residency,
            "source_limiting_resources": source_limiting_resources,
            "limiting_resources": (
                ("h200_wgmma_single_cta_assumption",)
                if wgmma_evidence and source_capacity > 1
                else source_limiting_resources
            ),
            "residency_policy": {
                "id": "h200.wgmma_single_cta.v1"
                if wgmma_evidence
                else "source_capacity.v1",
                "is_hardware_limit": False,
                "register_occupancy_estimated": False,
                "matching_operations": () if device_wgmma else wgmma_evidence,
                "matching_device_mechanisms": wgmma_evidence if device_wgmma else (),
                "assumption": (
                    "expected WGMMA execution is modeled at one resident CTA per SM; actual occupancy may differ"
                    if wgmma_evidence
                    else "source capacity is used without a register occupancy estimate"
                ),
            },
            "analysis_method": "resource_bound",
            "resource_scope": "per-CTA service at nominal per-SM capacity; DDR/L2 already apportioned by official cost adapter",
            "tail_context_policy": "reuse_nominal_per_sm_service_without_wave_repricing",
            "shared_allocation_assumptions": {
                "declared_bytes": shared,
                "fixed_reserved_bytes_per_cta": reserved,
                "allocated_bytes_per_cta": allocated,
                "carveout": "maximum official configurable_smem_capacity",
                "staging": "final allocations counted once" if compiler_shared else "middle declarations counted once; no inferred lowering stage expansion",
                "lifetime": "compiler pool reuse preserved; independent allocations added once; backend padding unknown" if compiler_shared else "sum middle declarations; no inferred lowering alias or lifetime reuse",
                "margin_source": "legacy_model_assumption.v1; not compiler bytes or barrier storage",
            },
            "shared_capacity_bytes": int(arch.configurable_smem_capacity),
            "thread_and_block_limits_source": "existing H200 GPU registry",
            "shared_capacity_source": "official H200 configurable_smem_capacity",
        },
    )
    from .observed_inputs import validate_source
    inputs = validate_source(source)
    if inputs is not None and inputs.execution is not None:
        from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
        context = periodic_source_context_digest(replace(source, observed_inputs=None), parameters, buffer_shape_overrides, scalar_buffer_values)
        if context != inputs.context_digest:
            if compiled:
                raise ValueError("observed execution context conflicts with compiled workload")
            spatial = dict(result[3])
            spatial["observed_execution_decision"] = {"status": "not_applied", "reason": "execution_cost_context_mismatch", "context_digest": context}
            return grid, block, residency, spatial
        observed = inputs.execution
        padded = lambda shape: tuple(shape) + (1,) * (3 - len(shape))
        if padded(grid) != observed.grid or padded(block) != observed.block:
            raise ValueError("observed launch differs from source workload; re-extract matching configuration")
        if observed.sm_count != int(arch.sm_count):
            raise ValueError("observed SM count differs from official architecture")
        actual_capacity = min(value for _, value in observed.capacity_limits)
        spatial = dict(result[3])
        spatial["source_estimate"] = dict(result[3])
        spatial.update(
            observed_execution=asdict(observed),
            observed_physical_ctas_per_sm=actual_capacity,
            selected_ctas_per_sm=actual_capacity,
            modeled_ctas_per_sm=actual_capacity,
            limiting_resources=tuple(k for k, v in observed.capacity_limits if v == actual_capacity),
            residency_policy={"id": "observed_theoretical_capacity.v1", "is_hardware_limit": True,
                              "assumption": "NCU theoretical resource limits; actual submitted/supported capacity is in official grid results"},
            scope="observed theoretical launch capacity; not achieved occupancy",
            environment_source="runtime_observation",
            model_shared_margin_bytes=0,
            modeled_shared_capacity_bytes=observed.allocated_smem_bytes,
            observation_digest=inputs.observation_digest,
        )
        return grid, block, actual_capacity, spatial
    return result


def source_grid_evidence(spatial, results):
    """Retain capacity inputs and actual official submissions/results together."""
    return {
        "source_residency": spatial,
        "grid_summaries": [
            {
                "candidate": name,
                "grid": asdict(result.grid),
                "spatial_scope": result.spatial_scope,
                "provenance": json.loads(canonical_json(result.provenance)),
            }
            for name, result in results
        ],
    }


def model_source_pipeline_grid(
    source, loaded, schedule, parameters=None, scalar_buffer_values=None, buffer_shape_overrides=None
):
    from .source_pipeline_classes import PartitionedPipelineSchedule, model_partitioned_pipeline_grid

    if isinstance(schedule, PartitionedPipelineSchedule):
        return model_partitioned_pipeline_grid(
            source, loaded, schedule, parameters, scalar_buffer_values, buffer_shape_overrides,
        )
    from tilesight_for_tilelang.model.backends.tilesight.native import (
        FiniteOrderResult,
        PhaseTimingBinding,
        SourceNativeLatencyProjection,
    )

    costs = schedule.costs
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    grid, block, residency, spatial = source_launch_residency(
        source, arch, parameters, scalar_buffer_values, buffer_shape_overrides
    )
    ir = loaded.modules["tilesight.tilesight_new_api.ir"]
    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    regions = loaded.modules["tilesight.tilesight_new_api.regions"]
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
    services = defaultdict(float)
    for timing in costs._timings.values():
        for use in timing.resources:
            services[use.resource] += use.service_time
    assumptions = (
        "costs use only official H200 microbenchmark capability and cache models",
        "finite CTA completion is computed by the official periodic finite helper",
        "CTA summary Timing is only a grid adapter, not a semantic tile operation",
        "original pipeline proof and cost records, not summary liveness or trace, are authoritative",
        *SOURCE_RESIDENCY_ASSUMPTIONS,
        "static official phase cache/service inputs are reused at startup, steady state and drain; time-varying cache hits are not proved",
        "kernel launch and host dispatch are excluded",
    )
    census = getattr(costs, "representative_workload", None)
    workload_evidence = {}
    if census is not None:
        amounts = [row.compute_flops for row in census.ctas]
        assumptions += census.assumptions + (
            "all grid work units use the max-compute representative CTA Timing; other CTA latencies are not evaluated",
        )
        workload_evidence = {
            "grid_composition_assumption": "representative CTA Timing with original grid and residency; official resource_bound composition",
            "representative_workload": asdict(census),
            "cta_workload_summary": {
                "cta_count": len(amounts), "minimum_flops": min(amounts),
                "mean_flops": sum(amounts) / len(amounts), "maximum_flops": max(amounts),
                "selected_coordinates": census.selected_coordinates,
                "selection_policy": "maximum_compute_flops_then_coordinate",
                "same_pipeline_assumption": True,
                "logical_read_bytes_total": sum(row.logical_read_bytes for row in census.ctas),
                "logical_write_bytes_total": sum(row.logical_write_bytes for row in census.ctas),
            },
        }
    results, summaries = [], []
    for candidate_name, finite in schedule.candidates:
        if any(
            service > finite.makespan_s
            and not isclose(service, finite.makespan_s, rel_tol=1e-10, abs_tol=1e-15)
            for service in services.values()
        ):
            raise ValueError("finite_resource_service_exceeds_completion")
        summary_timing = ir.Timing(
            finite.makespan_s,
            tuple(
                ir.ResourceTiming(name, value)
                for name, value in sorted(services.items())
                if value > 0
            ),
        )
        kernel = frontend.Kernel("source_pipeline_grid_summary")
        launch = kernel.launch(
            work_grid=grid,
            physical_grid=grid,
            threads=prod(block),
            cluster=(1,),
            residency=residency,
            scheduler="static",
            name="main",
        )
        loop = launch.periodic("summary_holder", iterations=1, stages=1)
        actor = loop.actor("cta_summary")
        phase = actor.phase(
            "cta_completion",
            work=ir.Work("source_finite_cta_summary"),
            timing=summary_timing,
        )
        options = native.NativeModelOptions(
            wave_policy="native",
            cost_source="phase_timing",
            boundary_policy="finite_witness",
            resident_ctas_per_sm=residency,
            multi_cta_policy="resource_bound",
            liveness_policy="report_static",
            kernel_launch_s=0.0,
            host_dispatch_s=0.0,
        )
        result = native.model_native(
            kernel.build(), regions.PhaseRegion(phase), arch, options
        )
        ii = None if costs.periodic is None else (
            schedule.best_combined_ii_s
            if candidate_name == "periodic_best"
            else schedule.worst_combined_ii_s
        )
        order = FiniteOrderResult(
            candidate_name,
            None if ii is None else ii / costs.periodic.logical_iterations_per_period,
            float(result.kernel_body_s),
            float(result.per_work_unit_s),
            float(result.resident_group_s),
            float(result.tail_wave_s),
            result.grid.waves,
            result.grid.full_waves,
            result.grid.tail_work_units,
            result.grid.tail_factor,
            "source_finite_pipeline",
            result.spatial_scope,
            "tilesight.tilesight_new_api.native_executor.model_native",
            assumptions,
            search_complete=schedule.search_complete,
            resource_orders=finite.resource_orders,
            _result=result,
        )
        results.append(order)
        summaries.append(
            {
                "candidate": candidate_name,
                "timing": asdict(summary_timing),
                "finite_dag_digest": content_digest(costs._finite_dag),
                "finite_result_digest": content_digest(finite),
                "grid": asdict(result.grid),
                "spatial_scope": result.spatial_scope,
                "provenance": json.loads(canonical_json(result.provenance)),
                "source_instance_timing_digest": content_digest(
                    tuple(sorted(costs._timings.items()))
                ),
                "scope": "grid-only CTA summary; not original phase/cache/liveness evidence",
            }
        )
    best, worst = (
        min(results, key=lambda r: r.kernel_body_s),
        max(results, key=lambda r: r.kernel_body_s),
    )
    mapped = set() if costs.periodic is None else {
        instance for instance, _, _ in costs.periodic.instance_mapping
    }
    phase_evidence = {e.phase_id: e for e in costs.phase_evidence}
    bindings = tuple(
        PhaseTimingBinding(
            n.source_phase_id,
            n.id,
            "finite_instance" if costs.periodic is None else "periodic" if n.id in mapped else "cta_boundary",
            costs._timings[n.id].latency,
            tuple(
                (r.resource, r.service_time, r.offset)
                for r in costs._timings[n.id].resources
            ),
            phase_evidence[n.source_phase_id].operation_status,
            phase_evidence[n.source_phase_id].memory_status,
        )
        for n in costs.projection.instances
        if n.workload_owner
    )
    finite_identity = schedule.identity_payload() if costs.periodic is None else None
    return SourceNativeLatencyProjection(
        loaded.revision,
        "H200_SXM.microbench",
        "complete",
        "static_grid",
        phase_timings=bindings,
        periodic_best_order=best,
        periodic_worst_order=worst,
        ordered_range_s=(best.kernel_body_s, worst.kernel_body_s),
        operation_cost_digest=costs.operation_cost.digest(),
        memory_cost_digest=costs.memory_cost.digest(),
        _memory_cost=costs.memory_cost,
        assumptions=assumptions,
        source_pipeline_evidence={
            **workload_evidence,
            **({"finite_schedule_identity": finite_identity,
                "finite_schedule_identity_digest": content_digest(finite_identity)}
               if finite_identity is not None else
               {"periodic_schedule_digest": content_digest(schedule.payload())}),
            "periodic_payload_location": "tilesight_periodic.source_pipeline",
            "source_residency": spatial,
            "grid_summaries": summaries,
            "selection_policy": (
                "one source-topological finite candidate; no periodic II or optimality claim"
                if costs.periodic is None else
                "ordered by complete kernel body, retaining original periodic witness identity"
            ),
        },
    )
