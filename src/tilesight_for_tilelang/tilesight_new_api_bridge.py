"""Lower adapter-owned schedule plans into TileSight's experimental new API."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from math import prod
from typing import Any

from .costs import PhaseCost, PlanCostOracle, PlanWaveContext
from .models import (
    AnalysisPlanBundle,
    CopyOp,
    EventRefPlan,
    LoopRegionPlan,
    MatmulOp,
    PhaseRegionPlan,
    RegionTreePlan,
    SchedulePhasePlan,
    SequenceRegionPlan,
)
from .plan_validation import require_valid_analysis_plan


@dataclass(frozen=True)
class LoweredTileSightProgram:
    kernel_ir: Any
    region_ir: Any
    cost_oracle: Any
    phase_ids: tuple[str, ...]
    loop_ids: tuple[str, ...]
    facts_digest: str
    phase_to_semantic_op_ids: dict[str, tuple[str, ...]]
    semantic_op_to_phase_ids: dict[str, tuple[str, ...]]
    input_summary: dict[str, Any]


class _TileSightCostAdapter:
    def __init__(
        self,
        oracle: PlanCostOracle,
        phases: dict[str, SchedulePhasePlan],
    ) -> None:
        self._oracle = oracle
        self._phases = phases

    @staticmethod
    def _timing(cost: PhaseCost) -> Any:
        from tilesight.tilesight_new_api import ResourceTiming, Timing

        return Timing(
            latency=cost.latency_s,
            resources=tuple(
                ResourceTiming(
                    resource=item.resource,
                    service_time=item.service_time_s,
                    offset=item.offset_s,
                )
                for item in cost.resources
            ),
        )

    def resolve(self, phase: Any) -> Any:
        try:
            plan_phase = self._phases[phase.name]
        except (AttributeError, KeyError) as error:
            raise KeyError(f"unknown TileSight phase {getattr(phase, 'name', None)!r}") from error
        return self._timing(self._oracle.resolve(plan_phase))

    def coverage(self, _phases: Any = None) -> Any:
        """Expose adapter-owned cost coverage without leaking TileSight phases."""

        method = getattr(self._oracle, "coverage", None)
        if not callable(method):
            return None
        return method(tuple(self._phases.values()))


class _ContextTileSightCostAdapter(_TileSightCostAdapter):
    def bind_context(self, context: Any) -> Any:
        topology = context.topology
        plan_context = PlanWaveContext(
            wave_kind=context.wave_kind,
            physical_sm_count=context.physical_sm_count,
            logical_slot_count=context.logical_slot_count,
            active_physical_sms=context.active_physical_sms,
            active_logical_slots=context.active_logical_slots,
            resident_work_units_per_slot=context.resident_work_units_per_slot,
            work_units=context.work_units,
            topology={
                "kind": topology.kind,
                "cluster_size": topology.cluster_size,
                "tma_multicast": topology.tma_multicast,
                "operand_plan": topology.operand_plan,
                "peer_smem_resources": topology.peer_smem_resources,
            },
        )
        bound = self._oracle.bind_context(plan_context)
        return _make_oracle_adapter(bound, self._phases)


def _make_oracle_adapter(
    oracle: PlanCostOracle,
    phases: dict[str, SchedulePhasePlan],
) -> _TileSightCostAdapter:
    if callable(getattr(oracle, "bind_context", None)):
        return _ContextTileSightCostAdapter(oracle, phases)
    return _TileSightCostAdapter(oracle, phases)


def _work(plan: Any) -> Any:
    from tilesight.tilesight_new_api import Work

    attrs = dict(plan.attributes)
    if plan.engine is not None:
        attrs.setdefault("engine", plan.engine)
    return Work(
        kind=plan.kind,
        flops=plan.flops,
        bytes=plan.bytes,
        attrs=attrs,
    )


def _trace_gemm_roots(bundle: AnalysisPlanBundle, matmul: MatmulOp) -> tuple[str, str, str]:
    copies = [item for item in bundle.semantic.operations if isinstance(item, CopyOp)]
    reverse = {item.destination.buffer_id: item.source.buffer_id for item in copies}
    forward = {item.source.buffer_id: item.destination.buffer_id for item in copies}

    def trace(mapping: dict[str, str], start: str) -> str:
        current = start
        seen: set[str] = set()
        while current in mapping and current not in seen:
            seen.add(current)
            current = mapping[current]
        return current

    return (
        trace(reverse, matmul.lhs.buffer_id),
        trace(reverse, matmul.rhs.buffer_id),
        trace(forward, matmul.accumulator.buffer_id),
    )


def _kernel_params(bundle: AnalysisPlanBundle) -> dict[str, Any]:
    params: dict[str, Any] = {
        "analysis_plan_schema": bundle.schema_version,
        "source_structural_hash": bundle.semantic.provenance.structural_hash,
    }
    matmuls = [
        item for item in bundle.semantic.operations if isinstance(item, MatmulOp)
    ]
    if len(matmuls) != 1:
        return params
    from .gemm_input import build_gemm_model_input

    matmul = matmuls[0]
    model_input = build_gemm_model_input(bundle.semantic)
    buffers = {item.id: item for item in bundle.semantic.buffers}
    lhs_root, _rhs_root, out_root = _trace_gemm_roots(bundle, matmul)
    params.update(
        {
            "shape": model_input.op_shape,
            "tile": model_input.tb_shape,
            "warp_tile": model_input.wp_shape,
            "mma_type": model_input.mma_type,
            "dtype": buffers[lhs_root].dtype,
            "accumulator_dtype": buffers[matmul.accumulator.buffer_id].dtype,
            "result_storage_dtype": buffers[out_root].dtype,
            "mem_levels": model_input.mem_levels,
            "row_panel": model_input.row_panel,
            "column_panel": model_input.column_panel,
            "raster_axis": model_input.raster_axis,
            "batch": model_input.batch,
            "launch": bundle.schedule.launch_name if bundle.schedule else "main",
            "mainloop": (
                bundle.schedule.periodic_loops[0].id
                if bundle.schedule and bundle.schedule.periodic_loops
                else "ko"
            ),
        }
    )
    return params


def _event(event: EventRefPlan, phases: dict[str, Any]) -> Any:
    phase = phases[event.phase_id]
    return phase.start if event.kind == "start" else phase.done


def _lower_region(region: RegionTreePlan, phases: dict[str, Any]) -> Any:
    from tilesight.tilesight_new_api import (
        LoopRegion,
        PeriodicAxisIR,
        PhaseRegion,
        SequenceRegion,
    )

    if isinstance(region, PhaseRegionPlan):
        return PhaseRegion(phases[region.phase_id], label=region.label)
    if isinstance(region, SequenceRegionPlan):
        return SequenceRegion(
            region.id,
            tuple(_lower_region(child, phases) for child in region.children),
        )
    if isinstance(region, LoopRegionPlan):
        if not isinstance(region.trip_count, int):
            raise ValueError(
                f"TileSight native RegionIR needs concrete trip count, got {region.trip_count!r}"
            )
        axis = None
        if region.periodic_axis is not None:
            axis = PeriodicAxisIR(
                loop_name=region.periodic_axis.loop_id,
                ii_mode=region.periodic_axis.ii_mode,
                summary_policy=region.periodic_axis.summary_policy,
                boundary_anchor_phase=region.periodic_axis.boundary_anchor_phase_id,
            )
        return LoopRegion(
            region.id,
            trip_count=region.trip_count,
            body=_lower_region(region.body, phases),
            prologue=(
                None
                if region.prologue is None
                else _lower_region(region.prologue, phases)
            ),
            epilogue=(
                None
                if region.epilogue is None
                else _lower_region(region.epilogue, phases)
            ),
            periodic_axis=axis,
        )
    raise TypeError(f"unsupported region plan {type(region)!r}")


def lower_analysis_plan(
    bundle: AnalysisPlanBundle,
    cost_oracle: PlanCostOracle,
    *,
    use_physical_launch: bool = True,
) -> LoweredTileSightProgram:
    """Build TileSight ``KernelIR`` and ``RegionIR`` without invoking a model."""

    require_valid_analysis_plan(bundle)
    schedule = bundle.schedule
    if schedule is None:
        raise ValueError("AnalysisPlanBundle has no SchedulePlan")

    from tilesight.tilesight_new_api import ExecutionDomain, Kernel, Phase

    if (
        use_physical_launch
        and bundle.physical is not None
        and bundle.physical.physical_grid is not None
    ):
        physical_grid = bundle.physical.physical_grid
    else:
        physical_grid = schedule.work_grid
    if (
        use_physical_launch
        and bundle.physical is not None
        and bundle.physical.physical_block is not None
    ):
        threads = prod(bundle.physical.physical_block)
    else:
        threads = 1
        for value in bundle.semantic.launch.block:
            if not isinstance(value, int):
                raise ValueError("new API bridge needs concrete launch threads")
            threads *= value
    cluster = (
        bundle.physical.cluster
        if use_physical_launch
        and bundle.physical is not None
        and bundle.physical.cluster is not None
        else schedule.cluster
    )
    residency: int | str = (
        bundle.occupancy.resident_ctas_per_sm
        if use_physical_launch and bundle.occupancy is not None
        else "auto"
    )

    kernel = Kernel(
        bundle.semantic.kernel_id,
        params=_kernel_params(bundle),
    )
    plan_phases: dict[str, SchedulePhasePlan] = {}
    tilesight_phases: dict[str, Any] = {}
    with kernel.launch(
        work_grid=schedule.work_grid,
        physical_grid=physical_grid,
        threads=threads,
        cluster=cluster,
        residency=residency,
        scheduler=schedule.scheduler,
        swizzle=schedule.swizzle,
        name=schedule.launch_name,
    ) as launch:
        for loop_plan in schedule.periodic_loops:
            if not isinstance(loop_plan.iterations, int):
                raise ValueError(
                    f"TileSight PeriodicLoopIR needs concrete iterations, got {loop_plan.iterations!r}"
                )
            with launch.periodic(
                loop_plan.id,
                iterations=loop_plan.iterations,
                stages=loop_plan.stages,
            ) as loop:
                buffers = {
                    item.id: loop.buffer(
                        item.id,
                        scope=item.scope,
                        shape=item.shape,
                        dtype=item.dtype,
                        slots=item.slots,
                        execution_scope=item.execution_scope,
                        alias_group=item.alias_group,
                    )
                    for item in loop_plan.buffers
                }
                actor_builders: dict[str, Any] = {}
                for actor_plan in loop_plan.actors:
                    domain = None
                    if actor_plan.execution_domain is not None:
                        item = actor_plan.execution_domain
                        domain = ExecutionDomain(
                            scope=item.scope,
                            instances_per_cta=item.instances_per_cta,
                            members_per_instance=item.members_per_instance,
                            provenance=item.provenance,
                        )
                    actor_builders[actor_plan.id] = loop.actor(
                        actor_plan.id,
                        execution_scope=actor_plan.execution_scope,
                        execution_domain=domain,
                    )
                for phase_plan in loop_plan.phases:
                    phase = actor_builders[phase_plan.actor_id].phase(
                        phase_plan.id,
                        work=_work(phase_plan.work),
                        reads=tuple(buffers[item] for item in phase_plan.read_buffer_ids),
                        writes=tuple(buffers[item] for item in phase_plan.write_buffer_ids),
                    )
                    plan_phases[phase_plan.id] = phase_plan
                    tilesight_phases[phase_plan.id] = phase
                for actor_plan in loop_plan.actors:
                    if actor_plan.sequence:
                        actor_builders[actor_plan.id].sequence(
                            *tuple(
                                tilesight_phases[item.phase_id].at(item.window_offset)
                                for item in actor_plan.sequence
                            ),
                            order=actor_plan.sequence_order,
                        )
                for order in loop_plan.fixed_resource_orders:
                    loop.resource_sequence(
                        order.resource,
                        *tuple(
                            tilesight_phases[item.phase_id].at(item.window_offset)
                            for item in order.sequence
                        ),
                    )
                for edge in loop_plan.dependencies:
                    loop.after(
                        _event(edge.source, tilesight_phases),
                        _event(edge.target, tilesight_phases),
                        distance=edge.iteration_distance,
                        lag=edge.lag_s,
                        name=edge.reason,
                    )
                states: dict[str, Any] = {}
                for state in loop_plan.states:
                    states[state.id] = loop.state(
                        state.id,
                        storage=(
                            None
                            if state.storage_buffer_id is None
                            else buffers[state.storage_buffer_id]
                        ),
                    )
                for carry in loop_plan.carries:
                    loop.carry(
                        states[carry.state_id],
                        source=_event(carry.source, tilesight_phases),
                        target=_event(carry.target, tilesight_phases),
                        distance=carry.iteration_distance,
                        lag=carry.lag_s,
                    )
                for lifetime in loop_plan.pipeline_buffers:
                    loop.pipeline_buffer(
                        buffers[lifetime.buffer_id],
                        acquire=_event(lifetime.acquire, tilesight_phases),
                        release=_event(lifetime.release, tilesight_phases),
                        capacity=lifetime.capacity,
                        minimum_residence=lifetime.minimum_residence_s,
                    )

    for phase_plan in schedule.standalone_phases:
        phase = Phase(
            name=phase_plan.id,
            actor=phase_plan.actor_id,
            owner=f"{bundle.semantic.kernel_id}/standalone",
            work=_work(phase_plan.work),
        )
        plan_phases[phase_plan.id] = phase_plan
        tilesight_phases[phase_plan.id] = phase

    kernel_ir = kernel.build()
    region_ir = _lower_region(schedule.root_region, tilesight_phases)
    oracle = _make_oracle_adapter(cost_oracle, plan_phases)
    phase_to_semantic = {
        phase_id: tuple(phase.semantic_op_ids)
        for phase_id, phase in plan_phases.items()
    }
    semantic_to_phases: dict[str, list[str]] = {}
    for phase_id, semantic_ids in phase_to_semantic.items():
        for semantic_id in semantic_ids:
            semantic_to_phases.setdefault(semantic_id, []).append(phase_id)
    return LoweredTileSightProgram(
        kernel_ir=kernel_ir,
        region_ir=region_ir,
        cost_oracle=oracle,
        phase_ids=tuple(plan_phases),
        loop_ids=tuple(loop.id for loop in schedule.periodic_loops),
        facts_digest=bundle.facts_digest,
        phase_to_semantic_op_ids=phase_to_semantic,
        semantic_op_to_phase_ids={
            semantic_id: tuple(phase_ids)
            for semantic_id, phase_ids in semantic_to_phases.items()
        },
        input_summary={
            "facts_digest": bundle.facts_digest,
            "kernel": kernel_ir.summary(),
            "region": region_ir.summary(),
            "physical_grid_source": (
                "physical_facts"
                if use_physical_launch
                and bundle.physical is not None
                and bundle.physical.physical_grid is not None
                else "work_grid_fallback"
            ),
            "threads": threads,
            "residency": residency,
        },
    )


class _UnresolvedCostOracle:
    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        raise RuntimeError(f"cost requested before binding phase {phase.id!r}")


def make_gemm_op_spec(bundle: AnalysisPlanBundle) -> Any:
    """Build TileSight's semantic GEMM op from adapter-owned semantic facts."""

    from tilesight.tilesight_new_api import make_gemm

    matmuls = [
        item for item in bundle.semantic.operations if isinstance(item, MatmulOp)
    ]
    if len(matmuls) != 1:
        raise ValueError(f"expected one MatmulOp, found {len(matmuls)}")
    matmul = matmuls[0]
    buffers = {item.id: item for item in bundle.semantic.buffers}
    lhs_root, rhs_root, out_root = _trace_gemm_roots(bundle, matmul)
    return make_gemm(
        m=matmul.m,
        n=matmul.n,
        k=matmul.k,
        a_storage_dtype=buffers[lhs_root].dtype,
        b_storage_dtype=buffers[rhs_root].dtype,
        result_storage_dtype=buffers[out_root].dtype,
        compute_dtype=buffers[lhs_root].dtype,
        accumulation_dtype=buffers[matmul.accumulator.buffer_id].dtype,
    )


def bind_general_gemm_analysis_plan(
    bundle: AnalysisPlanBundle,
    *,
    arch: Any,
    options: Any | None = None,
    tma_stream_calibration: Any | None = None,
    wgmma_workload_calibration: Any | None = None,
) -> tuple[LoweredTileSightProgram, Any, Any]:
    """Bind GEMM costs on logical launch facts, then restore physical launch.

    TileSight general-GEMM v1 validates logical warp-derived thread count and
    requires auto occupancy.  Generic native execution, however, should see
    adapter-resolved physical threads/residency.  Both KernelIR objects are
    derived from the same schedule plan; only launch resolution differs.
    """

    from tilesight.tilesight_new_api import GeneralGemmOptions, bind_general_gemm

    from .general_gemm_context import bind_wave_context_to_general_gemm_oracle

    if options is None:
        options = GeneralGemmOptions()
    unresolved = _UnresolvedCostOracle()
    logical_program = lower_analysis_plan(
        bundle,
        unresolved,
        use_physical_launch=False,
    )
    op = make_gemm_op_spec(bundle)
    if tma_stream_calibration is not None:
        from .calibration import TmaStreamCalibration

        if not isinstance(tma_stream_calibration, TmaStreamCalibration):
            raise TypeError("tma_stream_calibration must be TmaStreamCalibration")
        key = tma_stream_calibration.key
        loop = bundle.schedule.periodic_loops[0]
        load_phases = tuple(
            item for item in loop.phases if item.work.engine == "tma"
        )
        request_bytes = tuple(int(item.work.bytes) for item in load_phases)
        physical_ctas = (
            prod(bundle.physical.physical_grid)
            if bundle.physical is not None
            and bundle.physical.physical_grid is not None
            else prod(bundle.schedule.work_grid)
        )
        roles = {
            item.role: item
            for item in (
                bundle.physical.thread_groups
                if bundle.physical is not None
                else ()
            )
        }
        observed = {
            "requests": len(load_phases),
            "request_bytes": request_bytes,
            "active_ctas": physical_ctas,
            "residency": (
                bundle.occupancy.resident_ctas_per_sm
                if bundle.occupancy is not None
                else None
            ),
            "stages": loop.stages,
            "producer_threads": getattr(roles.get("producer"), "threads", None),
            "consumer_threads": getattr(roles.get("consumer"), "threads", None),
        }
        expected = {
            "requests": key.requests_per_iteration,
            "request_bytes": (key.bytes_per_request,) * key.requests_per_iteration,
            "active_ctas": key.active_ctas,
            "residency": key.resident_ctas_per_sm,
            "stages": key.pipeline_stages,
            "producer_threads": key.producer_threads,
            "consumer_threads": key.consumer_threads,
        }
        if observed != expected:
            raise ValueError(
                "TMA workload calibration does not match the compiled GEMM context: "
                f"observed={observed}, expected={expected}"
            )
    if wgmma_workload_calibration is not None:
        from .calibration import WgmmaWorkloadCalibration

        if not isinstance(wgmma_workload_calibration, WgmmaWorkloadCalibration):
            raise TypeError(
                "wgmma_workload_calibration must be WgmmaWorkloadCalibration"
            )
        key = wgmma_workload_calibration.key
        loop = bundle.schedule.periodic_loops[0]
        mma_phases = tuple(item for item in loop.phases if item.work.engine == "tensor")
        if len(mma_phases) != 1:
            raise ValueError("WGMMA calibration requires exactly one tensor phase")
        mma = mma_phases[0]
        shape = tuple(int(item) for item in mma.work.attributes["shape"])
        divisors = (key.instruction_m, key.instruction_n, key.instruction_k)
        if any(extent % divisor for extent, divisor in zip(shape, divisors)):
            raise ValueError("GEMM tile is not divisible by calibrated WGMMA shape")
        instruction_count = prod(
            extent // divisor for extent, divisor in zip(shape, divisors)
        )
        instruction_groups = (
            bundle.physical.instruction_groups
            if bundle.physical is not None
            else ()
        )
        if len(instruction_groups) != 1:
            raise ValueError(
                "WGMMA workload calibration needs one compiled instruction fingerprint"
            )
        instruction = instruction_groups[0]
        roles = {
            item.role: item
            for item in (
                bundle.physical.thread_groups
                if bundle.physical is not None
                else ()
            )
        }
        active_ctas = (
            prod(bundle.physical.physical_grid)
            if bundle.physical is not None
            and bundle.physical.physical_grid is not None
            else prod(bundle.schedule.work_grid)
        )
        observed = {
            "instruction_shape": instruction.instruction_shape,
            "instructions_per_iteration": instruction_count,
            "operand_mode": instruction.operand_mode,
            "input_dtype": str(mma.work.attributes["input_dtype"]),
            "accumulator_dtype": str(mma.work.attributes["accumulator_dtype"]),
            "consumer_warpgroups_per_cta": getattr(
                roles.get("consumer"), "threads", 0
            )
            // 128,
            "active_ctas": active_ctas,
            "residency": (
                bundle.occupancy.resident_ctas_per_sm
                if bundle.occupancy is not None
                else None
            ),
            "wait_group": instruction.wait_group,
        }
        expected = {
            "instruction_shape": (
                key.instruction_m,
                key.instruction_n,
                key.instruction_k,
            ),
            "instructions_per_iteration": key.instructions_per_iteration,
            "operand_mode": key.operand_mode,
            "input_dtype": key.input_dtype,
            "accumulator_dtype": key.accumulator_dtype,
            "consumer_warpgroups_per_cta": key.consumer_warpgroups_per_cta,
            "active_ctas": key.active_ctas,
            "residency": key.resident_ctas_per_sm,
            "wait_group": key.wait_group,
        }
        if observed != expected:
            raise ValueError(
                "WGMMA workload calibration does not match compiled GEMM context: "
                f"observed={observed}, expected={expected}"
            )
    bound_oracle = bind_wave_context_to_general_gemm_oracle(
        bind_general_gemm(op, logical_program.kernel_ir, arch, options),
        tma_stream_calibration,
        wgmma_workload_calibration,
    )
    physical_program = lower_analysis_plan(
        bundle,
        unresolved,
        use_physical_launch=True,
    )
    physical_program = replace(physical_program, cost_oracle=bound_oracle)
    return physical_program, op, bound_oracle


def lower_periodic_dags(program: LoweredTileSightProgram) -> dict[str, Any]:
    return {
        loop_id: program.kernel_ir.lower_periodic(
            loop_id,
            oracle=program.cost_oracle,
        )
        for loop_id in program.loop_ids
    }


def model_analysis_plan_native(
    bundle: AnalysisPlanBundle,
    *,
    arch: Any,
    cost_oracle: PlanCostOracle,
    options: Any | None = None,
) -> tuple[LoweredTileSightProgram, Any]:
    from tilesight.tilesight_new_api import NativeModelOptions, model_native

    program = lower_analysis_plan(bundle, cost_oracle)
    if options is None:
        options = NativeModelOptions(launch_name=bundle.schedule.launch_name)
    result = model_native(
        program.kernel_ir,
        program.region_ir,
        arch,
        options,
        oracle=program.cost_oracle,
    )
    return program, result
