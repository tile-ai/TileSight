"""Built-in backend-independent workload components."""

from __future__ import annotations

from math import prod
from typing import Any, Mapping

from ..contracts import content_digest
from ..facts import AnalysisFactView
from ..models import MatmulOp, PhysicalInstructionGroupPlan, PhysicalThreadGroupPlan
from .contracts import (
    BindingCandidate,
    CalibrationObservation,
    CostEvidence,
    CostProposal,
    TargetCapabilities,
    WaveExecutionContext,
    WorkloadExecutionKey,
)
from .registry import ComponentRegistration, WorkloadModelCatalog, WorkloadModelRegistry


WGMMA_COMPONENT_SCHEMA = "wgmma_dependency_chain/v1"
TMA_COMPONENT_SCHEMA = "tma_periodic_resource_bundle/v1"
CAPACITY_COMPONENT_SCHEMA = "resource_capacity/v1"


def _candidate_id(schema: str, facts_digest: str, phase_ids: tuple[str, ...]) -> str:
    return f"candidate:{content_digest((schema, facts_digest, phase_ids))[:16]}"


def _entry_payload(entry: Any) -> Mapping[str, Any]:
    payload = getattr(entry, "payload", entry)
    if not isinstance(payload, Mapping):
        raise TypeError("calibration entry payload must be a mapping")
    return payload


def _entry_digest(entry: Any) -> str:
    digest = getattr(entry, "payload_digest", None)
    return str(digest or content_digest(dict(_entry_payload(entry))))


def _physical_instruction_map(facts: AnalysisFactView) -> dict[str, PhysicalInstructionGroupPlan]:
    physical = facts.bundle.physical
    if physical is None:
        return {}
    result: dict[str, PhysicalInstructionGroupPlan] = {}
    for index, group in enumerate(physical.instruction_groups):
        identifier = group.stable_id or (
            f"instruction_group:{group.operation}:{group.operand_mode}:"
            f"{group.instruction_shape}:{index}"
        )
        result[identifier] = group
    return result


def _physical_thread_map(facts: AnalysisFactView) -> dict[str, PhysicalThreadGroupPlan]:
    physical = facts.bundle.physical
    if physical is None:
        return {}
    return {
        group.stable_id or f"thread_group:{group.role}:{index}": group
        for index, group in enumerate(physical.thread_groups)
    }


class WgmmaDependencyChainComponent:
    component_id = WGMMA_COMPONENT_SCHEMA
    schema_version = "1"
    implementation_id = "builtin.cuda.sm90a.wgmma_dependency_chain/v1"

    def find_candidates(self, facts: AnalysisFactView) -> tuple[BindingCandidate, ...]:
        instructions = _physical_instruction_map(facts)
        candidates: list[BindingCandidate] = []
        for phase in facts.phases(resource="tensor"):
            operations = tuple(
                item for item in facts.operations(phase=phase.id) if isinstance(item, MatmulOp)
            )
            if len(operations) != 1:
                continue
            bindings = facts.physical_bindings(phase=phase.id)
            if len(bindings) != 1:
                continue
            binding = bindings[0]
            matched = tuple(
                instructions[item]
                for item in binding.physical_op_ids
                if item in instructions
            )
            if len(matched) != 1:
                continue
            operation = operations[0]
            instruction = matched[0]
            tile_shape = (operation.tile_m, operation.tile_n, operation.tile_k)
            if any(
                tile % primitive != 0
                for tile, primitive in zip(tile_shape, instruction.instruction_shape)
            ):
                continue
            instruction_count = prod(
                tile // primitive
                for tile, primitive in zip(tile_shape, instruction.instruction_shape)
            )
            loop = facts.periodic_region(phase.id)
            carried = bool(
                loop
                and any(
                    carry.source.phase_id == phase.id or carry.target.phase_id == phase.id
                    for carry in loop.carries
                )
            )
            attributes = {
                "instruction_shape": instruction.instruction_shape,
                "instructions_per_iteration": instruction_count,
                "input_dtype": phase.work.attributes.get("input_dtype"),
                "accumulator_dtype": phase.work.attributes.get("accumulator_dtype"),
                "operand_mode": instruction.operand_mode,
                "wait_group": instruction.wait_group,
                "dependency_pattern": (
                    "accumulator_carried" if carried else "independent_iteration"
                ),
                "execution_scope": binding.actor_domain.execution_scope,
                "consumer_warpgroups_per_cta": binding.actor_domain.actor_count,
                "semantic_work_flops": phase.work.flops,
            }
            candidates.append(
                BindingCandidate(
                    candidate_id=_candidate_id(self.component_id, facts.facts_digest, (phase.id,)),
                    component_schema=self.component_id,
                    facts_digest=facts.facts_digest,
                    phase_ids=(phase.id,),
                    consumed_fact_refs=(
                        f"schedule.phase:{phase.id}",
                        f"semantic.operation:{operation.stable_id or operation.id}",
                        f"physical.instruction:{instruction.stable_id}",
                    ),
                    attributes=attributes,
                    diagnostics=binding.diagnostics,
                )
            )
        return tuple(candidates)

    def build_key(self, candidate: BindingCandidate) -> WorkloadExecutionKey:
        attrs = candidate.attributes
        return WorkloadExecutionKey(
            "1",
            "wgmma_dependency_chain",
            workload={
                "instruction_shape": attrs["instruction_shape"],
                "instructions_per_iteration": attrs["instructions_per_iteration"],
                "input_dtype": attrs["input_dtype"],
                "accumulator_dtype": attrs["accumulator_dtype"],
                "dependency_pattern": attrs["dependency_pattern"],
                "wait_group": attrs["wait_group"],
            },
            implementation={
                "operand_mode": attrs["operand_mode"],
                "execution_scope": attrs["execution_scope"],
                "consumer_warpgroups_per_cta": attrs["consumer_warpgroups_per_cta"],
            },
        )

    def decode_calibration(self, entry: Any) -> CalibrationObservation:
        payload = _entry_payload(entry)
        return CalibrationObservation(
            "h200-wgmma-chain/v1",
            metrics={
                "dependent_latency_s_per_iteration": payload[
                    "dependent_latency_s_per_iteration"
                ]
            },
            payload_digest=_entry_digest(entry),
            provenance=payload.get("provenance", {}),
        )

    def resolve(
        self,
        candidate: BindingCandidate,
        observation: CalibrationObservation,
        wave: WaveExecutionContext,
    ) -> CostProposal:
        key = self.build_key(candidate)
        value = float(observation.metrics["dependent_latency_s_per_iteration"])
        evidence = CostEvidence(
            evidence_id=f"evidence:{content_digest((candidate.candidate_id, observation.payload_digest, 'latency'))[:16]}",
            component_schema=self.component_id,
            target_phase_ids=candidate.phase_ids,
            timing_component="completion_latency",
            value_s=value,
            source_kind="measured",
            workload_key_digest=key.digest,
            payload_digest=observation.payload_digest,
            attributes={"wave_kind": wave.wave_kind},
        )
        return CostProposal(
            self.component_id,
            self.implementation_id,
            candidate.candidate_id,
            candidate.facts_digest,
            (evidence,),
        )


class TmaPeriodicResourceBundleComponent:
    component_id = TMA_COMPONENT_SCHEMA
    schema_version = "1"
    implementation_id = "builtin.cuda.sm90a.tma_periodic_bundle/v1"

    def find_candidates(self, facts: AnalysisFactView) -> tuple[BindingCandidate, ...]:
        threads = _physical_thread_map(facts)
        candidates: list[BindingCandidate] = []
        for loop in facts.bundle.schedule.periodic_loops if facts.bundle.schedule else ():
            for actor in loop.actors:
                occurrences = facts.resource_sequence(
                    actor=actor.id,
                    region=loop.id,
                    resource="tma",
                )
                if not occurrences:
                    continue
                phases = tuple(facts.phase(item.phase_id) for item in occurrences)
                bindings = tuple(
                    binding
                    for phase in phases
                    for binding in facts.physical_bindings(phase=phase.id)
                )
                if len(bindings) != len(phases):
                    continue
                actor_domains = {binding.actor_domain for binding in bindings}
                if len(actor_domains) != 1:
                    continue
                physical_thread_groups = {
                    identifier: threads[identifier]
                    for binding in bindings
                    for identifier in binding.physical_op_ids
                    if identifier in threads
                }
                producer_threads = (
                    next(iter(physical_thread_groups.values())).threads
                    if len(physical_thread_groups) == 1
                    else None
                )
                request_bytes = tuple(int(phase.work.bytes) for phase in phases)
                consumer_phases = tuple(
                    phase for phase in loop.phases if phase.work.engine == "tensor"
                )
                consumer_warpgroups = tuple(
                    binding.actor_domain.actor_count
                    for phase in consumer_phases
                    for binding in facts.physical_bindings(phase=phase.id)
                )
                attributes = {
                    "request_bytes": request_bytes,
                    "requests_per_iteration": len(phases),
                    "pipeline_stages": loop.stages,
                    "producer_threads": producer_threads,
                    "producer_execution_scope": next(iter(actor_domains)).execution_scope,
                    "consumer_shared_bytes_per_iteration": sum(request_bytes),
                    "consumer_warpgroups_per_cta": (
                        consumer_warpgroups[0] if len(set(consumer_warpgroups)) == 1 else None
                    ),
                    "request_pattern": "actor_issue_sequence",
                }
                phase_ids = tuple(phase.id for phase in phases)
                candidates.append(
                    BindingCandidate(
                        candidate_id=_candidate_id(self.component_id, facts.facts_digest, phase_ids),
                        component_schema=self.component_id,
                        facts_digest=facts.facts_digest,
                        phase_ids=phase_ids,
                        consumed_fact_refs=(
                            f"schedule.periodic_loop:{loop.id}",
                            f"schedule.actor:{actor.id}",
                            *(f"schedule.phase:{phase.id}" for phase in phases),
                        ),
                        attributes=attributes,
                        diagnostics=tuple(
                            diagnostic for binding in bindings for diagnostic in binding.diagnostics
                        ),
                    )
                )
        return tuple(candidates)

    def build_key(self, candidate: BindingCandidate) -> WorkloadExecutionKey:
        attrs = candidate.attributes
        return WorkloadExecutionKey(
            "1",
            "tma_periodic_resource_bundle",
            workload={
                "request_bytes": attrs["request_bytes"],
                "requests_per_iteration": attrs["requests_per_iteration"],
                "pipeline_stages": attrs["pipeline_stages"],
                "request_pattern": attrs["request_pattern"],
                "consumer_shared_bytes_per_iteration": attrs[
                    "consumer_shared_bytes_per_iteration"
                ],
            },
            implementation={
                "producer_threads": attrs["producer_threads"],
                "producer_execution_scope": attrs["producer_execution_scope"],
                "consumer_warpgroups_per_cta": attrs[
                    "consumer_warpgroups_per_cta"
                ],
            },
        )

    def decode_calibration(self, entry: Any) -> CalibrationObservation:
        payload = _entry_payload(entry)
        projection = getattr(entry, "projection", None) or {}
        return CalibrationObservation(
            "h200-tma-periodic-bundle/v1",
            metrics={
                "steady_service_s_per_iteration": payload[
                    "steady_service_s_per_iteration"
                ],
                "phase_projection": projection.get(
                    "phase_weights", payload.get("phase_projection", ())
                ),
            },
            payload_digest=_entry_digest(entry),
            provenance=payload.get("provenance", {}),
        )

    def resolve(
        self,
        candidate: BindingCandidate,
        observation: CalibrationObservation,
        wave: WaveExecutionContext,
    ) -> CostProposal:
        ratios = tuple(float(value) for value in observation.metrics["phase_projection"])
        if len(ratios) != len(candidate.phase_ids) or abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError("TMA aggregate calibration requires an explicit normalized phase_projection")
        total = float(observation.metrics["steady_service_s_per_iteration"])
        key = self.build_key(candidate)
        evidence = tuple(
            CostEvidence(
                evidence_id=f"evidence:{content_digest((candidate.candidate_id, observation.payload_digest, phase_id))[:16]}",
                component_schema=self.component_id,
                target_phase_ids=(phase_id,),
                timing_component="resource_service",
                value_s=total * ratio,
                source_kind="projected",
                resource="tma",
                workload_key_digest=key.digest,
                payload_digest=observation.payload_digest,
                attributes={
                    "aggregate_service_s": total,
                    "projection_ratio": ratio,
                    "wave_kind": wave.wave_kind,
                },
            )
            for phase_id, ratio in zip(candidate.phase_ids, ratios)
        )
        return CostProposal(
            self.component_id,
            self.implementation_id,
            candidate.candidate_id,
            candidate.facts_digest,
            evidence,
        )


class ResourceCapacityComponent:
    component_id = CAPACITY_COMPONENT_SCHEMA
    schema_version = "1"
    implementation_id = "builtin.resource_capacity/v1"

    def find_candidates(self, facts: AnalysisFactView) -> tuple[BindingCandidate, ...]:
        return tuple(
            BindingCandidate(
                candidate_id=_candidate_id(self.component_id, facts.facts_digest, (phase.id,)),
                component_schema=self.component_id,
                facts_digest=facts.facts_digest,
                phase_ids=(phase.id,),
                consumed_fact_refs=(f"schedule.phase:{phase.id}",),
                attributes={
                    "resource": "tensor",
                    "work_flops": phase.work.flops,
                    "input_dtype": phase.work.attributes.get("input_dtype"),
                },
            )
            for phase in facts.phases(resource="tensor")
        )

    def build_key(self, candidate: BindingCandidate) -> WorkloadExecutionKey:
        return WorkloadExecutionKey(
            "1",
            "resource_capacity",
            workload={
                "resource": candidate.attributes["resource"],
                "input_dtype": candidate.attributes["input_dtype"],
            },
        )

    def decode_calibration(self, entry: Any) -> CalibrationObservation:
        payload = _entry_payload(entry)
        return CalibrationObservation(
            "h200-resource-capacity/v1",
            metrics={"capacity_per_second": payload["capacity_per_second"]},
            payload_digest=_entry_digest(entry),
            provenance=payload.get("provenance", {}),
        )

    def resolve(
        self,
        candidate: BindingCandidate,
        observation: CalibrationObservation,
        wave: WaveExecutionContext,
    ) -> CostProposal:
        capacity = float(observation.metrics["capacity_per_second"])
        if capacity <= 0.0:
            raise ValueError("resource capacity must be positive")
        key = self.build_key(candidate)
        # The calibrated capacity is device-wide, while one schedule phase
        # describes the work of one active CTA.  TileSight's shared tensor
        # resource therefore consumes the aggregate work issued in this wave.
        service = float(candidate.attributes["work_flops"]) * wave.active_ctas / capacity
        evidence = CostEvidence(
            evidence_id=f"evidence:{content_digest((candidate.candidate_id, observation.payload_digest, 'capacity'))[:16]}",
            component_schema=self.component_id,
            target_phase_ids=candidate.phase_ids,
            timing_component="resource_service",
            value_s=service,
            source_kind="capacity",
            resource=str(candidate.attributes["resource"]),
            workload_key_digest=key.digest,
            payload_digest=observation.payload_digest,
            attributes={
                "wave_kind": wave.wave_kind,
                "active_ctas": wave.active_ctas,
                "capacity_scope": "device",
            },
        )
        return CostProposal(
            self.component_id,
            self.implementation_id,
            candidate.candidate_id,
            candidate.facts_digest,
            (evidence,),
        )


def builtin_workload_model_catalog() -> WorkloadModelCatalog:
    catalog = WorkloadModelCatalog()
    common = {
        "supported_fact_schemas": ("0.3",),
        "target_kinds": ("cuda",),
        "target_arches": ("sm_90a",),
        "distribution": "tilesight-for-tilelang",
        "distribution_version": "0.2.0",
    }
    catalog.register(
        ComponentRegistration(
            WGMMA_COMPONENT_SCHEMA,
            WgmmaDependencyChainComponent.implementation_id,
            WgmmaDependencyChainComponent,
            calibration_schemas=("h200-wgmma-chain/v1",),
            **common,
        )
    )
    catalog.register(
        ComponentRegistration(
            TMA_COMPONENT_SCHEMA,
            TmaPeriodicResourceBundleComponent.implementation_id,
            TmaPeriodicResourceBundleComponent,
            calibration_schemas=("h200-tma-periodic-bundle/v1",),
            **common,
        )
    )
    catalog.register(
        ComponentRegistration(
            CAPACITY_COMPONENT_SCHEMA,
            ResourceCapacityComponent.implementation_id,
            ResourceCapacityComponent,
            calibration_schemas=("h200-resource-capacity/v1",),
            **common,
        )
    )
    return catalog


def default_workload_model_registry(target: TargetCapabilities) -> WorkloadModelRegistry:
    catalog = builtin_workload_model_catalog()
    catalog.index_entry_points()
    return catalog.freeze(target)


__all__ = [
    "CAPACITY_COMPONENT_SCHEMA",
    "ResourceCapacityComponent",
    "TMA_COMPONENT_SCHEMA",
    "TmaPeriodicResourceBundleComponent",
    "WGMMA_COMPONENT_SCHEMA",
    "WgmmaDependencyChainComponent",
    "builtin_workload_model_catalog",
    "default_workload_model_registry",
]
