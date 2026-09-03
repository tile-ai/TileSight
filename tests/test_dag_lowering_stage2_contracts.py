from __future__ import annotations

import ast
import itertools
import json
import os
import subprocess
import sys
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

from tilesight_for_tilelang.lowering import (
    AccessProjectionSet,
    ActorAssignment,
    AnalysisIncompleteError,
    CalibrationBinding,
    CalibrationRequirement,
    CalibrationSlot,
    CostBindingDescriptor,
    DimensionProvenance,
    FieldProvenance,
    InterpretedWork,
    LaunchModelBinding,
    LaunchTopologyBinding,
    LogicalWorkSpec,
    LoweringEvidence,
    LoweringEvidenceRecord,
    LoweringRequestTemplate,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    MultiplicityMirror,
    NativeExecutionBinding,
    NonExecutableIRSummary,
    PhaseTopologyCostContext,
    PhaseWorkProjection,
    PipelineReleaseRequirement,
    ReadinessFacts,
    ResidentFixedOrderBinding,
    ResidentScheduleBinding,
    ResourceOrderBinding,
    ResultObservations,
    SearchConfigBinding,
    SemanticAnalysisReport,
    SmallTileLatencyBinding,
    StructuralProbeReceipt,
    SynchronizationWork,
    TileSightReadinessSuite,
    TopologySummary,
    WorkComponentDescriptor,
    WorkComponentRegistry,
    WorkEvidence,
    WorkFacet,
    builtin_work_component_registry,
    decode_lowering_contract,
    derive_result_state,
    encode_lowering_contract,
    join_status,
    resolve_pipeline_releases,
    strict_result,
    validate_actor_assignments,
    validate_pipeline_release_bindings,
    validate_resource_orders,
    validate_tilesight_readiness,
)
from tilesight_for_tilelang.models import Diagnostic

ROOT = Path(__file__).resolve().parents[1]


def _provenance(
    prefix: str,
    names: tuple[str, ...],
    *,
    source_kind: str | None = None,
) -> tuple[FieldProvenance, ...]:
    return tuple(
        FieldProvenance(
            field=f"{prefix}.{name}",
            source_kind=source_kind
            or ("semantic_fact" if prefix == "launch" else "model_policy"),
            source_ids=(f"fact:{prefix}:{name}",),
            dimensions=tuple(
                DimensionProvenance(
                    axis=axis,
                    source_kind=(
                        "periodic_container_projection"
                        if source_kind == "periodic_container_projection"
                        else "semantic_extent"
                    ),
                    source_ids=(f"fact:{prefix}:{name}:{axis}",),
                )
                for axis in range(1 if name == "cluster" else 3)
            )
            if prefix == "launch" and name in {"work_grid", "physical_grid", "cluster"}
            else (),
        )
        for name in names
    )


def _launch(scope: str = "periodic_dag") -> LaunchModelBinding:
    names = (
        "name",
        "work_grid",
        "physical_grid",
        "threads",
        "cluster",
        "residency",
        "scheduler",
        "swizzle",
    )
    return LaunchModelBinding(
        name="anchor",
        work_grid=(8, 8, 1),
        physical_grid=(8, 8, 1),
        threads=128,
        cluster=(1,),
        residency="auto",
        scheduler="adapter_periodic_container_v1",
        swizzle=(),
        provenance=_provenance(
            "launch",
            names,
            source_kind=(
                "periodic_container_projection"
                if scope == "periodic_dag"
                else "semantic_fact"
            ),
        ),
    )


def _native() -> NativeExecutionBinding:
    names = (
        "ii_mode",
        "unroll_threshold",
        "max_inline_iterations",
        "max_finite_iterations",
        "cost_source",
        "launch_name",
        "launch_topology",
        "multi_cta_policy",
        "boundary_policy",
        "wave_policy",
        "liveness_policy",
        "kernel_launch_s",
        "host_dispatch_s",
        "reject_proven_infeasible",
    )
    return NativeExecutionBinding(
        ii_mode="periodic_best",
        unroll_threshold=8,
        max_inline_iterations=64,
        max_finite_iterations=4096,
        cost_source="fusion_aware_oracle",
        launch_name="anchor",
        launch_topology=LaunchTopologyBinding(kind="single"),
        multi_cta_policy="reject",
        resident_schedule=None,
        resident_ctas_per_sm=None,
        boundary_policy="periodic_witness",
        wave_policy="native",
        liveness_policy="require_witness",
        small_tile=None,
        kernel_launch_s=0.0,
        host_dispatch_s=0.0,
        reject_proven_infeasible=True,
        provenance=_provenance("native_execution", names),
    )


def _request(scope: str = "periodic_dag") -> LoweringRequestTemplate:
    if scope == "periodic_dag":
        return LoweringRequestTemplate(
            request_id="request.periodic",
            scope="periodic_dag",
            numeric_scope="semantic_loop_steady_ii",
            parameter_bindings=(("k", 1024),),
            periodic_region_ids=("region.k",),
            launch_binding=_launch(scope),
        )
    return LoweringRequestTemplate(
        request_id="request.native",
        scope="full_native",
        numeric_scope="kernel_duration_no_host_dispatch",
        parameter_bindings=(("k", 1024),),
        root_region_id="region.root",
        launch_binding=_launch(scope),
        native_execution=_native(),
    )


def _evidence() -> LoweringEvidence:
    return LoweringEvidence(
        (
            LoweringEvidenceRecord(
                evidence_id="evidence:1",
                kind="contract_test",
                semantic_fact_ids=("fact:1",),
                proof="constructed complete fixture",
            ),
        )
    )


def _ready_facts(scope: str = "periodic_dag") -> ReadinessFacts:
    request = _request(scope)
    region_ids = (
        request.periodic_region_ids
        if scope == "periodic_dag"
        else (request.root_region_id,)
    )
    fingerprint = f"fingerprint:{scope}"
    probe_status = (
        "lower_periodic_passed_result_discarded"
        if scope == "periodic_dag"
        else "official_ir_assembled_model_deferred_to_numeric"
    )
    return ReadinessFacts(
        semantic_status="complete",
        work_status="complete",
        topology_status="complete",
        phase_partition_complete=True,
        dependencies_complete=True,
        carries_complete=True,
        pipeline_complete=True,
        actors_complete=True,
        resource_declarations_complete=True,
        resource_orders_complete=True,
        multiplicity_complete=True,
        component_selection_complete=True,
        calibration_key_skeleton_complete=True,
        context_requirements_complete=True,
        production_timing_absent=True,
        static_assembly_status="passed",
        official_probe_status=probe_status,
        request_template=request,
        selected_region_ids=region_ids,
        selected_phase_ids=("phase:1",),
        actor_assignments=(
            ActorAssignment(
                actor_id="actor:1",
                role="tensor",
                phase_ids=("phase:1",),
                sequence=("phase:1",),
                execution_scope="cta",
            ),
        ),
        cost_bindings=(
            CostBindingDescriptor(
                phase_id="phase:1",
                component_id="component:1",
                accepted_work_schema="tl.work/v1",
                logical_resources=("tensor",),
                calibration_key_fields=(("dtype", "float16"),),
                context_fields=(),
            ),
        ),
        resource_orders=(
            ResourceOrderBinding(
                resource="tensor",
                phase_ids=("phase:1",),
                evidence_ids=("evidence:1",),
            ),
        ),
        dependency_ids=(),
        carry_ids=(),
        pipeline_buffer_ids=(),
        multiplicity_entry_ids=("multiplicity:1",),
        calibration_requirements=(
            CalibrationRequirement(
                phase_id="phase:1",
                component_id="component:1",
                calibration_key_fields=(("dtype", "float16"),),
                logical_resources=("tensor",),
                context_fields=(),
            ),
        ),
        non_executable_summary=NonExecutableIRSummary(
            scope=scope,
            kernel_name="anchor",
            selected_region_ids=region_ids,
            phase_count=1,
            actor_count=1,
            dependency_count=0,
            carry_count=0,
            pipeline_buffer_count=0,
            resource_sequence_count=1,
            multiplicity_entry_count=1,
            structure_fingerprint=fingerprint,
        ),
        probe_receipt=StructuralProbeReceipt(
            scope=scope,
            official_api="official.api",
            tilesight_revision="48e4158",
            structure_fingerprint=fingerprint,
            phase_count=1,
            status=probe_status,
        ),
        evidence=_evidence(),
    )


class NativePolicyMirrorContractTest(unittest.TestCase):
    def test_native_policy_values_match_pinned_public_api(self):
        native = _native()
        for field, invalid in (
            ("ii_mode", "best"),
            ("cost_source", "oracle"),
            ("multi_cta_policy", "waves"),
            ("boundary_policy", "exact"),
            ("wave_policy", "exact"),
            ("liveness_policy", "periodic"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(native, **{field: invalid})
        replace(native, unroll_threshold=0, max_inline_iterations=0)
        with self.assertRaisesRegex(ValueError, ">= unroll_threshold"):
            replace(native, unroll_threshold=2, max_inline_iterations=1)
        with self.assertRaisesRegex(ValueError, "must not contain"):
            replace(native, launch_name="invalid/name")
        with self.assertRaisesRegex(ValueError, "must not contain"):
            replace(_launch("full_native"), name="invalid/name")

    def test_launch_topology_conditional_contract(self):
        LaunchTopologyBinding(kind="single")
        LaunchTopologyBinding(kind="resident")
        LaunchTopologyBinding(kind="ordinary_cluster", cluster_size=2)
        LaunchTopologyBinding(
            kind="cooperative_cluster",
            cluster_size=2,
            operand_plan=(("A", "multicast"),),
        )
        with self.assertRaisesRegex(ValueError, "cluster_size>1"):
            LaunchTopologyBinding(kind="ordinary_cluster")
        with self.assertRaisesRegex(ValueError, "requires an operand_plan"):
            LaunchTopologyBinding(kind="cooperative_cluster", cluster_size=2)
        with self.assertRaisesRegex(ValueError, "only valid"):
            LaunchTopologyBinding(kind="single", operand_plan=(("A", "duplicate"),))

    def test_small_tile_and_resident_schedule_contracts(self):
        SmallTileLatencyBinding(
            load_phases=("load",),
            fixed_load_latency_s=1e-7,
            outstanding_credits=2,
        )
        with self.assertRaisesRegex(ValueError, "load_phases"):
            SmallTileLatencyBinding(fixed_load_latency_s=1e-7)
        fixed = ResidentFixedOrderBinding("tensor", ((0, "gemm"), (1, "gemm")))
        resident = ResidentScheduleBinding(
            resident_ctas=2,
            resource_scopes=(("tensor", "sm_shared"),),
            fixed_orders=(fixed,),
            search_config=SearchConfigBinding(strategy="exact"),
        )
        replace(
            _native(),
            launch_topology=LaunchTopologyBinding(kind="resident"),
            multi_cta_policy="constructive_best",
            resident_schedule=resident,
            resident_ctas_per_sm=2,
        )
        with self.assertRaisesRegex(ValueError, "requires resident_schedule"):
            replace(_native(), multi_cta_policy="constructive_best")
        with self.assertRaisesRegex(ValueError, "outside the resident group"):
            replace(resident, resident_ctas=1)

    def test_readiness_rejects_native_cross_contract_mismatch(self):
        facts = _ready_facts("full_native")
        native = facts.request_template.native_execution
        for changed in (
            replace(native, launch_name="other"),
            replace(
                native,
                launch_topology=LaunchTopologyBinding(
                    kind="ordinary_cluster", cluster_size=2
                ),
            ),
        ):
            with self.subTest(native=changed):
                request = replace(facts.request_template, native_execution=changed)
                report = validate_tilesight_readiness(
                    request_id=request.request_id,
                    facts=replace(facts, request_template=request),
                )
                self.assertEqual(report.readiness, "not_ready")


class ReadinessContractTest(unittest.TestCase):
    def test_complete_except_cost_ignores_only_payload_and_timing(self):
        for scope in ("periodic_dag", "full_native"):
            with self.subTest(scope=scope):
                facts = _ready_facts(scope)
                report = validate_tilesight_readiness(
                    request_id=facts.request_template.request_id,
                    facts=facts,
                )
                self.assertEqual(report.readiness, "complete_except_cost")
                for payloads, timing in itertools.product((False, True), repeat=2):
                    mutated = replace(
                        facts,
                        calibration_payloads_complete=payloads,
                        timing_complete=timing,
                    )
                    observed = validate_tilesight_readiness(
                        request_id=facts.request_template.request_id,
                        facts=mutated,
                    )
                    self.assertEqual(observed.readiness, "complete_except_cost")

    def test_every_static_completeness_flag_is_required(self):
        fields = (
            "phase_partition_complete",
            "dependencies_complete",
            "carries_complete",
            "pipeline_complete",
            "actors_complete",
            "resource_declarations_complete",
            "resource_orders_complete",
            "multiplicity_complete",
            "component_selection_complete",
            "calibration_key_skeleton_complete",
            "context_requirements_complete",
            "production_timing_absent",
        )
        facts = _ready_facts()
        for name in fields:
            with self.subTest(name=name):
                report = validate_tilesight_readiness(
                    request_id=facts.request_template.request_id,
                    facts=replace(facts, **{name: False}),
                )
                self.assertEqual(report.readiness, "not_ready")
                self.assertEqual(report.official_probe_status, "not_run")

    def test_template_instantiation_binds_typed_slots_without_payload_guessing(self):
        native = replace(_native(), kernel_launch_s=None)
        template = replace(
            _request("full_native"),
            native_execution=native,
            calibration_slots=(
                CalibrationSlot(
                    "slot.kernel_launch",
                    "native_execution.kernel_launch_s",
                    "float",
                ),
            ),
        )
        facts = replace(_ready_facts("full_native"), request_template=template)
        report = validate_tilesight_readiness(
            request_id=template.request_id,
            facts=facts,
        )
        self.assertEqual(report.readiness, "complete_except_cost")
        request = template.instantiate({"slot.kernel_launch": 1.25e-6})
        self.assertEqual(
            request.calibration_bindings[0].target_path,
            template.calibration_slots[0].target_path,
        )
        self.assertEqual(request.calibration_bindings[0].value, 1.25e-6)
        self.assertEqual(request.native_execution.kernel_launch_s, 1.25e-6)
        self.assertEqual(request.native_execution.missing_required_fields(), ())
        with self.assertRaises(TypeError):
            template.instantiate({"slot.kernel_launch": "1.25e-6"})
        with self.assertRaisesRegex(ValueError, "slot mismatch"):
            template.instantiate({})
        with self.assertRaisesRegex(ValueError, "unknown calibration target_path"):
            CalibrationSlot("slot.unknown", "native.unknown", "float")
        with self.assertRaisesRegex(ValueError, "target schema version"):
            CalibrationSlot(
                "slot.version",
                "native_execution.kernel_launch_s",
                "float",
                "future/v2",
            )
        with self.assertRaisesRegex(ValueError, "unknown calibration binding target"):
            CalibrationBinding(
                "slot",
                "native.unknown",
                123,
                "int",
                "tilesight-native-options/v1",
            )
        contradictory = replace(request.calibration_bindings[0], value=2.5e-6)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            replace(request, calibration_bindings=(contradictory,))

    def test_each_launch_field_and_provenance_is_required(self):
        facts = _ready_facts()
        launch = facts.request_template.launch_binding
        for name in (
            "name",
            "work_grid",
            "physical_grid",
            "threads",
            "cluster",
            "residency",
            "scheduler",
            "swizzle",
        ):
            with self.subTest(field=name):
                request = replace(
                    facts.request_template,
                    launch_binding=replace(launch, **{name: None}),
                )
                report = validate_tilesight_readiness(
                    request_id=request.request_id,
                    facts=replace(facts, request_template=request),
                )
                self.assertEqual(report.readiness, "not_ready")
            with self.subTest(provenance=name):
                request = replace(
                    facts.request_template,
                    launch_binding=replace(
                        launch,
                        provenance=tuple(
                            item
                            for item in launch.provenance
                            if item.field != f"launch.{name}"
                        ),
                    ),
                )
                report = validate_tilesight_readiness(
                    request_id=request.request_id,
                    facts=replace(facts, request_template=request),
                )
                self.assertEqual(report.readiness, "not_ready")

    def test_symbolic_grid_and_unknown_dimension_do_not_claim_readiness(self):
        facts = _ready_facts()
        launch = facts.request_template.launch_binding
        symbolic = replace(launch, work_grid=("n", 8, 1))
        unknown = replace(
            launch,
            provenance=tuple(
                replace(
                    item,
                    dimensions=tuple(
                        replace(dimension, source_kind="unknown_default")
                        if item.field == "launch.work_grid" and dimension.axis == 0
                        else dimension
                        for dimension in item.dimensions
                    ),
                )
                for item in launch.provenance
            ),
        )
        for changed in (symbolic, unknown):
            request = replace(facts.request_template, launch_binding=changed)
            report = validate_tilesight_readiness(
                request_id=request.request_id,
                facts=replace(facts, request_template=request),
            )
            self.assertEqual(report.readiness, "not_ready")

    def test_each_required_native_field_and_provenance_is_required(self):
        facts = _ready_facts("full_native")
        native = facts.request_template.native_execution
        required = (
            "ii_mode",
            "unroll_threshold",
            "max_inline_iterations",
            "max_finite_iterations",
            "cost_source",
            "launch_name",
            "launch_topology",
            "multi_cta_policy",
            "boundary_policy",
            "wave_policy",
            "liveness_policy",
            "kernel_launch_s",
            "host_dispatch_s",
            "reject_proven_infeasible",
        )
        for name in required:
            with self.subTest(field=name):
                request = replace(
                    facts.request_template,
                    native_execution=replace(native, **{name: None}),
                )
                report = validate_tilesight_readiness(
                    request_id=request.request_id,
                    facts=replace(facts, request_template=request),
                )
                self.assertEqual(report.readiness, "not_ready")
            with self.subTest(provenance=name):
                request = replace(
                    facts.request_template,
                    native_execution=replace(
                        native,
                        provenance=tuple(
                            item
                            for item in native.provenance
                            if item.field != f"native_execution.{name}"
                        ),
                    ),
                )
                report = validate_tilesight_readiness(
                    request_id=request.request_id,
                    facts=replace(facts, request_template=request),
                )
                self.assertEqual(report.readiness, "not_ready")

    def test_concrete_optional_native_field_requires_provenance(self):
        facts = _ready_facts("full_native")
        native = replace(
            facts.request_template.native_execution,
            small_tile=SmallTileLatencyBinding(),
        )
        request = replace(facts.request_template, native_execution=native)
        report = validate_tilesight_readiness(
            request_id=request.request_id,
            facts=replace(facts, request_template=request),
        )
        self.assertEqual(report.readiness, "not_ready")

    def test_field_provenance_rejects_unknown_source_kind(self):
        with self.assertRaises(ValueError):
            FieldProvenance(
                field="launch.name",
                source_kind="invented",
                source_ids=("fact",),
            )

    def test_missing_request_summary_probe_or_component_is_not_ready(self):
        facts = _ready_facts()
        for changes in (
            {"request_template": None},
            {"non_executable_summary": None},
            {"probe_receipt": None},
            {"static_assembly_status": "not_run"},
            {"official_probe_status": "not_run"},
        ):
            with self.subTest(changes=changes):
                report = validate_tilesight_readiness(
                    request_id="request.periodic", facts=replace(facts, **changes)
                )
                self.assertEqual(report.readiness, "not_ready")

    def test_probe_failure_status_is_preserved_without_numeric_artifact(self):
        facts = _ready_facts()
        report = validate_tilesight_readiness(
            request_id=facts.request_template.request_id,
            facts=replace(
                facts,
                official_probe_status="failed",
                probe_receipt=None,
            ),
        )
        self.assertEqual(report.readiness, "failed")
        self.assertEqual(report.official_probe_status, "failed")
        self.assertIsNone(report.probe_receipt)

    def test_stale_probe_evidence_becomes_typed_internal_failure(self):
        facts = _ready_facts()
        stale = replace(facts.probe_receipt, structure_fingerprint="stale")
        report = validate_tilesight_readiness(
            request_id=facts.request_template.request_id,
            facts=replace(facts, probe_receipt=stale),
        )
        self.assertEqual(report.readiness, "failed")
        self.assertIsNone(report.probe_receipt)
        self.assertIn(
            "DAG_READINESS_INTERNAL_MISMATCH",
            {item.code for item in report.blockers},
        )

    def test_request_and_selector_mismatch_return_failure_without_throwing(self):
        facts = _ready_facts()
        mutations = (
            ("other.request", facts),
            (
                facts.request_template.request_id,
                replace(facts, selected_region_ids=("region.other",)),
            ),
        )
        for request_id, changed in mutations:
            with self.subTest(request_id=request_id):
                report = validate_tilesight_readiness(
                    request_id=request_id, facts=changed
                )
                self.assertEqual(report.readiness, "failed")
                self.assertIsNone(report.probe_receipt)

    def test_phase_component_calibration_and_resource_closure_is_checked(self):
        facts = _ready_facts()
        mutations = (
            {"selected_phase_ids": ("phase:1", "phase:2")},
            {"cost_bindings": ()},
            {"calibration_requirements": ()},
            {"resource_orders": ()},
            {"actor_assignments": ()},
            {
                "non_executable_summary": replace(
                    facts.non_executable_summary, phase_count=2
                )
            },
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                report = validate_tilesight_readiness(
                    request_id=facts.request_template.request_id,
                    facts=replace(facts, **mutation),
                )
                self.assertEqual(report.readiness, "failed")
                self.assertIsNone(report.probe_receipt)

    def test_equivalent_closure_permutations_have_one_canonical_digest(self):
        facts = _ready_facts()
        binding1 = facts.cost_bindings[0]
        binding2 = replace(binding1, phase_id="phase:2")
        requirement1 = facts.calibration_requirements[0]
        requirement2 = replace(requirement1, phase_id="phase:2")
        actor2 = replace(
            facts.actor_assignments[0],
            actor_id="actor:2",
            phase_ids=("phase:2",),
            sequence=("phase:2",),
        )
        order = replace(facts.resource_orders[0], phase_ids=("phase:1", "phase:2"))
        summary = replace(
            facts.non_executable_summary,
            phase_count=2,
            actor_count=2,
        )
        probe = replace(facts.probe_receipt, phase_count=2)
        common = replace(
            facts,
            selected_phase_ids=("phase:1", "phase:2"),
            actor_assignments=(facts.actor_assignments[0], actor2),
            resource_orders=(order,),
            non_executable_summary=summary,
            probe_receipt=probe,
        )
        first = replace(
            common,
            cost_bindings=(binding1, binding2),
            calibration_requirements=(requirement1, requirement2),
        )
        reversed_input = replace(
            common,
            cost_bindings=(binding2, binding1),
            calibration_requirements=(requirement2, requirement1),
            actor_assignments=(actor2, facts.actor_assignments[0]),
        )
        reports = tuple(
            validate_tilesight_readiness(
                request_id=item.request_template.request_id, facts=item
            )
            for item in (first, reversed_input)
        )
        self.assertTrue(
            all(item.readiness == "complete_except_cost" for item in reports)
        )
        self.assertEqual(
            reports[0].static_closure_receipt.closure_digest,
            reports[1].static_closure_receipt.closure_digest,
        )
        self.assertEqual(
            tuple(item.phase_id for item in reports[1].calibration_requirements),
            ("phase:1", "phase:2"),
        )


class ComponentAndAuthorityContractTest(unittest.TestCase):
    def _work(self):
        return LogicalWorkSpec(
            schema_version="tl.work/v1",
            kind="contraction",
            flops=2 * 128 * 128 * 32,
            bytes=0,
            attrs=(("dtype", "float16"), ("shape", (128, 128, 32))),
            source_operation_ids=("operation:gemm",),
        )

    def _topology_context(self):
        return PhaseTopologyCostContext(
            phase_id="phase:gemm",
            semantic_threads=128,
            pipeline_stages="not_applicable",
            dependency_pattern=(),
            evidence_ids=(),
        )

    def _projection(self, work=None, *, access_status="complete"):
        work = work or self._work()
        compute_evidence = WorkEvidence(
            evidence_id="evidence:compute",
            operation_ids=("operation:gemm",),
            semantic_fact_ids=("operation:gemm",),
            formula="fixture",
            unit="flop",
            proof_kind="exact",
        )
        access_evidence = WorkEvidence(
            evidence_id="evidence:access",
            operation_ids=("operation:gemm",),
            semantic_fact_ids=("operation:gemm",),
            formula="fixture",
            unit="bytes",
            proof_kind="exact" if access_status == "complete" else access_status,
        )
        access = WorkFacet(
            "access",
            access_status,
            AccessProjectionSet(
                access_scopes=()
                if access_status == "complete"
                else ("fragment",),
                read_bytes=0 if access_status == "complete" else None,
                write_bytes=0 if access_status == "complete" else None,
                unproved_access_ids=("access:fixture",)
                if access_status != "complete"
                else (),
            ),
            (access_evidence,),
            ()
            if access_status == "complete"
            else (
                Diagnostic(
                    code="TEST_ACCESS_INCOMPLETE",
                    severity="error",
                    message="fixture",
                    category="unsupported",
                    stage="test",
                    boundary="test",
                ),
            ),
        )
        interpreted = InterpretedWork(
            operation_id="operation:gemm",
            compute=WorkFacet("compute", "complete", work, (compute_evidence,)),
            access=access,
        )
        return PhaseWorkProjection("phase:gemm", work, (interpreted,))

    def test_component_selection_uses_only_work_schema_and_attrs(self):
        registry = WorkComponentRegistry()
        registry.register(
            WorkComponentDescriptor(
                component_id="component.gemm.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="contraction",
                required_attrs=("dtype", "shape"),
                accepted_attrs=("dtype", "shape"),
                logical_resources=("tensor",),
                calibration_key_attrs=("dtype", "shape"),
                context_fields=(),
            )
        )
        selection = registry.select(
            projection=self._projection(),
            topology_context=self._topology_context(),
        )
        self.assertEqual(selection.status, "complete")
        self.assertEqual(selection.binding.logical_resources, ("tensor",))
        self.assertFalse(hasattr(selection.binding, "timing"))
        unknown = replace(
            self._work(),
            attrs=(
                ("dtype", "float16"),
                ("new_semantic", "must_not_ignore"),
                ("shape", (128, 128, 32)),
            ),
        )
        self.assertEqual(
            registry.select(
                projection=self._projection(unknown),
                topology_context=self._topology_context(),
            ).status,
            "unsupported",
        )

    def test_ambiguous_components_fail_closed(self):
        registry = WorkComponentRegistry()
        descriptor = WorkComponentDescriptor(
            component_id="component.a",
            accepted_work_schema="tl.work/v1",
            accepted_kind="contraction",
            required_attrs=("dtype",),
            accepted_attrs=("dtype", "shape"),
            logical_resources=("tensor",),
            calibration_key_attrs=("dtype",),
            context_fields=(),
        )
        registry.register(descriptor)
        registry.register(replace(descriptor, component_id="component.b"))
        selection = registry.select(
            projection=self._projection(),
            topology_context=self._topology_context(),
        )
        self.assertEqual(selection.status, "failed")
        self.assertEqual(selection.diagnostics[0].code, "DAG_COMPONENT_AMBIGUOUS")

    def test_component_required_facets_fail_closed(self):
        registry = WorkComponentRegistry()
        registry.register(
            WorkComponentDescriptor(
                component_id="component.gemm.with-access.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="contraction",
                required_attrs=("dtype", "shape"),
                accepted_attrs=("dtype", "shape"),
                logical_resources=("tensor",),
                calibration_key_attrs=("dtype", "shape"),
                context_fields=(),
                required_facets=("compute", "access"),
            )
        )
        selection = registry.select(
            projection=self._projection(access_status="symbolic"),
            topology_context=self._topology_context(),
        )
        self.assertEqual(selection.status, "unsupported")
        self.assertEqual(selection.diagnostics[0].code, "DAG_COMPONENT_UNREGISTERED")

    def test_phase_projection_rejects_canonical_work_drift(self):
        alternative = self._projection().alternatives[0]
        drifted = replace(self._work(), flops=self._work().flops + 1)
        with self.assertRaisesRegex(ValueError, "canonical Work disagrees"):
            PhaseWorkProjection("phase:gemm", drifted, (alternative,))

    def test_interpreted_work_rejects_source_provenance_drift(self):
        interpreted = self._projection().alternatives[0]
        wrong_source = replace(
            interpreted.compute.value,
            source_operation_ids=("operation:other",),
        )
        with self.assertRaisesRegex(ValueError, "source must equal"):
            replace(
                interpreted,
                compute=replace(interpreted.compute, value=wrong_source),
            )
        wrong_mirror = replace(
            interpreted.compute.value,
            attrs=(
                ("dtype", "float16"),
                ("shape", (128, 128, 32)),
                ("tl.work.source_operation_ids", ("operation:other",)),
            ),
        )
        with self.assertRaisesRegex(ValueError, "source mirror disagrees"):
            replace(
                interpreted,
                compute=replace(interpreted.compute, value=wrong_mirror),
            )

    def test_incomplete_access_requires_only_auditable_unknowns(self):
        with self.assertRaisesRegex(ValueError, "requires unproved access IDs"):
            AccessProjectionSet(("global",), None, None)
        with self.assertRaisesRegex(ValueError, "explicit access scopes"):
            AccessProjectionSet((), None, None, (), ("access:0",))
        with self.assertRaisesRegex(ValueError, "cannot carry exact footprints"):
            AccessProjectionSet(
                ("global",),
                None,
                None,
                (("read", "global", "float32", 4),),
                ("access:0",),
            )
        with self.assertRaisesRegex(ValueError, "scopes must equal"):
            AccessProjectionSet(
                ("shared",),
                4,
                0,
                (("read", "global", "float32", 4),),
            )

    def test_access_service_closure_is_generic_across_work_kinds(self):
        for kind in ("contraction", "reduction"):
            with self.subTest(kind=kind):
                registry = WorkComponentRegistry()
                registry.register(
                    WorkComponentDescriptor(
                        component_id=f"component.{kind}.local-only.v1",
                        accepted_work_schema="tl.work/v1",
                        accepted_kind=kind,
                        required_attrs=("dtype", "shape"),
                        accepted_attrs=("dtype", "shape"),
                        logical_resources=("tensor",),
                        calibration_key_attrs=("dtype", "shape"),
                        context_fields=(),
                        consumed_access_scopes=("local", "fragment"),
                    )
                )
                work = replace(self._work(), kind=kind)
                projection = self._projection(work)
                interpreted = projection.alternatives[0]
                global_access = replace(
                    interpreted.access,
                    value=AccessProjectionSet(
                        access_scopes=("global",),
                        read_bytes=4,
                        write_bytes=0,
                        access_footprints=(("read", "global", "float32", 4),),
                    ),
                )
                projection = replace(
                    projection,
                    alternatives=(replace(interpreted, access=global_access),),
                )
                self.assertEqual(
                    registry.select(
                        projection=projection,
                        topology_context=self._topology_context(),
                    ).status,
                    "unsupported",
                )

    def test_incomplete_access_scope_cannot_bypass_pointwise_closure(self):
        work = replace(self._work(), kind="pointwise")
        projection = self._projection(work, access_status="symbolic")
        registry = WorkComponentRegistry()
        registry.register(
            WorkComponentDescriptor(
                component_id="component.pointwise.no-access.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="pointwise",
                required_attrs=("dtype", "shape"),
                accepted_attrs=("dtype", "shape"),
                logical_resources=("scalar_cuda",),
                calibration_key_attrs=("dtype", "shape"),
                context_fields=(),
                consumed_access_scopes=(),
            )
        )
        self.assertEqual(
            registry.select(
                projection=projection,
                topology_context=self._topology_context(),
            ).status,
            "unsupported",
        )

    def test_transfer_binding_rejects_compute_access_quantity_mismatch(self):
        work = LogicalWorkSpec(
            schema_version="tl.work/v1",
            kind="transfer",
            flops=0,
            bytes=8,
            attrs=(
                ("tl.work.dtype", "float32"),
                ("tl.work.engine", "copy"),
                ("tl.work.schema", "tl.work/v1"),
                ("tl.work.source_operation_ids", ("operation:gemm",)),
            ),
            source_operation_ids=("operation:gemm",),
        )
        projection = self._projection(work)
        interpreted = projection.alternatives[0]
        access = replace(
            interpreted.access,
            value=AccessProjectionSet(
                access_scopes=("global", "shared"),
                read_bytes=4,
                write_bytes=4,
                access_footprints=(
                    ("read", "global", "float32", 4),
                    ("write", "shared", "float32", 4),
                ),
            ),
        )
        projection = replace(
            projection,
            alternatives=(replace(interpreted, access=access),),
        )
        selection = builtin_work_component_registry().select(
            projection=projection,
            topology_context=self._topology_context(),
        )
        self.assertEqual(selection.status, "partial")
        self.assertEqual(selection.diagnostics[0].code, "DAG_COMPONENT_KEY_INCOMPLETE")

    def test_transfer_binding_derives_direction_from_access_kind_not_order(self):
        work = LogicalWorkSpec(
            schema_version="tl.work/v1",
            kind="transfer",
            flops=0,
            bytes=4,
            attrs=(
                ("tl.work.dtype", "float32"),
                ("tl.work.engine", "copy"),
                ("tl.work.schema", "tl.work/v1"),
                ("tl.work.source_operation_ids", ("operation:gemm",)),
            ),
            source_operation_ids=("operation:gemm",),
        )
        projection = self._projection(work)
        interpreted = projection.alternatives[0]
        access = replace(
            interpreted.access,
            value=AccessProjectionSet(
                access_scopes=("global", "shared"),
                read_bytes=4,
                write_bytes=4,
                access_footprints=(
                    ("write", "shared", "float32", 4),
                    ("read", "global", "float32", 4),
                ),
            ),
        )
        selection = builtin_work_component_registry().select(
            projection=replace(
                projection,
                alternatives=(replace(interpreted, access=access),),
            ),
            topology_context=self._topology_context(),
        )
        self.assertEqual(selection.status, "complete")
        fields = dict(selection.binding.calibration_key_fields)
        self.assertEqual(fields["tl.work.source_scope"], "global")
        self.assertEqual(fields["tl.work.target_scope"], "shared")

    def test_tilesight_work_assembly_rejects_identity_drift(self):
        from tilesight_for_tilelang.lowering.assembler import _work as assemble_work

        fake_package = type(sys)("tilesight")
        fake_api = type(sys)("tilesight.tilesight_new_api")

        class FakeWork:
            def __init__(self, **values):
                self.values = values

        fake_api.Work = FakeWork
        binding = CostBindingDescriptor(
            phase_id="phase:gemm",
            component_id="component.test",
            accepted_work_schema="tl.work/v1",
            logical_resources=("tensor",),
            calibration_key_fields=(
                ("tl.work.kind", "contraction"),
                ("tl.work.flops", self._work().flops + 1),
                ("tl.work.bytes", 0),
            ),
            context_fields=(),
        )
        with patch.dict(
            sys.modules,
            {
                "tilesight": fake_package,
                "tilesight.tilesight_new_api": fake_api,
            },
        ), self.assertRaisesRegex(ValueError, "identity.*disagrees"):
            assemble_work(self._work(), binding)

    def test_tilesight_work_assembly_requires_identity_and_injects_facet_key(self):
        from tilesight_for_tilelang.lowering.assembler import _work as assemble_work

        fake_package = type(sys)("tilesight")
        fake_api = type(sys)("tilesight.tilesight_new_api")

        class FakeWork:
            def __init__(self, **values):
                self.values = values

        fake_api.Work = FakeWork
        incomplete = CostBindingDescriptor(
            phase_id="phase:gemm",
            component_id="component.test",
            accepted_work_schema="tl.work/v1",
            logical_resources=("tensor",),
            calibration_key_fields=(("dtype", "float16"),),
            context_fields=(),
        )
        complete = replace(
            incomplete,
            calibration_key_fields=(
                ("tl.work.kind", "contraction"),
                ("tl.work.flops", self._work().flops),
                ("tl.work.bytes", 0),
                ("tl.work.source_scope", "shared"),
            ),
        )
        modules = {
            "tilesight": fake_package,
            "tilesight.tilesight_new_api": fake_api,
        }
        with patch.dict(
            sys.modules,
            modules,
        ), self.assertRaisesRegex(ValueError, "lacks Work identity"):
            assemble_work(self._work(), incomplete)
        with patch.dict(sys.modules, modules):
            assembled = assemble_work(self._work(), complete)
        self.assertEqual(assembled.values["attrs"]["tl.work.source_scope"], "shared")

    def test_guarded_phase_requires_every_alternative_facet(self):
        first = self._projection().alternatives[0]
        second_work = replace(self._work(), source_operation_ids=("operation:other",))
        second_compute_evidence = replace(
            first.compute.evidence[0],
            evidence_id="evidence:compute:other",
            operation_ids=("operation:other",),
            semantic_fact_ids=("operation:other",),
        )
        second_access_evidence = replace(
            first.access.evidence[0],
            evidence_id="evidence:access:other",
            operation_ids=("operation:other",),
            semantic_fact_ids=("operation:other",),
            proof_kind="symbolic",
        )
        second = InterpretedWork(
            operation_id="operation:other",
            compute=WorkFacet(
                "compute", "complete", second_work, (second_compute_evidence,)
            ),
            access=WorkFacet(
                "access",
                "symbolic",
                AccessProjectionSet(
                    ("fragment",), None, None, (), ("access:other",)
                ),
                (second_access_evidence,),
                (
                    Diagnostic(
                        code="TEST_ACCESS_INCOMPLETE",
                        severity="error",
                        message="fixture",
                        category="unsupported",
                        stage="test",
                        boundary="test",
                    ),
                ),
            ),
        )
        phase_work = replace(
            self._work(),
            source_operation_ids=("operation:gemm", "operation:other"),
        )
        projection = PhaseWorkProjection("phase:gemm", phase_work, (first, second))
        registry = WorkComponentRegistry()
        registry.register(
            WorkComponentDescriptor(
                component_id="component.guard.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="contraction",
                required_attrs=("dtype", "shape"),
                accepted_attrs=("dtype", "shape"),
                logical_resources=("tensor",),
                calibration_key_attrs=("dtype", "shape"),
                context_fields=(),
                required_facets=("compute", "access"),
            )
        )
        self.assertEqual(
            registry.select(
                projection=projection,
                topology_context=self._topology_context(),
            ).status,
            "unsupported",
        )

    def test_synchronization_facet_has_a_typed_complete_value(self):
        evidence = WorkEvidence(
            evidence_id="evidence:sync",
            operation_ids=("operation:gemm",),
            semantic_fact_ids=("operation:gemm",),
            formula="one barrier",
            unit="operations",
            proof_kind="exact",
        )
        facet = WorkFacet(
            "synchronization",
            "complete",
            SynchronizationWork(
                "tl.synchronization/v1",
                "barrier",
                1,
                (),
                ("operation:gemm",),
            ),
            (evidence,),
        )
        self.assertEqual(facet.value.operation_count, 1)
        interpreted = self._projection().alternatives[0]
        wrong_source = replace(
            facet.value, source_operation_ids=("operation:other",)
        )
        with self.assertRaisesRegex(ValueError, "synchronization Work source"):
            replace(
                interpreted,
                synchronization=replace(facet, value=wrong_source),
            )

    def test_unconsumed_synchronization_facet_fails_closed(self):
        interpreted = self._projection().alternatives[0]
        evidence = WorkEvidence(
            evidence_id="evidence:sync:unconsumed",
            operation_ids=("operation:gemm",),
            semantic_fact_ids=("operation:gemm",),
            formula="one barrier",
            unit="operations",
            proof_kind="exact",
        )
        synchronization = WorkFacet(
            "synchronization",
            "complete",
            SynchronizationWork(
                "tl.synchronization/v1",
                "barrier",
                1,
                (),
                ("operation:gemm",),
            ),
            (evidence,),
        )
        projection = replace(
            self._projection(),
            alternatives=(
                replace(interpreted, synchronization=synchronization),
            ),
        )
        selection = builtin_work_component_registry().select(
            projection=projection,
            topology_context=self._topology_context(),
        )
        self.assertEqual(selection.status, "unsupported")
        self.assertEqual(selection.diagnostics[0].code, "DAG_COMPONENT_UNREGISTERED")
        with self.assertRaisesRegex(ValueError, "implemented cost projection"):
            WorkComponentDescriptor(
                component_id="component.fake-sync.v1",
                accepted_work_schema="tl.work/v1",
                accepted_kind="contraction",
                required_attrs=("dtype", "shape"),
                accepted_attrs=("dtype", "shape"),
                logical_resources=("tensor",),
                calibration_key_attrs=("dtype", "shape"),
                context_fields=(),
                required_facets=("compute", "synchronization"),
            )

    def test_incomplete_access_facet_codec_round_trip_and_tamper_rejection(self):
        interpreted = self._projection(access_status="symbolic").alternatives[0]
        report = SemanticAnalysisReport(
            semantic_status="complete",
            work_status="complete",
            topology_status="complete",
            interpreted_work=(interpreted,),
            topology_summary=TopologySummary((), (), 0, 0, 0, 0, 0),
            evidence=LoweringEvidence(),
        )
        encoded = encode_lowering_contract(report)
        self.assertEqual(decode_lowering_contract(encoded), report)
        tampered = json.loads(json.dumps(encoded))
        access = tampered["interpreted_work"][0]["access"]
        access["status"] = "complete"
        access["diagnostics"] = []
        with self.assertRaisesRegex(ValueError, "exact byte projections"):
            decode_lowering_contract(tampered)

    def test_actor_assignment_has_exactly_one_owner_per_phase(self):
        assignments = (
            ActorAssignment(
                actor_id="actor.tensor",
                role="tensor",
                phase_ids=("p0", "p1"),
                sequence=("p0", "p1"),
                execution_scope="cta",
            ),
        )
        self.assertEqual(
            validate_actor_assignments(phase_ids=("p0", "p1"), assignments=assignments),
            (),
        )
        duplicate = (*assignments, replace(assignments[0], actor_id="actor.other"))
        self.assertTrue(
            validate_actor_assignments(phase_ids=("p0", "p1"), assignments=duplicate)
        )
        with self.assertRaisesRegex(ValueError, "must not contain"):
            replace(assignments[0], actor_id="actor/bad")
        with self.assertRaisesRegex(ValueError, "execution_scope"):
            replace(assignments[0], execution_scope="banana")

    def test_resource_order_exactly_covers_declared_phase_users(self):
        bindings = (
            CostBindingDescriptor(
                phase_id="p0",
                component_id="copy",
                accepted_work_schema="tl.work/v1",
                logical_resources=("tma",),
                calibration_key_fields=(("bytes", 1024),),
                context_fields=(),
            ),
            CostBindingDescriptor(
                phase_id="p1",
                component_id="gemm",
                accepted_work_schema="tl.work/v1",
                logical_resources=("tensor",),
                calibration_key_fields=(("shape", (128, 128, 32)),),
                context_fields=(),
            ),
        )
        orders = (
            ResourceOrderBinding("tensor", ("p1",), ("e1",)),
            ResourceOrderBinding("tma", ("p0",), ("e0",)),
        )
        self.assertEqual(
            validate_resource_orders(
                phase_ids=("p0", "p1"),
                cost_bindings=bindings,
                resource_orders=orders,
            ),
            (),
        )
        self.assertTrue(
            validate_resource_orders(
                phase_ids=("p0", "p1"),
                cost_bindings=bindings,
                resource_orders=orders[:1],
            )
        )
        with self.assertRaisesRegex(ValueError, "must not contain"):
            replace(bindings[0], phase_id="phase/bad")
        with self.assertRaisesRegex(ValueError, "must not contain"):
            replace(orders[0], resource="tensor/bad")

    def test_pipeline_release_requires_a_common_resource_total_order(self):
        requirement = PipelineReleaseRequirement(
            pipeline_id="pipeline.0",
            candidate_phase_ids=("p0", "p1"),
            required_work_family="contraction",
            resolution_policy="last_on_common_resource",
            evidence_ids=("e.frontier",),
        )
        bindings = tuple(
            CostBindingDescriptor(
                phase_id=phase_id,
                component_id="gemm",
                accepted_work_schema="tl.work/v1",
                logical_resources=("tensor",),
                calibration_key_fields=(),
                context_fields=(),
            )
            for phase_id in requirement.candidate_phase_ids
        )
        resolved, errors = resolve_pipeline_releases(
            requirements=(requirement,),
            phase_work_families={"p0": "contraction", "p1": "contraction"},
            cost_bindings=bindings,
            resource_orders=(
                ResourceOrderBinding("tensor", ("p0", "p1"), ("e.order",)),
            ),
        )
        self.assertFalse(errors)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].release_phase_id, "p1")
        self.assertEqual(resolved[0].ordering_resources, ("tensor",))
        self.assertEqual(
            validate_pipeline_release_bindings(
                requirements=(requirement,), bindings=resolved
            ),
            (),
        )
        self.assertTrue(
            validate_pipeline_release_bindings(requirements=(requirement,), bindings=())
        )
        unresolved, errors = resolve_pipeline_releases(
            requirements=(requirement,),
            phase_work_families={"p0": "contraction", "p1": "contraction"},
            cost_bindings=(
                bindings[0],
                replace(bindings[1], logical_resources=("cuda",)),
            ),
            resource_orders=(
                ResourceOrderBinding("tensor", ("p0",), ("e.tensor",)),
                ResourceOrderBinding("cuda", ("p1",), ("e.cuda",)),
            ),
        )
        self.assertFalse(unresolved)
        self.assertIn("no common ordered resource", errors[0])
        conflicting = tuple(
            replace(item, logical_resources=("tensor", "issue")) for item in bindings
        )
        unresolved, errors = resolve_pipeline_releases(
            requirements=(requirement,),
            phase_work_families={"p0": "contraction", "p1": "contraction"},
            cost_bindings=conflicting,
            resource_orders=(
                ResourceOrderBinding("tensor", ("p0", "p1"), ("e.tensor",)),
                ResourceOrderBinding("issue", ("p1", "p0"), ("e.issue",)),
            ),
        )
        self.assertFalse(unresolved)
        self.assertIn("disagree on the last consumer", errors[0])
        unresolved, errors = resolve_pipeline_releases(
            requirements=(requirement,),
            phase_work_families={"p0": "contraction", "p1": "pointwise"},
            cost_bindings=bindings,
            resource_orders=(
                ResourceOrderBinding("tensor", ("p0", "p1"), ("e.tensor",)),
            ),
        )
        self.assertFalse(unresolved)
        self.assertIn("lack required contraction Work proof", errors[0])

    def test_multiplicity_rejects_two_owners_for_one_slice(self):
        entry = MultiplicityLedgerEntry(
            entry_id="ledger:0",
            axis_fact_id="axis:k",
            slice_spec=(("range", (0, 32)),),
            extent=32,
            applied_multiplier_owner="periodic_iteration",
            representational_mirrors=(
                MultiplicityMirror("periodic.iterations", 32, ("e0",)),
                MultiplicityMirror("region.trip_count", 32, ("e0",)),
            ),
            proof_evidence_ids=("e0",),
        )
        MultiplicityLedger((entry,))
        with self.assertRaisesRegex(ValueError, "exactly one owner"):
            MultiplicityLedger(
                (
                    entry,
                    replace(
                        entry,
                        entry_id="ledger:1",
                        applied_multiplier_owner="work",
                        representational_mirrors=(),
                    ),
                )
            )


class StateAndSerializationContractTest(unittest.TestCase):
    def test_status_join_precedence(self):
        self.assertEqual(join_status("semantic", ("complete", "failed")), "failed")
        self.assertEqual(
            join_status("work", ("partial", "symbolic", "opaque")), "opaque"
        )
        self.assertEqual(join_status("cost", ("not_requested", "complete")), "complete")

    def test_state_function_is_total_and_scope_safe(self):
        axes = {
            "semantic_statuses": ("complete", "partial", "failed"),
            "work_statuses": (
                "complete",
                "partial",
                "symbolic",
                "opaque",
                "unsupported",
                "failed",
            ),
            "topology_statuses": ("complete", "partial", "unsupported", "failed"),
            "launch_statuses": (
                "complete",
                "projected_periodic_container",
                "partial",
                "unsupported",
                "failed",
            ),
            "cost_statuses": (
                "complete",
                "partial",
                "unsupported",
                "not_requested",
                "failed",
            ),
            "execution_statuses": (
                "complete",
                "partial",
                "unsupported",
                "not_requested",
                "failed",
            ),
        }
        names = tuple(axes)
        for scope in ("periodic_dag", "full_native"):
            for values in itertools.product(*(axes[name] for name in names)):
                decision = derive_result_state(
                    ResultObservations(
                        request_scope=scope,
                        **{name: (value,) for name, value in zip(names, values)},
                    )
                )
                self.assertIn(decision.strict_exit_code, {0, 2, 3})
                if decision.artifact_kind == "periodic":
                    self.assertEqual(scope, "periodic_dag")
                if decision.artifact_kind == "full_native":
                    self.assertEqual(scope, "full_native")

    def test_strict_wrapper_retains_result(self):
        decision = derive_result_state(
            ResultObservations(
                request_scope="periodic_dag",
                semantic_statuses=("partial",),
                work_statuses=("opaque",),
                topology_statuses=("partial",),
                launch_statuses=("partial",),
                cost_statuses=("not_requested",),
                execution_statuses=("not_requested",),
            )
        )
        result = {"evidence": "retained"}
        with self.assertRaises(AnalysisIncompleteError) as caught:
            strict_result(result, decision)
        self.assertIs(caught.exception.result, result)

    def test_invalid_scope_combination_is_internal_contract_failure(self):
        decision = derive_result_state(
            ResultObservations(
                request_scope="full_native",
                semantic_statuses=("complete",),
                work_statuses=("complete",),
                topology_statuses=("complete",),
                launch_statuses=("projected_periodic_container",),
                cost_statuses=("complete",),
                execution_statuses=("complete",),
            )
        )
        self.assertEqual(decision.overall_status, "failed")
        self.assertEqual(decision.error_code, "INTERNAL_INVARIANT_VIOLATION")
        self.assertEqual(decision.strict_exit_code, 3)

    def test_complete_always_publishes_the_scope_artifact(self):
        periodic = ResultObservations(
            request_scope="periodic_dag",
            semantic_statuses=("complete",),
            work_statuses=("complete",),
            topology_statuses=("complete",),
            launch_statuses=("projected_periodic_container",),
            cost_statuses=("not_requested",),
            execution_statuses=("not_requested",),
        )
        native = ResultObservations(
            request_scope="full_native",
            semantic_statuses=("complete",),
            work_statuses=("complete",),
            topology_statuses=("complete",),
            launch_statuses=("complete",),
            cost_statuses=("complete",),
            execution_statuses=("not_requested",),
        )
        for observation in (periodic, native):
            with self.subTest(scope=observation.request_scope):
                decision = derive_result_state(observation)
                self.assertNotEqual(decision.overall_status, "complete")
                self.assertEqual(decision.artifact_kind, "none")
                self.assertEqual(decision.strict_exit_code, 2)

    def test_direct_result_decision_cannot_bypass_postconditions(self):
        valid = derive_result_state(
            ResultObservations(
                request_scope="periodic_dag",
                semantic_statuses=("complete",),
                work_statuses=("complete",),
                topology_statuses=("complete",),
                launch_statuses=("projected_periodic_container",),
                cost_statuses=("complete",),
                execution_statuses=("not_requested",),
            )
        )
        self.assertEqual(valid.artifact_kind, "periodic")
        with self.assertRaisesRegex(ValueError, "must coincide"):
            replace(valid, artifact_kind="none")
        with self.assertRaisesRegex(ValueError, "artifact_kind"):
            replace(valid, artifact_kind="garbage")
        encoded = encode_lowering_contract(valid)
        encoded["artifact_kind"] = "none"
        with self.assertRaises(ValueError):
            decode_lowering_contract(encoded)

    def test_public_readiness_suite_round_trips_without_executable_ir(self):
        facts = _ready_facts()
        report = validate_tilesight_readiness(
            request_id=facts.request_template.request_id, facts=facts
        )
        suite = TileSightReadinessSuite(
            case_id="case", reports={report.request_id: report}
        )
        encoded = encode_lowering_contract(suite)
        text = repr(encoded)
        for forbidden in (
            "KernelIR",
            "RegionIR",
            "PeriodicLoopIR",
            "Timing",
            "sentinel",
            "probe_result",
        ):
            self.assertNotIn(forbidden, text)
        self.assertEqual(decode_lowering_contract(encoded), suite)
        self.assertIsNotNone(report.static_closure_receipt)
        with self.assertRaisesRegex(ValueError, "public closure payload"):
            replace(report.static_closure_receipt, closure_digest="0" * 64)
        tampered = encode_lowering_contract(suite)
        tampered_report = tampered["reports"]["$map"][0][1]
        tampered_report["static_closure_receipt"]["closure_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "public closure payload"):
            decode_lowering_contract(tampered)
        inconsistent_summary = replace(
            report.non_executable_summary,
            phase_count=2,
        )
        inconsistent_probe = replace(report.probe_receipt, phase_count=2)
        with self.assertRaisesRegex(ValueError, "closure and summary phase"):
            replace(
                report,
                non_executable_summary=inconsistent_summary,
                probe_receipt=inconsistent_probe,
            )

    def test_production_postcondition_rejects_static_timing(self):
        from tilesight_for_tilelang.lowering.postconditions import (
            validate_production_phases,
        )

        @dataclass(frozen=True)
        class FakePhase:
            name: str
            timing: object | None

        self.assertEqual(
            validate_production_phases(
                phases=(FakePhase("p0", None), FakePhase("p1", None)),
                expected_phase_ids=("p0", "p1"),
            ),
            (),
        )
        self.assertTrue(
            validate_production_phases(
                phases=(FakePhase("p0", {"latency": 1.0}),),
                expected_phase_ids=("p0",),
            )
        )

    def test_private_projection_is_not_serializable_or_public(self):
        import tilesight_for_tilelang.lowering as public
        from tilesight_for_tilelang.lowering._projection import (
            PhaseProjection,
            RegionProjection,
            StructuralProjection,
        )

        projection = StructuralProjection(
            phases=(PhaseProjection("p0", ("op0",), "r0", (), (), (), ("e0",)),),
            regions=(RegionProjection("r0", "phase", (), None, ("semantic:r0",)),),
            dependencies=(),
            carries=(),
            pipeline_buffers=(),
            resource_order_hints=(),
            multiplicity=MultiplicityLedger(
                (
                    MultiplicityLedgerEntry(
                        "m0",
                        "axis0",
                        (("slice", 0),),
                        1,
                        "work",
                        (),
                        ("e0",),
                    ),
                )
            ),
            evidence=_evidence(),
            status="complete",
        )
        self.assertNotIn("StructuralProjection", public.__all__)
        with self.assertRaises(TypeError):
            encode_lowering_contract(projection)

    def test_private_projection_import_allowlist(self):
        allowed = {
            "topology.py",
            "actors.py",
            "dependencies.py",
            "resource_order.py",
            "assembler.py",
            "postconditions.py",
        }
        violations = []
        for path in (ROOT / "src" / "tilesight_for_tilelang").rglob("*.py"):
            if path.name == "_projection.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                module = ""
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                elif isinstance(node, ast.Import):
                    module = " ".join(alias.name for alias in node.names)
                private_import = "lowering._projection" in module or (
                    isinstance(node, ast.ImportFrom)
                    and module == "_projection"
                    and node.level > 0
                )
                if private_import and path.name not in allowed:
                    violations.append(str(path.relative_to(ROOT)))
        self.assertEqual(violations, [])

    def test_public_lowering_import_has_no_third_party_runtime_side_effect(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        script = """
import sys
import tilesight_for_tilelang.lowering as item
assert all(name not in sys.modules for name in ('tilelang', 'tvm', 'tilesight'))
assert 'StructuralProjection' not in item.__all__
"""
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_public_contracts_do_not_import_official_backend_types(self):
        lowering_root = ROOT / "src" / "tilesight_for_tilelang" / "lowering"
        for name in (
            "contracts.py",
            "components.py",
            "protocols.py",
            "codec.py",
        ):
            source = (lowering_root / name).read_text(encoding="utf-8")
            self.assertNotIn("tilesight.tilesight_new_api", source, name)


if __name__ == "__main__":
    unittest.main()
