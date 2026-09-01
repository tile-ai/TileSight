from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from datetime import date
from enum import Enum, IntEnum
from hashlib import sha256
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tests.catalog_coverage import covers_catalog_rules
from tilesight_for_tilelang.catalog.types import FallbackPolicy


def _source(
    kind: str = "semantic_tir",
    *,
    occurrences: int | None = None,
    coverage_signature: str | None = None,
):
    from tilesight_for_tilelang.models import FactSource

    source_ref = {
        "generated_cuda": "generated_cuda:fixture-source",
        "binary_metadata": "binary_metadata:fixture-binary",
        "runtime_query": "runtime_query:fixture-kernel",
    }.get(kind, "fixture:phase0")
    details = (
        {
            "compiled_artifact_digest": "fixture-binary",
            "compiled_kernel_name": "fixture_kernel",
            "device_identity": "fixture-device",
        }
        if kind == "runtime_query"
        else {}
    )
    if occurrences is not None:
        details["source_occurrences"] = occurrences
    if coverage_signature is not None:
        details["coverage_signature"] = coverage_signature
    return FactSource(
        kind,
        "phase0_fixture",
        checkpoint="semantic_tir" if kind == "semantic_tir" else None,
        confidence="exact",
        details=details,
        source_ref=source_ref,
        extractor_version="1",
    )


def _compiled_identity_source():
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.models import FactSource

    field_sources = {
        "source_identity": {
            "checkpoint_id": "checkpoint:generated",
            "identity": "fixture-source",
            "kind": "generated_cuda",
            "source_ref": "generated_cuda:fixture-source",
            "extractor_id": "phase0_fixture",
            "extractor_version": "1",
        },
        "binary_identity": {
            "checkpoint_id": "checkpoint:binary",
            "identity": "fixture-binary",
            "kind": "binary_metadata",
            "source_ref": "binary_metadata:fixture-binary",
            "extractor_id": "phase0_fixture",
            "extractor_version": "1",
        },
        "compiled_artifact_identity": {
            "checkpoint_id": "checkpoint:binary",
            "identity": "fixture-binary",
            "kind": "binary_metadata",
            "source_ref": "binary_metadata:fixture-binary",
            "extractor_id": "phase0_fixture",
            "extractor_version": "1",
        },
    }
    return FactSource(
        "composed_physical",
        "phase0_fixture.identity_composer",
        checkpoint="composed_physical",
        confidence="exact",
        details={"field_sources": field_sources},
        source_ref=f"composed_physical:{content_digest(field_sources)}",
        extractor_version="1",
    )


def _valid_bundle():
    from tilesight_for_tilelang.vnext_schema import (
        VNEXT_SCHEMA_VERSION,
        AnalysisPlanBundle,
        BufferAccessFact,
        CandidateScheduleAction,
        KernelPlan,
        LayoutMappingFact,
        LogicalDomainFact,
        OccurrenceDisposition,
        PhysicalCheckpoint,
        PhysicalCompiledKernelEvidence,
        PhysicalExecutionOverlay,
        PhysicalInstructionGroup,
        PhysicalLaneMappingEvidence,
        PhysicalLaunchEvidence,
        PhysicalMemoryAllocationEvidence,
        PhysicalOccupancyEvidence,
        PhysicalOccurrenceCoverage,
        PhysicalThreadGroup,
        ResolvedActor,
        ResolvedExecutionRegion,
        ResolvedPhase,
        ResolvedScheduleGraph,
        SemanticAxisFact,
        SemanticBufferFact,
        SemanticLaunchFact,
        SemanticOperationFact,
        SemanticPhysicalBinding,
        SemanticRegionFact,
        ValueExpressionFact,
    )

    source = _source()
    buffer = SemanticBufferFact(
        "buffer:x",
        "buffer:x",
        source,
        ("occ:signature",),
        "x",
        (128,),
        "float16",
        "global",
        "input",
    )
    launch = SemanticLaunchFact(
        "launch:main",
        "launch:main",
        source,
        ("occ:launch",),
        (1, 1, 1),
        (128, 1, 1),
    )
    axis = SemanticAxisFact(
        "axis:i", "axis:i", source, ("occ:op",), "i", 128, "parallel"
    )
    expression = ValueExpressionFact(
        "expr:index",
        "expr:index",
        source,
        ("occ:op",),
        "address",
        "axis_ref",
        "int32",
        "reference",
    )
    access = BufferAccessFact(
        "access:x",
        "access:x",
        source,
        ("occ:op",),
        "buffer:x",
        "read",
        (expression.id,),
        region_shape=(1,),
        enclosing_axis_ids=(axis.id,),
    )
    domain = LogicalDomainFact(
        "domain:i",
        "domain:i",
        source,
        ("occ:op",),
        (axis.id,),
        (128,),
        "identity",
        fact_refs=(expression.id, access.id),
    )
    layout = LayoutMappingFact(
        "layout:i",
        "layout:i",
        source,
        ("occ:op",),
        domain.id,
        "row_major",
        "row_major",
        (128,),
    )
    operation = SemanticOperationFact(
        "op:add",
        "op:add",
        source,
        ("occ:op",),
        "elementwise",
        "region:op",
        domain.id,
        access_ids=(access.id,),
        side_effect_status="read",
    )
    root = SemanticRegionFact(
        "region:root",
        "region:root",
        source,
        ("occ:root",),
        "kernel",
        None,
        ("region:op",),
    )
    operation_region = SemanticRegionFact(
        "region:op",
        "region:op",
        source,
        ("occ:op",),
        "operation",
        root.id,
        operation_id=operation.id,
    )
    tree = KernelPlan(
        VNEXT_SCHEMA_VERSION,
        "fixture",
        root.id,
        axes=(axis,),
        buffers=(buffer,),
        launch=launch,
        expressions=(expression,),
        accesses=(access,),
        domains=(domain,),
        layouts=(layout,),
        operations=(operation,),
        regions=(root, operation_region),
        census_occurrence_ids=(
            "occ:signature",
            "occ:launch",
            "occ:root",
            "occ:op",
        ),
        dispositions=(
            OccurrenceDisposition(
                "occ:signature", "signature", "decoded_region_metadata", (buffer.id,)
            ),
            OccurrenceDisposition(
                "occ:launch", "launch", "decoded_region_metadata", (launch.id,)
            ),
            OccurrenceDisposition(
                "occ:root", "body", "decoded_region_metadata", (root.id,)
            ),
            OccurrenceDisposition(
                "occ:op",
                "body.child[0]",
                "decoded_operation",
                (
                    axis.id,
                    expression.id,
                    access.id,
                    domain.id,
                    layout.id,
                    operation.id,
                    operation_region.id,
                ),
            ),
        ),
        coverage_state="complete",
    )
    action = CandidateScheduleAction(
        "action:add",
        (operation_region.id,),
        operation_ids=(operation.id,),
        access_ids=(access.id,),
        requested_completion_semantics="synchronous",
        producer_id="fixture_candidate_analyzer",
        producer_version="1",
    )
    actor_binding_candidate = SemanticPhysicalBinding(
        "binding-candidate:cta",
        "actor",
        "candidate",
        (root.id,),
        ("thread:cta",),
        _source("generated_cuda"),
        1.0,
        ("thread:cta",),
    )
    action_binding_candidate = SemanticPhysicalBinding(
        "binding-candidate:add",
        "action",
        "candidate",
        (action.id,),
        ("physical:add",),
        _source("generated_cuda"),
        1.0,
        ("physical:add",),
    )
    overlay = PhysicalExecutionOverlay(
        schema_version=VNEXT_SCHEMA_VERSION,
        checkpoints=(
            PhysicalCheckpoint(
                "checkpoint:generated",
                _source("generated_cuda"),
                (root.id,),
                (),
            ),
            PhysicalCheckpoint(
                "checkpoint:binary",
                _source("binary_metadata"),
                (root.id,),
                (),
            ),
            PhysicalCheckpoint(
                "checkpoint:runtime",
                _source("runtime_query"),
                (root.id,),
                (),
            ),
        ),
        occurrence_coverages=(
            PhysicalOccurrenceCoverage(
                "coverage:generated",
                "checkpoint:generated",
                "fixture-census",
                1,
                (("instruction:cuda_core:add.f16", 1),),
                (("physical:add", 1),),
                _source("generated_cuda"),
            ),
        ),
        compiled_kernels=(
            PhysicalCompiledKernelEvidence(
                id="kernel:main",
                kernel_name="fixture_kernel",
                binary_identity="fixture-binary",
                source=_compiled_identity_source(),
                source_identity="fixture-source",
                compiled_artifact_identity="fixture-binary",
            ),
        ),
        launches=(
            PhysicalLaunchEvidence(
                "physical-launch:main",
                "kernel:main",
                (1, 1, 1),
                (128, 1, 1),
                None,
                0,
                _source("generated_cuda"),
            ),
        ),
        instruction_groups=(
            PhysicalInstructionGroup(
                "physical:add",
                "kernel:main",
                "cuda_core",
                ("add.f16",),
                _source(
                    "generated_cuda",
                    occurrences=1,
                    coverage_signature="instruction:cuda_core:add.f16",
                ),
            ),
        ),
        thread_groups=(
            PhysicalThreadGroup(
                "thread:cta",
                "kernel:main",
                "cta",
                ((0, 127),),
                _source("generated_cuda"),
            ),
        ),
        lane_mappings=(
            PhysicalLaneMappingEvidence(
                "lane:i",
                layout.id,
                "thread:cta",
                ((axis.id, 128),),
                1,
                _source("generated_cuda"),
            ),
        ),
        memory_allocations=(
            PhysicalMemoryAllocationEvidence(
                "allocation:x",
                buffer.id,
                "global",
                256,
                (),
                _source("binary_metadata"),
            ),
        ),
        occupancy=(
            PhysicalOccupancyEvidence(
                "occupancy:main",
                "kernel:main",
                1,
                ("blocks",),
                _source("runtime_query"),
            ),
        ),
        binding_candidates=(actor_binding_candidate, action_binding_candidate),
        coverage_state="complete",
    )
    actor_binding = replace(
        actor_binding_candidate,
        id="binding:cta",
        kind="exact",
        source=_source("compiled_fact"),
        evidence_ids=(actor_binding_candidate.id,),
    )
    action_binding = replace(
        action_binding_candidate,
        id="binding:add",
        kind="exact",
        source=_source("compiled_fact"),
        evidence_ids=(action_binding_candidate.id,),
    )
    resolved = ResolvedScheduleGraph(
        schema_version=VNEXT_SCHEMA_VERSION,
        resolver_id="fixture_resolver",
        resolver_version="1",
        semantic_root_region_id=root.id,
        root_execution_region_id="resolved:root",
        execution_regions=(
            ResolvedExecutionRegion(
                "resolved:root",
                "kernel",
                None,
                child_ids=("resolved:op",),
                semantic_region_ids=(root.id,),
            ),
            ResolvedExecutionRegion(
                "resolved:op",
                "operation",
                "resolved:root",
                semantic_region_ids=(operation_region.id,),
                phase_ids=("phase:add",),
                physical_group_ids=("physical:add",),
            ),
        ),
        phases=(
            ResolvedPhase(
                "phase:add",
                "actor:cta",
                (operation_region.id,),
                (action.id,),
                ("physical:add",),
                (action_binding.id,),
            ),
        ),
        actors=(ResolvedActor("actor:cta", "generic", (actor_binding.id,)),),
        bindings=(actor_binding, action_binding),
        consumed_action_ids=(action.id,),
        consumed_physical_group_ids=("physical:add",),
        coverage_state="complete",
    )
    return AnalysisPlanBundle(
        tree,
        candidate_actions=(action,),
        physical_overlay=overlay,
        resolved_schedule=resolved,
    )


class VNextPhase0PostconditionTest(unittest.TestCase):
    def test_valid_fixture_satisfies_all_four_postconditions_and_serializes(self):
        from tilesight_for_tilelang.serialization import to_jsonable
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        report = validate_vnext_bundle(bundle)
        self.assertTrue(report.valid, report.diagnostics)
        json.dumps(to_jsonable(bundle), sort_keys=True)
        self.assertEqual(
            bundle.semantic.semantic_tree.region_ids,
            tuple(region.id for region in bundle.semantic.regions),
        )

    def test_compiled_identity_fields_require_normalized_values(self):
        bundle = _valid_bundle()
        kernel = bundle.physical_overlay.compiled_kernels[0]
        with self.assertRaisesRegex(ValueError, "normalized string"):
            replace(kernel, source_identity=" ")

    def test_compiled_identity_source_kind_matrix_is_strict(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        kernel = overlay.compiled_kernels[0]
        runtime_mixed = replace(
            kernel,
            source=_source("runtime_query"),
            source_identity="fixture-source",
            binary_identity=None,
            compiled_artifact_identity="fixture-runtime",
        )
        invalid_runtime = replace(
            bundle,
            physical_overlay=replace(overlay, compiled_kernels=(runtime_mixed,)),
        )
        runtime_codes = {
            item.code for item in validate_vnext_bundle(invalid_runtime).diagnostics
        }
        self.assertIn(
            "VNEXT_COMPILED_KERNEL_IDENTITY_SOURCE_MISMATCH",
            runtime_codes,
        )
        with self.assertRaisesRegex(ValueError, "invalid vNext plan bundle"):
            encode_analysis_plan_bundle(invalid_runtime)

        empty_composed = replace(
            kernel,
            source=_source("composed_physical"),
        )
        invalid_composed = replace(
            bundle,
            physical_overlay=replace(overlay, compiled_kernels=(empty_composed,)),
        )
        composed_codes = {
            item.code for item in validate_vnext_bundle(invalid_composed).diagnostics
        }
        self.assertIn(
            "VNEXT_COMPILED_KERNEL_COMPOSED_PROVENANCE_INCOMPLETE",
            composed_codes,
        )
        with self.assertRaisesRegex(ValueError, "invalid vNext plan bundle"):
            encode_analysis_plan_bundle(invalid_composed)

    def test_invalid_bundle_is_rejected_at_public_boundary(self):
        from tilesight_for_tilelang.vnext_schema import require_valid_vnext_bundle

        with self.assertRaisesRegex(ValueError, "VNEXT_SEMANTIC_FACT_WITHOUT_ACTION"):
            require_valid_vnext_bundle(replace(_valid_bundle(), candidate_actions=()))

    @covers_catalog_rules(
        test_id="TEST.SEM.PURITY_COVERAGE.001",
        rule_ids=("SEM.PURITY.FACT_LAYER.001", "SEM.COVERAGE.CENSUS.001"),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_purity_rejects_derived_source_and_unclassified_occurrence(self):
        from tilesight_for_tilelang.vnext_schema import validate_kernel_plan_purity

        bundle = _valid_bundle()
        expression = replace(
            bundle.semantic.expressions[0], source=_source("enriched_fact")
        )
        tree = replace(
            bundle.semantic,
            expressions=(expression,),
            dispositions=bundle.semantic.dispositions[:1],
        )
        codes = {item.code for item in validate_kernel_plan_purity(tree).diagnostics}
        self.assertIn("VNEXT_DERIVED_FACT_IN_SEMANTIC_TREE", codes)
        self.assertIn("VNEXT_UNCLASSIFIED_CENSUS_OCCURRENCE", codes)

    @covers_catalog_rules(
        test_id="TEST.SEM.TOPOLOGY.001",
        rule_ids=("SEM.TOPOLOGY.REGION_OWNERSHIP.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_topology_rejects_duplicate_ownership_and_unreachable_region(self):
        from tilesight_for_tilelang.vnext_schema import (
            SemanticRegionFact,
            validate_no_topology_duplication,
        )

        bundle = _valid_bundle()
        operation = bundle.semantic.operations[0]
        orphan = SemanticRegionFact(
            "region:orphan",
            "region:orphan",
            _source(),
            ("occ:op",),
            "operation",
            None,
            operation_id=operation.id,
        )
        tree = replace(bundle.semantic, regions=bundle.semantic.regions + (orphan,))
        report = validate_no_topology_duplication(tree, bundle.resolved_schedule)
        codes = {item.code for item in report.diagnostics}
        self.assertIn("VNEXT_UNREACHABLE_REGION", codes)
        self.assertIn("VNEXT_OPERATION_REGION_OWNERSHIP", codes)

    def test_domain_layout_physical_separation_rejects_cross_layer_reference(self):
        from tilesight_for_tilelang.vnext_schema import (
            validate_domain_layout_physical_separation,
        )

        bundle = _valid_bundle()
        layout = replace(
            bundle.semantic.layouts[0],
            fact_refs=(bundle.physical_overlay.lane_mappings[0].id,),
        )
        tree = replace(bundle.semantic, layouts=(layout,))
        lane = replace(
            bundle.physical_overlay.lane_mappings[0],
            layout_mapping_id="layout:missing",
        )
        overlay = replace(bundle.physical_overlay, lane_mappings=(lane,))
        codes = {
            item.code
            for item in validate_domain_layout_physical_separation(
                tree, overlay
            ).diagnostics
        }
        self.assertIn("VNEXT_PHYSICAL_REF_IN_LAYOUT", codes)
        self.assertIn("VNEXT_LANE_UNKNOWN_LAYOUT", codes)

    @covers_catalog_rules(
        test_id="TEST.SCH.COMPLETENESS.001",
        rule_ids=("SCH.COMPLETENESS.ACTION_PHYSICAL.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_graph_completeness_rejects_dropped_action_and_physical_group(self):
        from tilesight_for_tilelang.vnext_schema import validate_graph_completeness

        bundle = _valid_bundle()
        resolved = replace(
            bundle.resolved_schedule,
            consumed_action_ids=(),
            consumed_physical_group_ids=(),
            phases=(),
        )
        report = validate_graph_completeness(
            replace(bundle, resolved_schedule=resolved)
        )
        codes = {item.code for item in report.diagnostics}
        self.assertIn("VNEXT_UNACCOUNTED_ACTION", codes)
        self.assertIn("VNEXT_UNACCOUNTED_PHYSICAL_GROUP", codes)

    def test_completeness_starts_from_semantic_and_unknown_physical_facts(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalUnknownGroup,
            validate_graph_completeness,
        )

        bundle = _valid_bundle()
        resolved = replace(
            bundle.resolved_schedule,
            phases=(),
            consumed_action_ids=(),
            consumed_physical_group_ids=(),
            unknown_physical_group_ids=("physical:add",),
        )
        no_candidate = replace(bundle, candidate_actions=(), resolved_schedule=resolved)
        codes = {
            item.code for item in validate_graph_completeness(no_candidate).diagnostics
        }
        self.assertIn("VNEXT_SEMANTIC_FACT_WITHOUT_ACTION", codes)

        overlay = replace(
            bundle.physical_overlay,
            unknown_groups=(
                PhysicalUnknownGroup(
                    "physical:mystery",
                    "kernel:main",
                    None,
                    "fixture unknown group",
                    _source("generated_cuda"),
                ),
            ),
        )
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(bundle, physical_overlay=overlay)
            ).diagnostics
        }
        self.assertIn("VNEXT_UNACCOUNTED_PHYSICAL_GROUP", codes)

    def test_physical_group_cannot_be_consumed_by_two_phases(self):
        from tilesight_for_tilelang.vnext_schema import (
            ResolvedPhase,
            validate_graph_completeness,
        )

        bundle = _valid_bundle()
        second = ResolvedPhase(
            "phase:duplicate",
            "actor:cta",
            ("region:op",),
            physical_group_ids=("physical:add",),
        )
        resolved = replace(
            bundle.resolved_schedule,
            phases=bundle.resolved_schedule.phases + (second,),
        )
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(bundle, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_PHYSICAL_GROUP_CONSUMED_MULTIPLE_TIMES", codes)

    def test_overlay_binding_candidate_is_not_an_accepted_resolved_binding(self):
        from tilesight_for_tilelang.vnext_schema import validate_graph_completeness

        bundle = _valid_bundle()
        candidate = bundle.physical_overlay.binding_candidates[1]
        phase = replace(bundle.resolved_schedule.phases[0], binding_ids=(candidate.id,))
        unresolved = replace(bundle.resolved_schedule, phases=(phase,))
        report = validate_graph_completeness(
            replace(bundle, resolved_schedule=unresolved)
        )
        self.assertIn(
            "VNEXT_DANGLING_RESOLUTION_REFERENCE",
            {item.code for item in report.diagnostics},
        )

        report = validate_graph_completeness(bundle)
        self.assertTrue(report.valid, report.diagnostics)

    def test_physical_evidence_requires_artifact_provenance(self):
        from tilesight_for_tilelang.vnext_schema import validate_graph_completeness

        bundle = _valid_bundle()
        group = replace(bundle.physical_overlay.instruction_groups[0], source=_source())
        overlay = replace(bundle.physical_overlay, instruction_groups=(group,))
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(bundle, physical_overlay=overlay)
            ).diagnostics
        }
        self.assertIn("VNEXT_INVALID_PHYSICAL_PROVENANCE", codes)

    def test_opaque_executable_and_duplicate_candidate_are_conserved(self):
        from tilesight_for_tilelang.vnext_schema import (
            CandidateScheduleAction,
            OccurrenceDisposition,
            SemanticRegionFact,
            validate_graph_completeness,
        )

        bundle = _valid_bundle()
        unknown = SemanticRegionFact(
            "region:opaque",
            "region:opaque",
            _source(),
            ("occ:opaque",),
            "unknown",
            "region:root",
        )
        root = replace(
            bundle.semantic.regions[0],
            child_ids=bundle.semantic.regions[0].child_ids + (unknown.id,),
        )
        semantic = replace(
            bundle.semantic,
            regions=(root, *bundle.semantic.regions[1:], unknown),
            census_occurrence_ids=bundle.semantic.census_occurrence_ids
            + ("occ:opaque",),
            dispositions=bundle.semantic.dispositions
            + (
                OccurrenceDisposition(
                    "occ:opaque", "body.child[1]", "opaque_executable", (unknown.id,)
                ),
            ),
            coverage_state="partial",
        )
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(bundle, semantic=semantic)
            ).diagnostics
        }
        self.assertIn("VNEXT_SEMANTIC_FACT_WITHOUT_ACTION", codes)

        duplicate = CandidateScheduleAction(
            "action:add-again",
            ("region:op",),
            operation_ids=("op:add",),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(
                    bundle,
                    candidate_actions=bundle.candidate_actions + (duplicate,),
                )
            ).diagnostics
        }
        self.assertIn("VNEXT_SEMANTIC_FACT_IN_MULTIPLE_ACTIONS", codes)

    def test_thread_group_requires_actor_binding(self):
        from tilesight_for_tilelang.vnext_schema import validate_graph_completeness

        bundle = _valid_bundle()
        actor = replace(bundle.resolved_schedule.actors[0], binding_ids=())
        resolved = replace(bundle.resolved_schedule, actors=(actor,))
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(bundle, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_UNACCOUNTED_THREAD_GROUP", codes)

    def test_resolved_binding_cannot_use_itself_as_evidence(self):
        from tilesight_for_tilelang.vnext_schema import (
            SemanticPhysicalBinding,
            validate_graph_completeness,
        )

        bundle = _valid_bundle()
        forged = SemanticPhysicalBinding(
            "binding:self",
            "action",
            "exact",
            ("op:add",),
            ("physical:add",),
            _source("compiled_fact"),
            1.0,
            ("binding:self",),
        )
        resolved = replace(
            bundle.resolved_schedule,
            bindings=bundle.resolved_schedule.bindings + (forged,),
        )
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(bundle, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_DANGLING_RESOLUTION_REFERENCE", codes)

    def test_compiled_and_trace_references_are_checked_without_resolved_graph(self):
        from tilesight_for_tilelang.vnext_schema import (
            CompiledScheduleConstraints,
            RealizedExecutionTrace,
            validate_graph_completeness,
        )

        bundle = _valid_bundle()
        compiled = CompiledScheduleConstraints(
            "constraint:missing",
            "fixed",
            ("action:missing",),
            sources=(_source("generated_cuda"),),
        )
        trace = RealizedExecutionTrace(
            "realized", (("phase:missing", 0.0),), _source("runtime_trace")
        )
        codes = {
            item.code
            for item in validate_graph_completeness(
                replace(
                    bundle,
                    compiled_constraints=compiled,
                    resolved_schedule=None,
                    realized_trace=trace,
                )
            ).diagnostics
        }
        self.assertIn("VNEXT_DANGLING_RESOLUTION_REFERENCE", codes)
        self.assertIn("VNEXT_TRACE_WITHOUT_RESOLVED_GRAPH", codes)

    def test_persistent_periodic_coverage_and_digest_runtime_guards(self):
        from tilesight_for_tilelang.vnext_schema import (
            ControlFact,
            PeriodicRegionAnnotation,
            SemanticLoopFact,
            validate_kernel_plan_purity,
            validate_no_topology_duplication,
        )

        bundle = _valid_bundle()
        with self.assertRaises(ValueError):
            replace(bundle.semantic, coverage_state="bogus")
        with self.assertRaises(ValueError):
            replace(bundle.semantic.dispositions[0], state="silently_else")
        with self.assertRaises(ValueError):
            replace(bundle.resolved_schedule.bindings[0], kind="silently_else")
        with self.assertRaises(ValueError):
            SemanticLoopFact(
                "loop:bad",
                "loop:bad",
                _source(),
                ("occ:op",),
                "region:op",
                "axis:i",
                "finite",
                1,
                persistent=True,
            )
        zero_trip = SemanticLoopFact(
            "loop:zero",
            "loop:zero",
            _source(),
            ("occ:op",),
            "region:op",
            "axis:i",
            "finite",
            0,
        )
        self.assertEqual(zero_trip.trip_count, 0)
        with self.assertRaises(ValueError):
            replace(zero_trip, trip_count=-1)
        barrier_buffer = replace(bundle.semantic.buffers[0], scope="barrier")
        self.assertEqual(barrier_buffer.scope, "barrier")
        scalar_state_buffer = replace(
            bundle.semantic.buffers[0], scope="scalar_state", role="workspace"
        )
        self.assertEqual(scalar_state_buffer.scope, "scalar_state")
        binding_axis = replace(
            bundle.semantic.axes[0],
            kind="thread_binding",
            binding_tag="threadIdx.x",
        )
        self.assertEqual(binding_axis.binding_tag, "threadIdx.x")
        with self.assertRaises(ValueError):
            replace(bundle.semantic.axes[0], binding_tag="threadIdx.x")
        control = ControlFact(
            "control:sync",
            "control:sync",
            _source(),
            ("occ:op",),
            "sync",
            "region:op",
            side_effects_known=True,
            control_identity="tirx.tvm_storage_sync",
        )
        self.assertEqual(control.control_identity, "tirx.tvm_storage_sync")
        with self.assertRaises(ValueError):
            replace(control, control_identity=" bad ")
        with self.assertRaises(ValueError):
            PeriodicRegionAnnotation("periodic:bad", "resolved:root", (), 0)
        annotation = PeriodicRegionAnnotation("periodic:root", "resolved:root", (), 1)
        region = replace(
            bundle.resolved_schedule.execution_regions[0],
            periodic_annotation_id=annotation.id,
        )
        resolved = replace(
            bundle.resolved_schedule,
            execution_regions=(region,),
            periodic_annotations=(annotation,),
        )
        codes = {
            item.code
            for item in validate_no_topology_duplication(
                bundle.semantic, resolved
            ).diagnostics
        }
        self.assertIn("VNEXT_PERIODIC_ANNOTATION_ON_NON_LOOP", codes)

        loop = SemanticLoopFact(
            "loop:persistent",
            "loop:persistent",
            _source(),
            ("occ:op",),
            "region:op",
            "axis:i",
            "persistent",
            1,
            persistent=True,
        )
        disposition = replace(
            bundle.semantic.dispositions[-1],
            fact_ids=bundle.semantic.dispositions[-1].fact_ids + (loop.id,),
        )
        semantic = replace(
            bundle.semantic,
            loops=(loop,),
            dispositions=bundle.semantic.dispositions[:-1] + (disposition,),
        )
        codes = {
            item.code for item in validate_kernel_plan_purity(semantic).diagnostics
        }
        self.assertIn("VNEXT_INCOMPLETE_PERSISTENT_LOOP", codes)

        input_attributes = {"vector_width": 2}
        operation = replace(
            bundle.semantic.operations[0],
            source=replace(
                bundle.semantic.operations[0].source,
                details=input_attributes,
            ),
        )
        semantic = replace(bundle.semantic, operations=(operation,))
        frozen = replace(bundle, semantic=semantic)
        digest = frozen.facts_digest
        input_attributes["vector_width"] = 8
        self.assertEqual(frozen.facts_digest, digest)
        self.assertEqual(
            frozen.semantic.operations[0].source.details["vector_width"], 2
        )
        with self.assertRaises(TypeError):
            frozen.semantic.operations[0].source.details["new"] = 1

        failed = replace(
            bundle, semantic=replace(bundle.semantic, coverage_state="failed")
        )
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        report = validate_vnext_bundle(failed)
        self.assertFalse(report.valid)
        self.assertEqual(report.effective_coverage_state, "failed")

    def test_conditional_branch_requires_condition_and_true_region(self):
        from tilesight_for_tilelang.vnext_schema import (
            ControlFact,
            validate_kernel_plan_purity,
        )

        bundle = _valid_bundle()
        control = ControlFact(
            "control:if",
            "control:if",
            _source(),
            ("occ:op",),
            "conditional_branch",
            "region:op",
        )
        tree = replace(bundle.semantic, controls=(control,))
        codes = {item.code for item in validate_kernel_plan_purity(tree).diagnostics}
        self.assertIn("VNEXT_INCOMPLETE_CONDITIONAL_BRANCH", codes)

    def test_conditional_branch_rejects_dangling_targets(self):
        from tilesight_for_tilelang.vnext_schema import (
            ControlFact,
            validate_kernel_plan_purity,
        )

        bundle = _valid_bundle()
        control = ControlFact(
            "control:if",
            "control:if",
            _source(),
            ("occ:op",),
            "conditional_branch",
            "region:op",
            condition_expr_id="expr:missing",
            true_region_id="region:missing_true",
            false_region_id="region:missing_false",
        )
        disposition = replace(
            bundle.semantic.dispositions[-1],
            fact_ids=bundle.semantic.dispositions[-1].fact_ids + (control.id,),
        )
        tree = replace(
            bundle.semantic,
            controls=(control,),
            dispositions=bundle.semantic.dispositions[:-1] + (disposition,),
        )
        codes = {item.code for item in validate_kernel_plan_purity(tree).diagnostics}
        self.assertIn("VNEXT_DANGLING_SEMANTIC_REFERENCE", codes)

    def test_occurrence_conservation_is_bidirectional(self):
        from tilesight_for_tilelang.vnext_schema import validate_kernel_plan_purity

        bundle = _valid_bundle()
        expression = replace(
            bundle.semantic.expressions[0], occurrence_ids=("occ:root",)
        )
        tree = replace(
            bundle.semantic,
            expressions=(expression,),
            census_occurrence_ids=bundle.semantic.census_occurrence_ids + ("occ:op",),
        )
        codes = {item.code for item in validate_kernel_plan_purity(tree).diagnostics}
        self.assertIn("VNEXT_DUPLICATE_CENSUS_OCCURRENCE", codes)
        self.assertIn("VNEXT_FACT_DISPOSITION_MISMATCH", codes)

    def test_binding_ids_and_candidate_mapping_are_causal_and_conserved(self):
        from tilesight_for_tilelang.vnext_schema import (
            SemanticPhysicalBinding,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        candidate = bundle.physical_overlay.binding_candidates[0]
        accepted = bundle.resolved_schedule.bindings[0]

        collision = replace(accepted, id=candidate.id, evidence_ids=(candidate.id,))
        collision_actor = replace(
            bundle.resolved_schedule.actors[0], binding_ids=(collision.id,)
        )
        collision_graph = replace(
            bundle.resolved_schedule,
            actors=(collision_actor,),
            bindings=(collision,),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, resolved_schedule=collision_graph)
            ).diagnostics
        }
        self.assertIn("VNEXT_BINDING_ID_LAYER_COLLISION", codes)

        action_candidate = SemanticPhysicalBinding(
            "binding-candidate:add",
            "action",
            "candidate",
            ("action:add",),
            ("physical:add",),
            _source("generated_cuda"),
            1.0,
            ("physical:add",),
        )
        overlay = replace(
            bundle.physical_overlay,
            binding_candidates=bundle.physical_overlay.binding_candidates
            + (action_candidate,),
        )
        unrelated = SemanticPhysicalBinding(
            "binding:unrelated",
            "access",
            "exact",
            ("access:x",),
            ("physical:add",),
            _source("compiled_fact"),
            1.0,
            (action_candidate.id,),
        )
        phase = replace(bundle.resolved_schedule.phases[0], binding_ids=(unrelated.id,))
        graph = replace(
            bundle.resolved_schedule,
            phases=(phase,),
            bindings=bundle.resolved_schedule.bindings + (unrelated,),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, physical_overlay=overlay, resolved_schedule=graph)
            ).diagnostics
        }
        self.assertIn("VNEXT_BINDING_CANDIDATE_SCOPE_MISMATCH", codes)
        self.assertIn("VNEXT_BINDING_CANDIDATE_ENDPOINT_MISMATCH", codes)

        duplicated = replace(accepted, id="binding:cta-again")
        actor = replace(
            bundle.resolved_schedule.actors[0],
            binding_ids=(accepted.id, duplicated.id),
        )
        graph = replace(
            bundle.resolved_schedule,
            actors=(actor,),
            bindings=(accepted, duplicated),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, resolved_schedule=graph)
            ).diagnostics
        }
        self.assertIn("VNEXT_BINDING_CANDIDATE_CONSUMED_MULTIPLE_TIMES", codes)

    def test_binding_candidate_requires_both_typed_endpoints(self):
        from tilesight_for_tilelang.vnext_schema import SemanticPhysicalBinding

        with self.assertRaisesRegex(ValueError, "non-empty semantic and physical"):
            SemanticPhysicalBinding(
                "binding-candidate:empty",
                "action",
                "candidate",
                (),
                (),
                _source("generated_cuda"),
                0.0,
                ("physical:add",),
            )

    def test_embedded_error_and_invalid_source_confidence_cannot_be_complete(self):
        from tilesight_for_tilelang.models import Diagnostic, FactSource
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        diagnostic = Diagnostic(
            "FIXTURE_ERROR",
            "error",
            "producer reported an error",
            boundary="adapter.fixture",
        )
        semantic = replace(bundle.semantic, diagnostics=(diagnostic,))
        report = validate_vnext_bundle(replace(bundle, semantic=semantic))
        self.assertFalse(report.valid)
        self.assertEqual(report.effective_coverage_state, "failed")
        self.assertIn("FIXTURE_ERROR", {item.code for item in report.diagnostics})

        with self.assertRaisesRegex(ValueError, "confidence"):
            FactSource(  # type: ignore[arg-type]
                "semantic_tir", "fixture", confidence="silently_else"
            )

    def test_unknown_transport_or_reduction_cannot_claim_complete_physical_coverage(
        self,
    ):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalReductionEvidence,
            PhysicalTransportEvidence,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        transport = PhysicalTransportEvidence(
            "transport:unknown",
            ("access:x",),
            ("physical:add",),
            "unknown",
            "global_to_register",
            None,
            _source("generated_cuda"),
        )
        reduction = PhysicalReductionEvidence(
            "reduction:unknown",
            "op:add",
            ("physical:add",),
            "unknown",
            ("thread:cta",),
            _source("generated_cuda"),
        )
        overlay = replace(
            bundle.physical_overlay,
            transports=(transport,),
            reductions=(reduction,),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, physical_overlay=overlay)
            ).diagnostics
        }
        self.assertIn("VNEXT_FALSE_COMPLETE_PHYSICAL_COVERAGE", codes)

    def test_buffer_load_and_dynamic_loop_require_typed_semantic_owners(self):
        from tilesight_for_tilelang.vnext_schema import (
            SemanticLoopFact,
            validate_kernel_plan_purity,
        )

        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "typed access leaf"):
            replace(
                bundle.semantic.expressions[0],
                opcode="BufferLoad ",
                expression_class="load",
            )

        loop = SemanticLoopFact(
            "loop:dynamic",
            "loop:dynamic",
            _source(),
            ("occ:op",),
            "region:op",
            "axis:i",
            "finite",
            None,
            trip_count_expr_id="expr:index",
        )
        disposition = replace(
            bundle.semantic.dispositions[-1],
            fact_ids=bundle.semantic.dispositions[-1].fact_ids + (loop.id,),
        )
        semantic = replace(
            bundle.semantic,
            loops=(loop,),
            dispositions=bundle.semantic.dispositions[:-1] + (disposition,),
        )
        codes = {
            item.code for item in validate_kernel_plan_purity(semantic).diagnostics
        }
        self.assertIn("VNEXT_LOOP_OWNED_BY_NON_LOOP_REGION", codes)
        self.assertIn("VNEXT_INVALID_LOOP_TRIP_COUNT_EXPRESSION", codes)

    def test_complete_periodic_annotation_requires_semantic_and_boundary_evidence(self):
        from tilesight_for_tilelang.vnext_schema import (
            PeriodicRegionAnnotation,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        annotation = PeriodicRegionAnnotation("periodic:empty", "resolved:root", (), 1)
        region = replace(
            bundle.resolved_schedule.execution_regions[0],
            kind="loop",
            periodic_annotation_id=annotation.id,
        )
        resolved = replace(
            bundle.resolved_schedule,
            execution_regions=(region,),
            periodic_annotations=(annotation,),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_INCOMPLETE_PERIODIC_ANNOTATION", codes)

    def test_complete_resolution_requires_complete_semantic_and_physical_inputs(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        phase = replace(
            bundle.resolved_schedule.phases[0],
            physical_group_ids=(),
            binding_ids=(),
        )
        actor = replace(bundle.resolved_schedule.actors[0], binding_ids=())
        resolved = replace(
            bundle.resolved_schedule,
            phases=(phase,),
            actors=(actor,),
            bindings=(),
            consumed_physical_group_ids=(),
            coverage_state="complete",
        )
        report = validate_vnext_bundle(
            replace(bundle, physical_overlay=None, resolved_schedule=resolved)
        )
        self.assertFalse(report.valid)
        self.assertIn(
            "VNEXT_COMPLETE_RESOLUTION_REQUIRES_COMPLETE_INPUTS",
            {item.code for item in report.diagnostics},
        )

    def test_opaque_operation_cannot_hide_under_decoded_disposition(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        operation = replace(
            bundle.semantic.operations[0],
            kind="opaque",
            call_identity="tir.call.unknown",
        )
        semantic = replace(bundle.semantic, operations=(operation,))
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, semantic=semantic)
            ).diagnostics
        }
        self.assertIn("VNEXT_OPAQUE_OPERATION_DISPOSITION_MISMATCH", codes)
        self.assertIn("VNEXT_FALSE_COMPLETE_SEMANTIC_COVERAGE", codes)

    def test_physical_vocabularies_reject_unknown_spellings(self):
        from tilesight_for_tilelang.vnext_schema import PhysicalTransportEvidence

        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "physical instruction kind"):
            replace(bundle.physical_overlay.instruction_groups[0], kind="unknown")
        with self.assertRaisesRegex(ValueError, "physical transport"):
            PhysicalTransportEvidence(
                "transport:mystery",
                ("access:x",),
                ("physical:add",),
                "mystery_transport",
                "global_to_register",
                None,
                _source("generated_cuda"),
            )
        with self.assertRaisesRegex(ValueError, "direction"):
            PhysicalTransportEvidence(
                "transport:bad-direction",
                ("access:x",),
                ("physical:add",),
                "tma",
                "g2r",
                None,
                _source("generated_cuda"),
            )

    def test_parent_container_rejects_wrong_dataclass_member_type(self):
        from tilesight_for_tilelang.vnext_schema import PhysicalControlGroup

        bundle = _valid_bundle()
        control = PhysicalControlGroup(
            "physical:add",
            "kernel:main",
            "barrier",
            (),
            _source("generated_cuda"),
        )
        with self.assertRaisesRegex(TypeError, "instruction_groups"):
            replace(bundle.physical_overlay, instruction_groups=(control,))

    def test_binding_cardinality_counts_unique_endpoints(self):
        bundle = _valid_bundle()
        candidate = bundle.physical_overlay.binding_candidates[0]
        with self.assertRaisesRegex(ValueError, "endpoints must be unique"):
            replace(
                candidate,
                kind="fused",
                semantic_fact_ids=("region:root", "region:root"),
            )

    def test_periodic_annotation_must_equal_authoritative_semantic_loop(self):
        from tilesight_for_tilelang.vnext_schema import (
            OccurrenceDisposition,
            PeriodicRegionAnnotation,
            SemanticLoopFact,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        loop = SemanticLoopFact(
            "loop:i",
            "loop:i",
            _source(),
            ("occ:loop",),
            "region:op",
            "axis:i",
            "pipelined",
            128,
            pipeline_stages=2,
        )
        operation_region = replace(
            bundle.semantic.regions[1],
            kind="pipelined_loop",
            loop_axis_id="axis:i",
        )
        semantic = replace(
            bundle.semantic,
            regions=(bundle.semantic.regions[0], operation_region),
            loops=(loop,),
            census_occurrence_ids=bundle.semantic.census_occurrence_ids + ("occ:loop",),
            dispositions=bundle.semantic.dispositions
            + (
                OccurrenceDisposition(
                    "occ:loop",
                    "body.child[0].loop",
                    "decoded_region_metadata",
                    (loop.id,),
                ),
            ),
        )
        annotation = PeriodicRegionAnnotation(
            "periodic:i",
            "resolved:root",
            (loop.id,),
            999,
            stages=7,
            boundary_anchor_phase_id="phase:add",
            selection_evidence_ids=(loop.id,),
        )
        region = replace(
            bundle.resolved_schedule.execution_regions[0],
            kind="periodic_loop",
            periodic_annotation_id=annotation.id,
        )
        resolved = replace(
            bundle.resolved_schedule,
            execution_regions=(region,),
            periodic_annotations=(annotation,),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, semantic=semantic, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH", codes)
        self.assertIn("VNEXT_PERIODIC_STAGE_SEMANTIC_MISMATCH", codes)

    def test_empty_physical_overlay_cannot_be_complete_input(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalExecutionOverlay,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        empty = PhysicalExecutionOverlay("1.1", coverage_state="complete")
        resolved = replace(
            bundle.resolved_schedule,
            actors=(replace(bundle.resolved_schedule.actors[0], binding_ids=()),),
            phases=(
                replace(
                    bundle.resolved_schedule.phases[0],
                    physical_group_ids=(),
                    binding_ids=(),
                ),
            ),
            bindings=(),
            consumed_physical_group_ids=(),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, physical_overlay=empty, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_FALSE_COMPLETE_PHYSICAL_COVERAGE", codes)

    def test_unknown_control_and_semantic_kind_typos_are_not_complete(self):
        from tilesight_for_tilelang.vnext_schema import (
            ControlFact,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        control = ControlFact(
            "control:unknown",
            "control:unknown",
            _source(),
            ("occ:op",),
            "unknown_control",
            "region:op",
        )
        disposition = replace(
            bundle.semantic.dispositions[-1],
            fact_ids=bundle.semantic.dispositions[-1].fact_ids + (control.id,),
        )
        semantic = replace(
            bundle.semantic,
            controls=(control,),
            dispositions=bundle.semantic.dispositions[:-1] + (disposition,),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, semantic=semantic)
            ).diagnostics
        }
        self.assertIn("VNEXT_FALSE_COMPLETE_SEMANTIC_COVERAGE", codes)
        with self.assertRaisesRegex(ValueError, "semantic control kind"):
            replace(control, kind="conditonal_branch")
        with self.assertRaisesRegex(ValueError, "semantic region kind"):
            replace(bundle.semantic.regions[1], kind="operaton")
        with self.assertRaisesRegex(ValueError, "semantic operation kind"):
            replace(bundle.semantic.operations[0], kind="elemntwise")

    def test_candidate_action_and_resolved_phase_require_origins(self):
        from tilesight_for_tilelang.vnext_schema import (
            CandidateScheduleAction,
            ResolvedPhase,
        )

        with self.assertRaisesRegex(ValueError, "semantic origin"):
            CandidateScheduleAction(
                "action:ghost",
                (),
                producer_id="fixture",
                producer_version="1",
            )
        with self.assertRaisesRegex(ValueError, "origin"):
            ResolvedPhase("phase:ghost", "actor:cta", ())

    def test_nested_dataclass_parent_type_is_checked_before_validation(self):
        from tilesight_for_tilelang.vnext_schema import PhysicalCheckpoint

        bundle = _valid_bundle()
        wrong = PhysicalCheckpoint("checkpoint:not-payload", _source("generated_cuda"))
        with self.assertRaisesRegex(TypeError, "PrimitiveCallPayload"):
            replace(bundle.semantic.operations[0], primitive_payload=wrong)

    def test_expression_graph_requires_typed_roots_and_is_acyclic(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "value root"):
            replace(
                bundle.semantic.expressions[0],
                expression_class="load",
                access_leaf_id="access:x",
            )
        cyclic = replace(bundle.semantic.expressions[0], operand_ids=("expr:index",))
        semantic = replace(bundle.semantic, expressions=(cyclic,))
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, semantic=semantic)
            ).diagnostics
        }
        self.assertIn("VNEXT_EXPRESSION_GRAPH_CYCLE", codes)

    def test_remaining_physical_vocabularies_reject_typos(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalMemoryAllocationEvidence,
            PhysicalRegisterPolicyEvidence,
        )

        with self.assertRaisesRegex(ValueError, "memory scope"):
            PhysicalMemoryAllocationEvidence(
                "alloc:x",
                "buffer:x",
                "shraed",
                256,
                (),
                _source("generated_cuda"),
            )
        with self.assertRaisesRegex(ValueError, "register policy"):
            PhysicalRegisterPolicyEvidence(
                "regpol:x",
                "thread:cta",
                32,
                "setmaxnrg",
                _source("generated_cuda"),
            )

    def test_public_encoder_rejects_invalid_bundle_before_persistence(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

        with self.assertRaisesRegex(ValueError, "VNEXT_SEMANTIC_FACT_WITHOUT_ACTION"):
            encode_analysis_plan_bundle(replace(_valid_bundle(), candidate_actions=()))

    def test_access_predicate_reference_is_global_and_encoder_enforced(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        access = replace(
            bundle.semantic.accesses[0], predicate_expr_id="expr:does-not-exist"
        )
        bad = replace(
            bundle,
            semantic=replace(bundle.semantic, accesses=(access,)),
        )
        report = validate_vnext_bundle(bad)
        self.assertFalse(report.valid)
        self.assertIn(
            "VNEXT_DANGLING_SEMANTIC_REFERENCE",
            {item.code for item in report.diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "VNEXT_DANGLING_SEMANTIC_REFERENCE"):
            encode_analysis_plan_bundle(bad)

        cyclic = replace(bundle.semantic.expressions[0], operand_ids=("expr:index",))
        semantic = replace(bundle.semantic, expressions=(cyclic,), accesses=())
        report = validate_vnext_bundle(replace(bundle, semantic=semantic))
        self.assertIn(
            "VNEXT_EXPRESSION_GRAPH_CYCLE",
            {item.code for item in report.diagnostics},
        )

    def test_derived_evidence_requires_a_versioned_typed_payload(self):
        from tilesight_for_tilelang.models import Provenance
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import (
            DerivedEvidenceRecord,
            LogicalMultiplicityEvidence,
        )

        with self.assertRaisesRegex(TypeError, "typed payload"):
            DerivedEvidenceRecord(
                "evidence:foreign",
                "fixture-analyzer",
                "1",
                ("op:add",),
                Provenance(
                    "tilelang",
                    None,
                    "sm90",
                    "tir",
                    {},
                    "hash",
                ),
                1.0,
            )
        evidence = DerivedEvidenceRecord(
            "evidence:multiplicity",
            "fixture-analyzer",
            "1",
            ("op:add", "axis:i"),
            LogicalMultiplicityEvidence((128,), 128, ("op:add",), ("axis:i",), "exact"),
            1.0,
        )
        self.assertEqual(evidence.kind, "logical_multiplicity")
        bundle = replace(_valid_bundle(), derived_evidence=(evidence,))
        decoded = decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle))
        self.assertEqual(decoded.derived_evidence, (evidence,))

    def test_remaining_scheduling_vocabularies_are_typed(self):
        from tilesight_for_tilelang.vnext_schema import (
            GraphConstructionHint,
            ResolvedResourceOrder,
        )

        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "requested semantic transport"):
            replace(bundle.semantic.accesses[0], requested_transport="tmma")
        with self.assertRaisesRegex(ValueError, "graph hint kind"):
            GraphConstructionHint(
                "hint:typo",
                "phase_groping",
                ("op:add",),
                _source("user_assertion"),
            )
        with self.assertRaisesRegex(ValueError, "resolved resource"):
            ResolvedResourceOrder(
                "order:typo",
                "tmaa-channel",
                ("phase:add",),
                "fixed",
                ("physical:add",),
            )
        with self.assertRaisesRegex(ValueError, "order policy"):
            ResolvedResourceOrder(
                "order:policy-typo",
                "tma",
                ("phase:add",),
                "fiixed",
                ("physical:add",),
            )

    def test_compiled_constraints_require_artifact_provenance_identity(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.vnext_schema import CompiledScheduleConstraints

        source = FactSource("generated_cuda", "compiler", confidence="exact")
        with self.assertRaisesRegex(ValueError, "source_ref"):
            CompiledScheduleConstraints(
                "constraint:provenance", "fixed", ("action:add",), sources=(source,)
            )


class SeventhReviewRegressionTest(unittest.TestCase):
    def test_physical_phase_requires_causal_action_binding(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        phase = replace(bundle.resolved_schedule.phases[0], binding_ids=())
        resolved = replace(
            bundle.resolved_schedule,
            phases=(phase,),
            bindings=bundle.resolved_schedule.bindings[:1],
            unresolved_binding_candidate_ids=("binding-candidate:add",),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(bundle, resolved_schedule=resolved)
            ).diagnostics
        }
        self.assertIn("VNEXT_PHASE_ACTION_WITHOUT_PHYSICAL_BINDING", codes)
        self.assertIn("VNEXT_PHASE_PHYSICAL_WITHOUT_SEMANTIC_BINDING", codes)

    def test_compiled_constraint_requires_matching_resolved_order(self):
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import (
            CompiledScheduleConstraints,
            ResolvedCompiledConstraintWitness,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        constraint = CompiledScheduleConstraints(
            "constraint:add",
            "fixed",
            ("physical:add", "action:add"),
            sources=(_source("generated_cuda"),),
        )
        bad = replace(bundle, compiled_constraints=constraint)
        codes = {item.code for item in validate_vnext_bundle(bad).diagnostics}
        self.assertIn("VNEXT_COMPILED_CONSTRAINT_NOT_RESOLVED", codes)

        witness = ResolvedCompiledConstraintWitness(
            "witness:add",
            constraint.id,
            ("phase:add",),
            "preserved",
            supporting_binding_ids=("binding:add",),
        )
        good = replace(
            bundle,
            compiled_constraints=constraint,
            resolved_schedule=replace(
                bundle.resolved_schedule, compiled_constraint_witnesses=(witness,)
            ),
        )
        self.assertTrue(validate_vnext_bundle(good).valid)
        self.assertEqual(
            decode_analysis_plan_bundle(
                encode_analysis_plan_bundle(good)
            ).compiled_constraints,
            constraint,
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            replace(constraint, ordered_input_ids=("action:add", "action:add"))

    def test_resolved_dependency_requires_evidence_and_valid_self_edge(self):
        from tilesight_for_tilelang.vnext_schema import ResolvedDependency

        with self.assertRaisesRegex(ValueError, "input evidence"):
            ResolvedDependency(
                "dep:empty", "phase:add", "phase:add", "program_order", ()
            )
        with self.assertRaisesRegex(ValueError, "self edges"):
            ResolvedDependency(
                "dep:self",
                "phase:add",
                "phase:add",
                "program_order",
                ("op:add",),
            )
        loop_edge = ResolvedDependency(
            "dep:carry",
            "phase:add",
            "phase:add",
            "loop_carried",
            ("op:add",),
            1,
        )
        self.assertEqual(loop_edge.iteration_distance, 1)

    def test_public_codec_rejects_dataclass_subclasses(self):
        from dataclasses import dataclass, fields

        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import AnalysisPlanBundle

        @dataclass(frozen=True)
        class EvilBundle(AnalysisPlanBundle):
            extra: str = "x"

        bundle = _valid_bundle()
        evil = EvilBundle(
            **{
                item.name: getattr(bundle, item.name)
                for item in fields(AnalysisPlanBundle)
                if item.init
            }
        )
        with self.assertRaisesRegex(TypeError, "exactly AnalysisPlanBundle"):
            encode_analysis_plan_bundle(evil)

    def test_layout_kind_is_typed_and_unknown_prevents_complete(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "layout kind"):
            replace(bundle.semantic.layouts[0], layout_kind="row_mjaor_typo")
        unknown = replace(bundle.semantic.layouts[0], layout_kind="unknown")
        report = validate_vnext_bundle(
            replace(bundle, semantic=replace(bundle.semantic, layouts=(unknown,)))
        )
        self.assertIn(
            "VNEXT_FALSE_COMPLETE_SEMANTIC_COVERAGE",
            {item.code for item in report.diagnostics},
        )

    def test_resolution_bookkeeping_ids_are_unique(self):
        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "consumed action"):
            replace(
                bundle.resolved_schedule,
                consumed_action_ids=("action:add", "action:add"),
            )
        with self.assertRaisesRegex(ValueError, "consumed physical"):
            replace(
                bundle.resolved_schedule,
                consumed_physical_group_ids=("physical:add", "physical:add"),
            )

    def test_realized_trace_requires_replayable_nonnegative_timestamps(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.vnext_schema import RealizedExecutionTrace

        with self.assertRaisesRegex(ValueError, "source_ref"):
            RealizedExecutionTrace(
                "realized",
                (("phase:add", 0.0),),
                FactSource("runtime_trace", "profiler"),
            )
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            RealizedExecutionTrace(
                "realized", (("phase:add", -1.0),), _source("runtime_trace")
            )
        with self.assertRaisesRegex(ValueError, "monotonic"):
            RealizedExecutionTrace(
                "realized",
                (("phase:add", 2.0), ("phase:add", 1.0)),
                _source("runtime_trace"),
            )


class EighthReviewRegressionTest(unittest.TestCase):
    def test_occurrence_and_unresolved_conservation_reject_duplicates(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        with self.assertRaisesRegex(ValueError, "fact ids must be unique"):
            replace(
                bundle.semantic.dispositions[-1],
                fact_ids=(*bundle.semantic.dispositions[-1].fact_ids, "op:add"),
            )
        operation = replace(
            bundle.semantic.operations[0], occurrence_ids=("occ:op", "occ:op")
        )
        report = validate_vnext_bundle(
            replace(bundle, semantic=replace(bundle.semantic, operations=(operation,)))
        )
        self.assertIn(
            "VNEXT_DUPLICATE_FACT_OCCURRENCE",
            {item.code for item in report.diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "unresolved semantic fact"):
            replace(
                bundle,
                unresolved_semantic_fact_ids=("op:add", "op:add"),
            )

    def test_typed_derived_payloads_reject_internal_contradictions(self):
        from tilesight_for_tilelang.vnext_schema import (
            CompletionDerivationEvidence,
            ContractionDomainEvidence,
            DependencyDerivationEvidence,
            LogicalMultiplicityEvidence,
        )

        with self.assertRaisesRegex(ValueError, "unknown completion"):
            CompletionDerivationEvidence(("op:add",), "unknown", "exact")
        with self.assertRaisesRegex(ValueError, "non-loop"):
            DependencyDerivationEvidence(
                ("op:add",),
                ("op:add",),
                "read_after_write",
                7,
                "exact",
            )
        with self.assertRaisesRegex(ValueError, "unknown/non-positive"):
            LogicalMultiplicityEvidence(
                ("unknown",), "unknown", ("op:add",), ("axis:i",), "exact"
            )
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            ContractionDomainEvidence(
                "op:add",
                ("access:x",),
                ("access:y",),
                (),
                ("axis:i",),
                ("axis:i",),
                "exact",
            )

    def test_resolved_dependency_requires_typed_endpoint_proof(self):
        from tilesight_for_tilelang.vnext_schema import (
            CandidateScheduleAction,
            DependencyDerivationEvidence,
            DerivedEvidenceRecord,
            ResolvedActor,
            ResolvedDependency,
            ResolvedExecutionRegion,
            ResolvedPhase,
            ResolvedScheduleGraph,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        forged = ResolvedDependency(
            "dep:fake",
            "phase:add",
            "phase:add",
            "loop_carried",
            ("axis:i",),
            1,
        )
        report = validate_vnext_bundle(
            replace(
                bundle,
                resolved_schedule=replace(
                    bundle.resolved_schedule, dependencies=(forged,)
                ),
            )
        )
        self.assertIn(
            "VNEXT_INVALID_DEPENDENCY_PROOF",
            {item.code for item in report.diagnostics},
        )
        loop_proof = DerivedEvidenceRecord(
            "evidence:fake-loop",
            "fixture_dependency_analyzer",
            "1",
            ("op:add",),
            DependencyDerivationEvidence(
                ("op:add",), ("op:add",), "loop_carried", 1, "exact"
            ),
            1.0,
        )
        typed_but_unscoped = replace(forged, evidence_ids=(loop_proof.id,))
        report = validate_vnext_bundle(
            replace(
                bundle,
                derived_evidence=(loop_proof,),
                resolved_schedule=replace(
                    bundle.resolved_schedule, dependencies=(typed_but_unscoped,)
                ),
            )
        )
        self.assertIn(
            "VNEXT_INVALID_DEPENDENCY_PROOF",
            {item.code for item in report.diagnostics},
        )

        access_action = CandidateScheduleAction(
            "action:access",
            ("region:op",),
            access_ids=("access:x",),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        proof = DerivedEvidenceRecord(
            "evidence:program-order",
            "fixture_dependency_analyzer",
            "1",
            ("access:x", "op:add"),
            DependencyDerivationEvidence(
                ("access:x",), ("op:add",), "program_order", 0, "exact"
            ),
            1.0,
        )
        dependency = ResolvedDependency(
            "dep:program-order",
            "phase:access",
            "phase:add",
            "program_order",
            (proof.id,),
        )
        resolved = ResolvedScheduleGraph(
            schema_version=bundle.semantic.schema_version,
            resolver_id="semantic-resolver",
            resolver_version="1",
            semantic_root_region_id="region:root",
            root_execution_region_id="resolved:semantic",
            execution_regions=(
                ResolvedExecutionRegion(
                    "resolved:semantic",
                    "kernel",
                    None,
                    child_ids=("resolved:semantic-op",),
                    semantic_region_ids=("region:root",),
                ),
                ResolvedExecutionRegion(
                    "resolved:semantic-op",
                    "operation",
                    "resolved:semantic",
                    semantic_region_ids=("region:op",),
                    phase_ids=("phase:access", "phase:add"),
                ),
            ),
            phases=(
                ResolvedPhase(
                    "phase:access",
                    "actor:semantic",
                    ("region:op",),
                    (access_action.id,),
                ),
                ResolvedPhase(
                    "phase:add",
                    "actor:semantic",
                    ("region:op",),
                    ("action:add",),
                ),
            ),
            actors=(ResolvedActor("actor:semantic", "generic"),),
            dependencies=(dependency,),
            consumed_action_ids=(access_action.id, "action:add"),
            coverage_state="partial",
        )
        proven = replace(
            bundle,
            derived_evidence=(proof,),
            candidate_actions=(
                access_action,
                replace(bundle.candidate_actions[0], access_ids=()),
            ),
            physical_overlay=None,
            resolved_schedule=resolved,
        )
        proven_report = validate_vnext_bundle(proven)
        self.assertTrue(proven_report.valid, proven_report.diagnostics)

    def test_best_effort_constraint_requires_and_projects_inputs(self):
        from tilesight_for_tilelang.vnext_schema import (
            CompiledScheduleConstraints,
            ResolvedCompiledConstraintWitness,
            validate_vnext_bundle,
        )

        with self.assertRaisesRegex(ValueError, "requires unordered inputs"):
            CompiledScheduleConstraints(
                "constraint:empty",
                "best_effort",
                sources=(_source("generated_cuda"),),
            )
        bundle = _valid_bundle()
        constraint = CompiledScheduleConstraints(
            "constraint:best",
            "best_effort",
            best_effort_input_ids=("action:add", "physical:add"),
            sources=(_source("generated_cuda"),),
        )
        witness = ResolvedCompiledConstraintWitness(
            "witness:best",
            constraint.id,
            ("phase:add",),
            "selected",
            supporting_binding_ids=("binding:add",),
        )
        good = replace(
            bundle,
            compiled_constraints=constraint,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                compiled_constraint_witnesses=(witness,),
            ),
        )
        self.assertTrue(validate_vnext_bundle(good).valid)
        unrelated = replace(witness, phase_ids=("phase:missing",))
        bad = replace(
            good,
            resolved_schedule=replace(
                good.resolved_schedule,
                compiled_constraint_witnesses=(unrelated,),
            ),
        )
        self.assertFalse(validate_vnext_bundle(bad).valid)
        unrelated_support = replace(witness, supporting_binding_ids=("binding:cta",))
        bad_support = replace(
            good,
            resolved_schedule=replace(
                good.resolved_schedule,
                compiled_constraint_witnesses=(unrelated_support,),
            ),
        )
        self.assertIn(
            "VNEXT_COMPILED_WITNESS_UNRELATED_SUPPORT",
            {item.code for item in validate_vnext_bundle(bad_support).diagnostics},
        )

    def test_semantic_only_multi_action_phase_requires_grouping_evidence(self):
        from tilesight_for_tilelang.vnext_schema import (
            CandidateScheduleAction,
            DependencyDerivationEvidence,
            DerivedEvidenceRecord,
            LogicalMultiplicityEvidence,
            PhaseGroupingEvidence,
            PhysicalInstructionGroup,
            ResolvedActor,
            ResolvedExecutionRegion,
            ResolvedPhase,
            ResolvedScheduleGraph,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        second = CandidateScheduleAction(
            "action:access",
            ("region:op",),
            access_ids=("access:x",),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        phase = ResolvedPhase(
            "phase:semantic",
            "actor:semantic",
            ("region:op",),
            ("action:add", second.id),
        )
        resolved = ResolvedScheduleGraph(
            schema_version=bundle.semantic.schema_version,
            resolver_id="semantic-resolver",
            resolver_version="1",
            semantic_root_region_id="region:root",
            root_execution_region_id="resolved:semantic",
            execution_regions=(
                ResolvedExecutionRegion(
                    "resolved:semantic",
                    "kernel",
                    None,
                    child_ids=("resolved:semantic-op",),
                    semantic_region_ids=("region:root",),
                ),
                ResolvedExecutionRegion(
                    "resolved:semantic-op",
                    "operation",
                    "resolved:semantic",
                    semantic_region_ids=("region:op",),
                    phase_ids=(phase.id,),
                ),
            ),
            phases=(phase,),
            actors=(ResolvedActor("actor:semantic", "generic"),),
            consumed_action_ids=("action:add", second.id),
            coverage_state="partial",
        )
        no_grouping = replace(
            bundle,
            candidate_actions=(
                replace(bundle.candidate_actions[0], access_ids=()),
                second,
            ),
            physical_overlay=None,
            resolved_schedule=resolved,
        )
        report = validate_vnext_bundle(no_grouping)
        self.assertIn(
            "VNEXT_MULTI_ACTION_PHASE_WITHOUT_GROUPING_EVIDENCE",
            {item.code for item in report.diagnostics},
        )
        phantom = CandidateScheduleAction(
            "action:phantom-root",
            ("region:root",),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        phantom_bundle = replace(
            bundle, candidate_actions=(*bundle.candidate_actions, phantom)
        )
        self.assertIn(
            "VNEXT_NONEXECUTABLE_REGION_ONLY_ACTION",
            {item.code for item in validate_vnext_bundle(phantom_bundle).diagnostics},
        )
        sequence_proof = DerivedEvidenceRecord(
            "evidence:grouping-order",
            "fixture-grouping-analyzer",
            "1",
            ("op:add", "access:x"),
            DependencyDerivationEvidence(
                ("op:add",), ("access:x",), "program_order", 0, "exact"
            ),
            1.0,
        )
        grouping = PhaseGroupingEvidence(
            "grouping:semantic",
            ("action:add", second.id),
            (),
            (sequence_proof.id,),
            "explicit_sequence",
            _source("enriched_fact"),
            "fixture-grouping-analyzer",
            "1",
        )
        grouped_phase = replace(phase, grouping_evidence_ids=(grouping.id,))
        grouped = replace(
            no_grouping,
            derived_evidence=(sequence_proof,),
            phase_grouping_evidence=(grouping,),
            resolved_schedule=replace(
                resolved,
                phases=(grouped_phase,),
                consumed_grouping_evidence_ids=(grouping.id,),
                consumed_internal_dependency_evidence_ids=(sequence_proof.id,),
            ),
        )
        grouped_report = validate_vnext_bundle(grouped)
        self.assertTrue(grouped_report.valid, grouped_report.diagnostics)
        reversed_sequence_proof = replace(
            sequence_proof,
            input_fact_ids=("access:x", "op:add"),
            payload=DependencyDerivationEvidence(
                ("access:x",), ("op:add",), "program_order", 0, "exact"
            ),
        )
        reversed_sequence = replace(
            grouped,
            derived_evidence=(reversed_sequence_proof,),
        )
        self.assertIn(
            "VNEXT_INVALID_PHASE_GROUPING_RELATION",
            {
                item.code
                for item in validate_vnext_bundle(reversed_sequence).diagnostics
            },
        )
        unrelated_grouping = replace(
            grouping, semantic_fact_ids=("axis:i",), derived_evidence_ids=()
        )
        unrelated = replace(
            grouped,
            phase_grouping_evidence=(unrelated_grouping,),
        )
        self.assertIn(
            "VNEXT_INVALID_PHASE_GROUPING_RELATION",
            {item.code for item in validate_vnext_bundle(unrelated).diagnostics},
        )
        split_iteration_support = replace(
            grouping,
            rationale="shared_iteration",
            semantic_fact_ids=("axis:i",),
            derived_evidence_ids=(),
        )
        split_iteration = replace(
            grouped,
            phase_grouping_evidence=(split_iteration_support,),
        )
        self.assertIn(
            "VNEXT_INVALID_PHASE_GROUPING_RELATION",
            {item.code for item in validate_vnext_bundle(split_iteration).diagnostics},
        )

        access_group = PhysicalInstructionGroup(
            "physical:access",
            "kernel:main",
            "load_store",
            ("ld.global",),
            _source("generated_cuda"),
        )
        add_candidate = bundle.physical_overlay.binding_candidates[1]
        access_candidate = replace(
            add_candidate,
            id="binding-candidate:access",
            semantic_fact_ids=(second.id,),
            physical_group_ids=(access_group.id,),
            evidence_ids=(access_group.id,),
        )
        fake_fusion = replace(
            grouping,
            rationale="physical_fusion_candidate",
            semantic_fact_ids=(),
            derived_evidence_ids=(),
            physical_binding_ids=(add_candidate.id, access_candidate.id),
        )
        fake_fusion_bundle = replace(
            grouped,
            physical_overlay=replace(
                bundle.physical_overlay,
                instruction_groups=(
                    *bundle.physical_overlay.instruction_groups,
                    access_group,
                ),
                binding_candidates=(
                    *bundle.physical_overlay.binding_candidates,
                    access_candidate,
                ),
                coverage_state="partial",
            ),
            phase_grouping_evidence=(fake_fusion,),
        )
        self.assertIn(
            "VNEXT_INVALID_PHASE_GROUPING_RELATION",
            {
                item.code
                for item in validate_vnext_bundle(fake_fusion_bundle).diagnostics
            },
        )
        unknown_fusion_candidate = replace(
            add_candidate,
            id="binding-unknown:fused",
            kind="unknown",
            semantic_fact_ids=("action:add", second.id),
        )
        unknown_fusion = replace(
            fake_fusion,
            physical_binding_ids=(unknown_fusion_candidate.id,),
        )
        unknown_fusion_bundle = replace(
            grouped,
            physical_overlay=replace(
                bundle.physical_overlay,
                binding_candidates=(
                    *bundle.physical_overlay.binding_candidates,
                    unknown_fusion_candidate,
                ),
                coverage_state="partial",
            ),
            phase_grouping_evidence=(unknown_fusion,),
        )
        self.assertIn(
            "VNEXT_INVALID_PHASE_GROUPING_RELATION",
            {
                item.code
                for item in validate_vnext_bundle(unknown_fusion_bundle).diagnostics
            },
        )

        padded = DerivedEvidenceRecord(
            "evidence:padded-grouping",
            "fixture-grouping-analyzer",
            "1",
            ("op:add", "axis:i", "region:root"),
            LogicalMultiplicityEvidence((128,), 128, ("op:add",), ("axis:i",), "exact"),
            1.0,
        )
        padded_grouping = replace(
            grouping,
            semantic_fact_ids=(),
            derived_evidence_ids=(padded.id,),
        )
        padded_bundle = replace(
            grouped,
            derived_evidence=(padded,),
            phase_grouping_evidence=(padded_grouping,),
        )
        padded_codes = {
            item.code for item in validate_vnext_bundle(padded_bundle).diagnostics
        }
        self.assertIn("VNEXT_DERIVED_UNUSED_INPUT", padded_codes)
        self.assertIn("VNEXT_INVALID_PHASE_GROUPING_RELATION", padded_codes)
        from tilesight_for_tilelang.vnext_codec import (
            _encode,
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )

        with self.assertRaisesRegex(ValueError, "VNEXT_DERIVED_UNUSED_INPUT"):
            encode_analysis_plan_bundle(padded_bundle)
        with self.assertRaisesRegex(ValueError, "VNEXT_DERIVED_UNUSED_INPUT"):
            decode_analysis_plan_bundle(_encode(padded_bundle))

    def test_loop_carried_dependency_requires_grounded_loop_context(self):
        from tilesight_for_tilelang.vnext_codec import (
            _encode,
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import (
            DependencyDerivationEvidence,
            DerivedEvidenceRecord,
            OccurrenceDisposition,
            ResolvedDependency,
            SemanticLoopFact,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        proof = DerivedEvidenceRecord(
            "evidence:fake-loop",
            "fixture-dependency-analyzer",
            "1",
            ("op:add",),
            DependencyDerivationEvidence(
                ("op:add",), ("op:add",), "loop_carried", 1, "exact"
            ),
            1.0,
        )
        dependency = ResolvedDependency(
            "dependency:fake-loop",
            "phase:add",
            "phase:add",
            "loop_carried",
            (proof.id,),
            1,
        )
        fake_root = replace(bundle.resolved_schedule.execution_regions[0], kind="loop")
        bad = replace(
            bundle,
            derived_evidence=(proof,),
            resolved_schedule=replace(
                bundle.resolved_schedule,
                execution_regions=(fake_root,),
                dependencies=(dependency,),
            ),
        )
        codes = {item.code for item in validate_vnext_bundle(bad).diagnostics}
        self.assertIn("VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION", codes)
        self.assertIn("VNEXT_INVALID_DEPENDENCY_PROOF", codes)
        with self.assertRaisesRegex(
            ValueError, "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION"
        ):
            encode_analysis_plan_bundle(bad)
        with self.assertRaisesRegex(
            ValueError, "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION"
        ):
            decode_analysis_plan_bundle(_encode(bad))

        loop = SemanticLoopFact(
            "loop:i",
            "loop:i",
            _source(),
            ("occ:loop",),
            "region:op",
            "axis:i",
            "pipelined",
            128,
            pipeline_stages=2,
        )
        semantic = replace(
            bundle.semantic,
            regions=(
                bundle.semantic.regions[0],
                replace(
                    bundle.semantic.regions[1],
                    kind="pipelined_loop",
                    loop_axis_id="axis:i",
                ),
            ),
            loops=(loop,),
            census_occurrence_ids=(*bundle.semantic.census_occurrence_ids, "occ:loop"),
            dispositions=(
                *bundle.semantic.dispositions,
                OccurrenceDisposition(
                    "occ:loop", "body.loop", "decoded_region_metadata", (loop.id,)
                ),
            ),
        )
        access_only = ResolvedDependency(
            "dependency:access-only-loop",
            "phase:add",
            "phase:add",
            "loop_carried",
            ("access:x",),
            999,
        )
        grounded_region = replace(
            bundle.resolved_schedule.execution_regions[0], kind="loop"
        )
        access_only_bundle = replace(
            bundle,
            semantic=semantic,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                execution_regions=(grounded_region,),
                dependencies=(access_only,),
            ),
        )
        self.assertIn(
            "VNEXT_INVALID_DEPENDENCY_PROOF",
            {
                item.code
                for item in validate_vnext_bundle(access_only_bundle).diagnostics
            },
        )
        with self.assertRaisesRegex(ValueError, "VNEXT_INVALID_DEPENDENCY_PROOF"):
            encode_analysis_plan_bundle(access_only_bundle)

    def test_lane_mapping_axis_reference_and_shape_are_closed(self):
        from tilesight_for_tilelang.vnext_codec import (
            _encode,
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalLaneMappingEvidence,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        lane = replace(
            bundle.physical_overlay.lane_mappings[0],
            lanes_per_axis=(("axis:missing", 128),),
        )
        bad = replace(
            bundle,
            physical_overlay=replace(bundle.physical_overlay, lane_mappings=(lane,)),
        )
        self.assertIn(
            "VNEXT_DANGLING_RESOLUTION_REFERENCE",
            {item.code for item in validate_vnext_bundle(bad).diagnostics},
        )
        with self.assertRaises(ValueError):
            encode_analysis_plan_bundle(bad)
        with self.assertRaises(ValueError):
            decode_analysis_plan_bundle(_encode(bad))
        with self.assertRaisesRegex(ValueError, "axis ids must be unique"):
            PhysicalLaneMappingEvidence(
                "lane:duplicate",
                "layout:i",
                "thread:cta",
                (("axis:i", 64), ("axis:i", 64)),
                1,
                _source("generated_cuda"),
            )
        with self.assertRaisesRegex(ValueError, "lane counts must be positive"):
            replace(lane, lanes_per_axis=(("axis:i", 0),))

    def test_physical_control_proof_is_directional_and_region_owned(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import (
            DependencyDerivationEvidence,
            DerivedEvidenceRecord,
            PhysicalControlGroup,
            ResolvedDependency,
            ResolvedExecutionRegion,
            ResolvedPhase,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        first = PhysicalControlGroup(
            "physical:control:first",
            "kernel:main",
            "commit",
            ("physical:control:second",),
            _source("generated_cuda"),
        )
        second = PhysicalControlGroup(
            "physical:control:second",
            "kernel:main",
            "wait",
            ("physical:control:first",),
            _source("generated_cuda"),
        )
        target_phase = ResolvedPhase(
            "phase:target",
            "actor:cta",
            (),
            physical_group_ids=(first.id, second.id),
        )
        root = replace(
            bundle.resolved_schedule.execution_regions[0],
            phase_ids=("phase:add", target_phase.id),
        )
        wrong_direction = ResolvedDependency(
            "dependency:wrong-physical-direction",
            "phase:add",
            target_phase.id,
            "program_order",
            (first.id,),
        )
        directional = replace(
            bundle,
            physical_overlay=replace(
                bundle.physical_overlay, control_groups=(first, second)
            ),
            resolved_schedule=replace(
                bundle.resolved_schedule,
                execution_regions=(root,),
                phases=(*bundle.resolved_schedule.phases, target_phase),
                dependencies=(wrong_direction,),
                consumed_physical_group_ids=(
                    "physical:add",
                    first.id,
                    second.id,
                ),
            ),
        )
        self.assertIn(
            "VNEXT_INVALID_DEPENDENCY_PROOF",
            {item.code for item in validate_vnext_bundle(directional).diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "VNEXT_INVALID_DEPENDENCY_PROOF"):
            encode_analysis_plan_bundle(directional)

        loop_control = PhysicalControlGroup(
            "physical:loop-control",
            "kernel:main",
            "loop",
            (),
            _source("generated_cuda"),
        )
        loop_phase = ResolvedPhase(
            "phase:loop-control",
            "actor:cta",
            (),
            physical_group_ids=(loop_control.id,),
        )
        loop_proof = DerivedEvidenceRecord(
            "evidence:sibling-loop",
            "fixture-dependency-analyzer",
            "1",
            ("op:add",),
            DependencyDerivationEvidence(
                ("op:add",), ("op:add",), "loop_carried", 1, "exact"
            ),
            1.0,
        )
        fake_loop_dependency = ResolvedDependency(
            "dependency:sibling-loop",
            "phase:add",
            "phase:add",
            "loop_carried",
            (loop_proof.id,),
            1,
        )
        resolved_root = ResolvedExecutionRegion(
            "resolved:container",
            "kernel",
            None,
            child_ids=("resolved:fake-loop", "resolved:loop-sibling"),
            semantic_region_ids=("region:root",),
        )
        fake_loop = ResolvedExecutionRegion(
            "resolved:fake-loop",
            "loop",
            resolved_root.id,
            semantic_region_ids=("region:op",),
            phase_ids=("phase:add",),
            physical_group_ids=(loop_control.id,),
        )
        loop_sibling = ResolvedExecutionRegion(
            "resolved:loop-sibling",
            "physical_only",
            resolved_root.id,
            phase_ids=(loop_phase.id,),
        )
        sibling = replace(
            bundle,
            derived_evidence=(loop_proof,),
            physical_overlay=replace(
                bundle.physical_overlay, control_groups=(loop_control,)
            ),
            resolved_schedule=replace(
                bundle.resolved_schedule,
                root_execution_region_id=resolved_root.id,
                execution_regions=(resolved_root, fake_loop, loop_sibling),
                phases=(*bundle.resolved_schedule.phases, loop_phase),
                dependencies=(fake_loop_dependency,),
                consumed_physical_group_ids=("physical:add", loop_control.id),
            ),
        )
        self.assertIn(
            "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION",
            {item.code for item in validate_vnext_bundle(sibling).diagnostics},
        )
        with self.assertRaisesRegex(
            ValueError, "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION"
        ):
            encode_analysis_plan_bundle(sibling)

    def test_public_contract_rejects_empty_or_padded_identities(self):
        from tilesight_for_tilelang.vnext_codec import (
            _encode,
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        operation = replace(bundle.semantic.operations[0], stable_id="")
        bad_stable = replace(
            bundle,
            semantic=replace(bundle.semantic, operations=(operation,)),
        )
        self.assertIn(
            "VNEXT_INVALID_IDENTITY",
            {item.code for item in validate_vnext_bundle(bad_stable).diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "VNEXT_INVALID_IDENTITY"):
            encode_analysis_plan_bundle(bad_stable)
        with self.assertRaisesRegex(ValueError, "VNEXT_INVALID_IDENTITY"):
            decode_analysis_plan_bundle(_encode(bad_stable))

        phase = replace(bundle.resolved_schedule.phases[0], id="")
        region = replace(bundle.resolved_schedule.execution_regions[0], phase_ids=("",))
        bad_phase = replace(
            bundle,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                execution_regions=(region,),
                phases=(phase,),
            ),
        )
        self.assertIn(
            "VNEXT_INVALID_IDENTITY",
            {item.code for item in validate_vnext_bundle(bad_phase).diagnostics},
        )
        padded_action = replace(bundle.candidate_actions[0], id=" action:add")
        padded = replace(bundle, candidate_actions=(padded_action,))
        self.assertIn(
            "VNEXT_INVALID_IDENTITY",
            {item.code for item in validate_vnext_bundle(padded).diagnostics},
        )
        lane = replace(bundle.physical_overlay.lane_mappings[0], id="")
        bad_physical = replace(
            bundle,
            physical_overlay=replace(bundle.physical_overlay, lane_mappings=(lane,)),
        )
        self.assertIn(
            "VNEXT_INVALID_IDENTITY",
            {item.code for item in validate_vnext_bundle(bad_physical).diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "VNEXT_INVALID_IDENTITY"):
            encode_analysis_plan_bundle(bad_physical)

    def test_strict_codec_rejects_nonfinite_json_numbers(self):
        from tilesight_for_tilelang.models import Diagnostic
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )

        for value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(TypeError, "JSON-like|strict JSON floats"):
                Diagnostic("AUDIT", "info", "nonfinite", details={"x": value})
        payload = encode_analysis_plan_bundle(_valid_bundle())
        payload["physical_overlay"]["launches"][0]["dynamic_smem_bytes"] = float("nan")
        with self.assertRaisesRegex(ValueError, "floats must be finite"):
            decode_analysis_plan_bundle(payload)
        json.dumps(encode_analysis_plan_bundle(_valid_bundle()), allow_nan=False)

    def test_vnext_literals_reject_primitive_subclasses_and_mixin_enums(self):
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )

        bundle = _valid_bundle()
        expression = bundle.semantic.expressions[0]

        class IntegerEnum(IntEnum):
            VALUE = 1

        class StringEnum(str, Enum):
            VALUE = "value"

        class IntegerSubclass(int):
            pass

        class StringSubclass(str):
            pass

        class FloatSubclass(float):
            pass

        for value in (
            IntegerEnum.VALUE,
            StringEnum.VALUE,
            IntegerSubclass(1),
            StringSubclass("value"),
            FloatSubclass(1.0),
        ):
            with (
                self.subTest(value_type=type(value).__name__),
                self.assertRaisesRegex(TypeError, "exact JSON primitive"),
            ):
                replace(expression, literal=value)

        class StringKey(str):
            pass

        encoded = encode_analysis_plan_bundle(bundle)
        type_name = encoded.pop("$type")
        encoded[StringKey("$type")] = type_name
        with self.assertRaisesRegex(TypeError, "keys must be exact strings"):
            decode_analysis_plan_bundle(encoded)

    def test_unknown_physical_candidate_cannot_be_accepted(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        candidate = replace(
            bundle.physical_overlay.binding_candidates[1], kind="unknown"
        )
        bad = replace(
            bundle,
            physical_overlay=replace(
                bundle.physical_overlay,
                binding_candidates=(
                    bundle.physical_overlay.binding_candidates[0],
                    candidate,
                ),
            ),
        )
        self.assertIn(
            "VNEXT_ACCEPTED_BINDING_FROM_UNKNOWN_CANDIDATE",
            {item.code for item in validate_vnext_bundle(bad).diagnostics},
        )
        zero_binding = replace(bundle.resolved_schedule.bindings[1], confidence=0.0)
        zero = replace(
            bundle,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                bindings=(bundle.resolved_schedule.bindings[0], zero_binding),
            ),
        )
        self.assertIn(
            "VNEXT_NONPOSITIVE_ACCEPTED_BINDING_CONFIDENCE",
            {item.code for item in validate_vnext_bundle(zero).diagnostics},
        )
        with self.assertRaisesRegex(
            ValueError, "VNEXT_NONPOSITIVE_ACCEPTED_BINDING_CONFIDENCE"
        ):
            encode_analysis_plan_bundle(zero)

    def test_resolved_state_carry_and_pipeline_buffer_require_typed_proof(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import (
            ResolvedCarry,
            ResolvedExecutionRegion,
            ResolvedPipelineBuffer,
            ResolvedState,
            validate_vnext_bundle,
        )

        with self.assertRaisesRegex(ValueError, "resolved state requires"):
            ResolvedState("state:empty", "resolved:root", (), (), ())
        with self.assertRaisesRegex(ValueError, "resolved carry requires"):
            ResolvedCarry("carry:empty", "state:empty", "phase:add", "phase:add", 1, ())
        with self.assertRaisesRegex(ValueError, "pipeline buffer requires"):
            ResolvedPipelineBuffer("pipeline:empty", (), (), (), None, ())

        bundle = _valid_bundle()
        state = ResolvedState(
            "state:ghost",
            "resolved:root",
            ("phase:add",),
            ("op:add",),
            ("op:add",),
        )
        carry = ResolvedCarry(
            "carry:ghost",
            state.id,
            "phase:add",
            "phase:add",
            777,
            ("op:add",),
        )
        pipeline = ResolvedPipelineBuffer(
            "pipeline:ghost",
            ("buffer:x",),
            ("phase:add",),
            ("phase:add",),
            2,
            ("access:x",),
        )
        bad = replace(
            bundle,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                states=(state,),
                carries=(carry,),
                pipeline_buffers=(pipeline,),
            ),
        )
        codes = {item.code for item in validate_vnext_bundle(bad).diagnostics}
        self.assertIn("VNEXT_INVALID_STATE_PROOF", codes)
        self.assertIn("VNEXT_INVALID_CARRY_PROOF", codes)
        self.assertIn("VNEXT_INVALID_PIPELINE_BUFFER_PROOF", codes)
        with self.assertRaisesRegex(ValueError, "VNEXT_INVALID_CARRY_PROOF"):
            encode_analysis_plan_bundle(bad)

        from tilesight_for_tilelang.vnext_schema import ResolvedDependency

        borrowed_dependency = ResolvedDependency(
            "dependency:borrowed",
            "phase:add",
            "phase:add",
            "loop_carried",
            ("op:add",),
            1,
        )
        borrowed_carry = replace(
            carry,
            iteration_distance=1,
            evidence_ids=(borrowed_dependency.id,),
        )
        borrowed = replace(
            bundle,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                states=(state,),
                dependencies=(borrowed_dependency,),
                carries=(borrowed_carry,),
            ),
        )
        self.assertIn(
            "VNEXT_INVALID_CARRY_PROOF",
            {item.code for item in validate_vnext_bundle(borrowed).diagnostics},
        )

        from tilesight_for_tilelang.vnext_schema import SemanticStateCarryFact

        with self.assertRaisesRegex(ValueError, "write and read endpoints"):
            SemanticStateCarryFact(
                "semantic-carry:read-only",
                "semantic-carry:read-only",
                _source(),
                ("occ:op",),
                "loop:read-only",
                ("access:x",),
                "buffer:x",
                (),
                ("access:x",),
            )

        sibling_region = ResolvedExecutionRegion(
            "resolved:empty-sibling", "physical_only", "resolved:root"
        )
        sibling_root = replace(
            bundle.resolved_schedule.execution_regions[0],
            child_ids=(sibling_region.id,),
        )
        sibling_state = replace(state, region_id=sibling_region.id)
        sibling_bundle = replace(
            bundle,
            resolved_schedule=replace(
                bundle.resolved_schedule,
                execution_regions=(sibling_root, sibling_region),
                states=(sibling_state,),
            ),
        )
        self.assertIn(
            "VNEXT_STATE_REGION_PHASE_MISMATCH",
            {item.code for item in validate_vnext_bundle(sibling_bundle).diagnostics},
        )

        from tilesight_for_tilelang.vnext_schema import (
            PhysicalInstructionGroup,
            ResolvedPhase,
        )

        ghost_group = PhysicalInstructionGroup(
            "physical:ghost",
            "kernel:main",
            "cuda_core",
            ("ghost",),
            _source("generated_cuda"),
        )
        ghost_phase = ResolvedPhase(
            "phase:ghost",
            "actor:cta",
            (),
            physical_group_ids=(ghost_group.id,),
        )
        read_write_access = replace(
            bundle.semantic.accesses[0], access_kind="read_write"
        )
        ghost_pipeline = replace(
            pipeline,
            producer_phase_ids=("phase:add", ghost_phase.id),
            consumer_phase_ids=("phase:add", ghost_phase.id),
        )
        ghost_root = replace(
            bundle.resolved_schedule.execution_regions[0],
            phase_ids=("phase:add", ghost_phase.id),
        )
        ghost_bundle = replace(
            bundle,
            semantic=replace(bundle.semantic, accesses=(read_write_access,)),
            physical_overlay=replace(
                bundle.physical_overlay,
                instruction_groups=(
                    *bundle.physical_overlay.instruction_groups,
                    ghost_group,
                ),
            ),
            resolved_schedule=replace(
                bundle.resolved_schedule,
                execution_regions=(ghost_root,),
                phases=(*bundle.resolved_schedule.phases, ghost_phase),
                pipeline_buffers=(ghost_pipeline,),
                consumed_physical_group_ids=("physical:add", ghost_group.id),
            ),
        )
        self.assertIn(
            "VNEXT_INVALID_PIPELINE_BUFFER_PROOF",
            {item.code for item in validate_vnext_bundle(ghost_bundle).diagnostics},
        )

    def test_realized_trace_requires_observations_and_coverage(self):
        from tilesight_for_tilelang.vnext_schema import (
            RealizedExecutionTrace,
            validate_vnext_bundle,
        )

        with self.assertRaisesRegex(ValueError, "requires observations"):
            RealizedExecutionTrace("realized", (), _source("runtime_trace"))
        bundle = _valid_bundle()
        trace = RealizedExecutionTrace(
            "realized",
            (("phase:add", 0.0),),
            _source("runtime_trace"),
            "complete",
        )
        self.assertTrue(
            validate_vnext_bundle(replace(bundle, realized_trace=trace)).valid
        )


class CalibrationProjectorContractTest(unittest.TestCase):
    def _registry(
        self,
        source_schema="1.1",
        target_schema="1.2",
        source_features=("dependency_depth", "operand_mode"),
        target_features=("dependency_depth", "operand_mode"),
    ):
        from tilesight_for_tilelang.calibration_registry import (
            WorkloadKeySchemaContract,
            WorkloadKeySchemaRegistry,
        )

        contracts = [WorkloadKeySchemaContract(source_schema, source_features)]
        if target_schema != source_schema:
            contracts.append(WorkloadKeySchemaContract(target_schema, target_features))
        elif target_features != source_features:
            raise ValueError("one schema id cannot have two feature contracts")
        return WorkloadKeySchemaRegistry("phase0-fixture", "1", tuple(contracts))

    def _spec(self, schema_registry=None, **changes):
        from tilesight_for_tilelang.calibration_registry import (
            CompatibilityProjectorSpec,
            ProjectionAssumption,
        )

        registry = schema_registry or self._registry()
        values = {
            "projector_id": "wgmma-chain-1.1-to-1.2",
            "schema_registry_id": registry.registry_id,
            "schema_registry_version": registry.registry_version,
            "schema_registry_digest": registry.registry_digest,
            "source_schema": "1.1",
            "target_schema": "1.2",
            "required_features": ("dependency_depth", "operand_mode"),
            "assumptions": (
                ProjectionAssumption(
                    "dependency_is_preserved", "feature_equal", "dependency_depth"
                ),
            ),
            "confidence_inputs": ("affine_proof", "dependency_proof"),
            "minimum_confidence": 0.8,
            "deprecated_after": "2027-01-01",
        }
        values.update(changes)
        return CompatibilityProjectorSpec(**values)

    def _validate(self, spec=None, schema_registry=None, **changes):
        from tilesight_for_tilelang.calibration_registry import (
            validate_compatibility_projection,
        )

        registry = schema_registry or self._registry()
        values = {
            "schema_registry": registry,
            "actual_features": {"dependency_depth": 4, "operand_mode": "ss"},
            "projected_features": {"dependency_depth": 4, "operand_mode": "ss"},
            "confidence_evidence": {"affine_proof": 0.9, "dependency_proof": 0.95},
            "as_of": date(2026, 8, 27),
        }
        values.update(changes)
        return validate_compatibility_projection(spec or self._spec(registry), **values)

    def test_compatible_projection_can_be_exact(self):
        self.assertEqual(self._validate().status, "exact_compatible")

    def test_major_mismatch_and_feature_mismatch_are_rejected(self):
        registry = self._registry(target_schema="2.0")
        major = self._validate(
            self._spec(registry, target_schema="2.0"),
            schema_registry=registry,
        )
        feature = self._validate(
            projected_features={"dependency_depth": 8, "operand_mode": "ss"}
        )
        self.assertEqual(
            (major.status, major.reason), ("rejected", "schema_major_version_mismatch")
        )
        self.assertEqual(
            (feature.status, feature.reason),
            ("rejected", "workload_feature_mismatch:dependency_depth"),
        )

    def test_low_confidence_is_capacity_not_exact(self):
        decision = self._validate(
            confidence_evidence={"affine_proof": 0.79, "dependency_proof": 0.95}
        )
        self.assertEqual(decision.status, "capacity_bound")
        self.assertEqual(decision.reason, "projection_confidence_too_low")

    def test_expired_projector_is_rejected(self):
        decision = self._validate(as_of=date(2027, 1, 2))
        self.assertEqual(
            (decision.status, decision.reason), ("rejected", "projector_deprecated")
        )

    def test_unvalidated_feature_and_failed_assumption_are_rejected(self):
        from tilesight_for_tilelang.calibration_registry import ProjectionAssumption

        registry = self._registry(
            target_features=("dependency_depth", "operand_mode", "transport")
        )
        unvalidated = self._validate(
            self._spec(registry),
            schema_registry=registry,
            actual_features={
                "dependency_depth": 4,
                "operand_mode": "ss",
                "transport": "tma",
            },
            projected_features={
                "dependency_depth": 4,
                "operand_mode": "ss",
                "transport": "vector_ldst",
            },
        )
        self.assertEqual(unvalidated.status, "rejected")
        self.assertTrue(
            unvalidated.reason.startswith("unvalidated_discriminating_features")
        )

        spec = self._spec(
            assumptions=(
                ProjectionAssumption(
                    "must_be_depth_8", "actual_equals", "dependency_depth", 8
                ),
            )
        )
        assumption = self._validate(spec)
        self.assertEqual(
            (assumption.status, assumption.reason),
            ("rejected", "projection_assumption_failed:must_be_depth_8"),
        )

    def test_component_family_schema_identity_is_parsed(self):
        schema = "wgmma_chain/v1"
        registry = self._registry(source_schema=schema, target_schema=schema)
        decision = self._validate(
            self._spec(registry, source_schema=schema, target_schema=schema),
            schema_registry=registry,
        )
        self.assertEqual(decision.status, "exact_compatible")

    def test_projector_is_bound_to_one_authoritative_feature_registry(self):
        from tilesight_for_tilelang.calibration_registry import (
            WorkloadKeySchemaContract,
            WorkloadKeySchemaRegistry,
        )

        canonical = self._registry()
        narrowed = self._registry(
            source_features=("dependency_depth",),
            target_features=("dependency_depth",),
        )
        decision = self._validate(
            self._spec(canonical),
            schema_registry=narrowed,
            actual_features={"dependency_depth": 4},
            projected_features={"dependency_depth": 4},
        )
        self.assertEqual(
            (decision.status, decision.reason),
            ("rejected", "schema_registry_binding_mismatch"),
        )
        mutable_contracts = [WorkloadKeySchemaContract("immutable/v1", ("shape",))]
        frozen = WorkloadKeySchemaRegistry(
            "immutable-fixture",
            "1",
            mutable_contracts,  # type: ignore[arg-type]
        )
        mutable_contracts.clear()
        self.assertEqual(len(frozen.contracts), 1)

    def test_unknown_assumption_kind_is_rejected_at_construction(self):
        from tilesight_for_tilelang.calibration_registry import ProjectionAssumption

        with self.assertRaises(ValueError):
            ProjectionAssumption(  # type: ignore[arg-type]
                "invalid", "silently_else", "dependency_depth"
            )


class OrderPolicyContractTest(unittest.TestCase):
    def test_compiled_fixed_and_runtime_realized_require_distinct_evidence(self):
        from tilesight_for_tilelang.vnext_schema import (
            CompiledScheduleConstraints,
            RealizedExecutionTrace,
        )

        compiled = CompiledScheduleConstraints(
            "constraint:order",
            "fixed",
            ("phase:a", "phase:b"),
            sources=(_source("generated_cuda"),),
        )
        self.assertEqual(compiled.order_policy, "fixed")
        trace = RealizedExecutionTrace(
            "realized",
            (("phase:a", 0.0),),
            _source("runtime_trace"),
        )
        self.assertEqual(trace.source.kind, "runtime_trace")
        with self.assertRaises(ValueError):
            RealizedExecutionTrace(
                "realized", (("phase:a", 0.0),), _source("generated_cuda")
            )
        with self.assertRaises(ValueError):
            CompiledScheduleConstraints(
                "constraint:bad-policy",
                "realized",  # type: ignore[arg-type]
                ("phase:a",),
                sources=(_source("generated_cuda"),),
            )
        with self.assertRaises(ValueError):
            CompiledScheduleConstraints(
                "constraint:bad-source",
                "fixed",
                ("phase:a",),
                sources=(_source("runtime_trace"),),
            )
        with self.assertRaises(ValueError):
            RealizedExecutionTrace(
                "fixed",  # type: ignore[arg-type]
                (("phase:a", 0.0),),
                _source("runtime_trace"),
            )


class Phase2Review13RegressionTest(unittest.TestCase):
    def test_occupancy_requires_matching_runtime_checkpoint_owner(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        forged = replace(overlay.occupancy[0], source=_source("generated_cuda"))
        report = validate_vnext_bundle(
            replace(bundle, physical_overlay=replace(overlay, occupancy=(forged,)))
        )
        self.assertIn(
            "VNEXT_OCCUPANCY_RUNTIME_OWNER_INVALID",
            {item.code for item in report.diagnostics},
        )
        without_runtime = replace(
            overlay,
            checkpoints=tuple(
                item
                for item in overlay.checkpoints
                if item.source.kind != "runtime_query"
            ),
        )
        report = validate_vnext_bundle(
            replace(bundle, physical_overlay=without_runtime)
        )
        self.assertIn(
            "VNEXT_OCCUPANCY_RUNTIME_OWNER_INVALID",
            {item.code for item in report.diagnostics},
        )

    def test_complete_overlay_requires_every_candidate_actor_and_leaf_thread_group(
        self,
    ):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalThreadGroup,
            physical_overlay_completeness_gaps,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        second = PhysicalThreadGroup(
            "thread:consumer-2",
            "kernel:main",
            "consumer_warpgroup",
            ((128, 255),),
            _source("generated_cuda"),
        )
        action = replace(
            bundle.candidate_actions[0],
            candidate_actor_ids=("region:root", "region:op"),
        )
        forged = replace(overlay, thread_groups=(*overlay.thread_groups, second))
        candidate = replace(
            bundle,
            candidate_actions=(action,),
            physical_overlay=forged,
        )
        gaps = set(physical_overlay_completeness_gaps(candidate))
        self.assertIn("actor_binding", gaps)
        self.assertIn("thread_group_actor_binding", gaps)
        self.assertIn(
            "VNEXT_FALSE_COMPLETE_PHYSICAL_COVERAGE",
            {item.code for item in validate_vnext_bundle(candidate).diagnostics},
        )

    def test_composed_identity_requires_exact_distinct_checkpoint_owners(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        kernel = overlay.compiled_kernels[0]
        binary_children = {
            field: {
                "checkpoint_id": "checkpoint:binary",
                "identity": "fixture-binary",
                "kind": "binary_metadata",
                "source_ref": "binary_metadata:fixture-binary",
                "extractor_id": "phase0_fixture",
                "extractor_version": "1",
            }
            for field in ("binary_identity", "compiled_artifact_identity")
        }
        forged_source = FactSource(
            "composed_physical",
            "test.identity_composer",
            checkpoint="composed_physical",
            confidence="exact",
            details={"field_sources": binary_children},
            source_ref="composed_physical:forged",
            extractor_version="1",
        )
        forged_kernel = replace(
            kernel,
            source_identity=None,
            source=forged_source,
        )
        candidate = replace(
            bundle,
            physical_overlay=replace(overlay, compiled_kernels=(forged_kernel,)),
        )
        codes = {item.code for item in validate_vnext_bundle(candidate).diagnostics}
        self.assertIn("VNEXT_COMPILED_KERNEL_COMPOSED_PROVENANCE_INCOMPLETE", codes)
        with self.assertRaisesRegex(ValueError, "COMPOSED"):
            encode_analysis_plan_bundle(candidate)

        fields = {
            name: dict(value)
            for name, value in kernel.source.details["field_sources"].items()
        }
        fields["source_identity"]["checkpoint_id"] = "checkpoint:runtime"
        unrelated = replace(
            kernel,
            source=replace(kernel.source, details={"field_sources": fields}),
        )
        codes = {
            item.code
            for item in validate_vnext_bundle(
                replace(
                    bundle,
                    physical_overlay=replace(overlay, compiled_kernels=(unrelated,)),
                )
            ).diagnostics
        }
        self.assertIn("VNEXT_COMPILED_KERNEL_COMPOSED_OWNER_MISMATCH", codes)

    @covers_catalog_rules(
        test_id="TEST.PHY.BINDING.001",
        rule_ids=("PHY.BINDING.JOINT_EVIDENCE.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_transport_and_reduction_require_joint_semantic_physical_proof(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalReductionEvidence,
            PhysicalTransportEvidence,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        copy_operation = replace(bundle.semantic.operations[0], kind="copy")
        transport = PhysicalTransportEvidence(
            "transport:forged",
            (copy_operation.id, "access:x"),
            ("physical:add",),
            "tma",
            "global_to_shared",
            "tma.load",
            _source("generated_cuda", occurrences=1),
        )
        copy_bundle = replace(
            bundle,
            semantic=replace(bundle.semantic, operations=(copy_operation,)),
            physical_overlay=replace(overlay, transports=(transport,)),
        )
        self.assertIn(
            "VNEXT_PHYSICAL_TRANSPORT_EVIDENCE_INVALID",
            {item.code for item in validate_vnext_bundle(copy_bundle).diagnostics},
        )

        reduction_operation = replace(bundle.semantic.operations[0], kind="reduction")
        reduction = PhysicalReductionEvidence(
            "reduction:forged",
            reduction_operation.id,
            ("physical:add",),
            "cta_allreduce",
            ("thread:cta",),
            _source("generated_cuda", occurrences=1),
        )
        reduction_bundle = replace(
            bundle,
            semantic=replace(bundle.semantic, operations=(reduction_operation,)),
            physical_overlay=replace(overlay, reductions=(reduction,)),
        )
        self.assertIn(
            "VNEXT_PHYSICAL_REDUCTION_EVIDENCE_INVALID",
            {item.code for item in validate_vnext_bundle(reduction_bundle).diagnostics},
        )

    @covers_catalog_rules(
        test_id="TEST.PHY.PROVENANCE.001",
        rule_ids=("PHY.PROVENANCE.OCCURRENCE_PARTITION.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_occurrence_coverage_ledger_is_a_checked_partition(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        coverage = replace(
            overlay.occurrence_coverages[0],
            observed_executable_occurrences=2,
        )
        report = validate_vnext_bundle(
            replace(
                bundle,
                physical_overlay=replace(overlay, occurrence_coverages=(coverage,)),
            )
        )
        self.assertIn(
            "VNEXT_PHYSICAL_OCCURRENCE_COVERAGE_INVALID",
            {item.code for item in report.diagnostics},
        )


class Phase2Review14RegressionTest(unittest.TestCase):
    def test_occurrence_signature_is_derived_from_typed_group_fields(self):
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        forged_group = replace(overlay.instruction_groups[0], kind="tensor_core")
        candidate = replace(
            bundle,
            physical_overlay=replace(overlay, instruction_groups=(forged_group,)),
        )
        diagnostics = validate_vnext_bundle(candidate).diagnostics
        self.assertIn(
            "occurrence_coverage_signature_partition",
            {item.details.get("gap") for item in diagnostics},
        )

    def test_partial_child_range_does_not_discharge_parent_actor_obligation(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalThreadGroup,
            physical_overlay_completeness_gaps,
        )

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        child = PhysicalThreadGroup(
            "thread:warp0",
            "kernel:main",
            "warp",
            ((0, 31),),
            _source("generated_cuda"),
        )
        actor_binding = replace(
            overlay.binding_candidates[0],
            physical_group_ids=(child.id,),
            evidence_ids=(child.id,),
        )
        candidate = replace(
            bundle,
            physical_overlay=replace(
                overlay,
                thread_groups=(*overlay.thread_groups, child),
                binding_candidates=(
                    actor_binding,
                    *overlay.binding_candidates[1:],
                ),
            ),
        )
        self.assertIn(
            "thread_group_actor_binding",
            physical_overlay_completeness_gaps(candidate),
        )

    def test_transport_requires_exactly_one_read_and_one_write(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalInstructionGroup,
            PhysicalTransportEvidence,
            _transport_contract_gaps,
        )

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        read = bundle.semantic.accesses[0]
        second_read = replace(read, id="access:y", stable_id="access:y")
        write = replace(
            read,
            id="access:z",
            stable_id="access:z",
            access_kind="write",
        )
        operation = replace(
            bundle.semantic.operations[0],
            kind="copy",
            access_ids=(read.id, second_read.id, write.id),
        )
        group = PhysicalInstructionGroup(
            "physical:tma",
            "kernel:main",
            "tma",
            ("tma.load",),
            _source("generated_cuda", occurrences=1),
        )
        transport = PhysicalTransportEvidence(
            "transport:tma",
            (operation.id, read.id, second_read.id, write.id),
            (group.id,),
            "tma",
            "global_to_shared",
            "tma.load",
            _source("generated_cuda"),
        )
        candidate = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                accesses=(read, second_read, write),
                operations=(operation,),
            ),
            physical_overlay=replace(
                overlay, instruction_groups=(group,), transports=(transport,)
            ),
        )
        self.assertIn(
            "transport_access_cardinality", _transport_contract_gaps(candidate)
        )

    def test_transport_rejects_multiple_physical_groups_until_typed_mapping_exists(
        self,
    ):
        from tilesight_for_tilelang.vnext_schema import PhysicalTransportEvidence

        with self.assertRaisesRegex(ValueError, "exactly one instruction group"):
            PhysicalTransportEvidence(
                "transport:multi",
                ("op:copy", "access:read", "access:write"),
                ("physical:load0", "physical:load1"),
                "tma",
                "global_to_shared",
                "tma.load",
                _source("generated_cuda"),
            )

    def test_cta_reduction_participants_are_an_exact_disjoint_union(self):
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalReductionEvidence,
            PhysicalThreadGroup,
            _reduction_contract_gaps,
        )

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        operation = replace(bundle.semantic.operations[0], kind="reduction")
        group = replace(
            overlay.instruction_groups[0],
            instruction_fingerprints=(
                "allreduce.sum.width128.offset0.participants128",
            ),
        )
        extra = PhysicalThreadGroup(
            "thread:extra",
            "kernel:main",
            "warpgroup",
            ((128, 255),),
            _source("generated_cuda"),
        )
        reduction = PhysicalReductionEvidence(
            "reduction:sum",
            operation.id,
            (group.id,),
            "cta_allreduce",
            (overlay.thread_groups[0].id, extra.id),
            _source("generated_cuda"),
        )
        candidate = replace(
            bundle,
            semantic=replace(bundle.semantic, operations=(operation,)),
            physical_overlay=replace(
                overlay,
                instruction_groups=(group,),
                thread_groups=(*overlay.thread_groups, extra),
                reductions=(reduction,),
            ),
        )
        self.assertIn(
            "reduction_participant_range", _reduction_contract_gaps(candidate)
        )

    def test_occupancy_requires_a_positive_exact_integer(self):
        from tilesight_for_tilelang.vnext_schema import PhysicalOccupancyEvidence

        for value in (-1, 0, True):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "positive exact integer"),
            ):
                PhysicalOccupancyEvidence(
                    "occupancy:invalid",
                    "kernel:main",
                    value,
                    ("blocks",),
                    _source("runtime_query"),
                )

    def test_composed_identity_source_ref_and_owner_roles_are_canonical(self):
        from tilesight_for_tilelang.contracts import content_digest
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        kernel = overlay.compiled_kernels[0]
        bad_ref = replace(kernel, source=replace(kernel.source, source_ref="forged"))
        diagnostics = validate_vnext_bundle(
            replace(
                bundle,
                physical_overlay=replace(overlay, compiled_kernels=(bad_ref,)),
            )
        ).diagnostics
        self.assertIn(
            "VNEXT_COMPILED_KERNEL_COMPOSED_SOURCE_REF_MISMATCH",
            {item.code for item in diagnostics},
        )

        fields = {
            name: dict(value)
            for name, value in kernel.source.details["field_sources"].items()
        }
        fields["compiled_artifact_identity"] = {
            **fields["compiled_artifact_identity"],
            "checkpoint_id": "checkpoint:runtime",
            "kind": "runtime_query",
            "source_ref": "runtime_query:fixture-kernel",
        }
        bad_roles = replace(
            kernel,
            source=replace(
                kernel.source,
                details={"field_sources": fields},
                source_ref=f"composed_physical:{content_digest(fields)}",
            ),
        )
        diagnostics = validate_vnext_bundle(
            replace(
                bundle,
                physical_overlay=replace(overlay, compiled_kernels=(bad_roles,)),
            )
        ).diagnostics
        self.assertIn(
            "VNEXT_COMPILED_KERNEL_COMPOSED_ROLE_MISMATCH",
            {item.code for item in diagnostics},
        )


class Phase2Review15RegressionTest(unittest.TestCase):
    def test_checkpoint_nested_metadata_cannot_grant_a_secondary_owner(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        checkpoint = overlay.checkpoints[0]
        evil = FactSource(
            "generated_cuda",
            "evil.secondary",
            confidence="exact",
            details={"source_occurrences": 1},
            source_ref="generated_cuda:evil-secondary",
            extractor_version="9",
        )
        checkpoint_source = replace(
            checkpoint.source,
            details={
                "field_sources": {
                    "forged": {
                        "kind": evil.kind,
                        "source_ref": evil.source_ref,
                        "extractor_id": evil.extractor_id,
                        "extractor_version": evil.extractor_version,
                    }
                }
            },
        )
        candidate = replace(
            bundle,
            physical_overlay=replace(
                overlay,
                checkpoints=(
                    replace(checkpoint, source=checkpoint_source),
                    *overlay.checkpoints[1:],
                ),
                instruction_groups=(
                    replace(overlay.instruction_groups[0], source=evil),
                ),
            ),
        )
        diagnostics = validate_vnext_bundle(candidate).diagnostics
        self.assertIn(
            "VNEXT_PHYSICAL_EVIDENCE_OWNER_MISSING",
            {item.code for item in diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "OWNER_MISSING"):
            encode_analysis_plan_bundle(candidate)

    def test_occurrence_totals_and_group_counts_require_exact_integers(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalOccurrenceCoverage,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        coverage = bundle.physical_overlay.occurrence_coverages[0]
        for value in (False, 0.0):
            with (
                self.subTest(total=value),
                self.assertRaisesRegex(ValueError, "exact non-negative integer"),
            ):
                PhysicalOccurrenceCoverage(
                    coverage.id,
                    coverage.checkpoint_id,
                    coverage.census_digest,
                    value,
                    coverage.observed_signature_counts,
                    coverage.evidence_occurrence_counts,
                    coverage.source,
                )

        overlay = bundle.physical_overlay
        group = replace(
            overlay.instruction_groups[0],
            source=_source("generated_cuda", occurrences=True),
        )
        candidate = replace(
            bundle,
            physical_overlay=replace(overlay, instruction_groups=(group,)),
        )
        diagnostics = validate_vnext_bundle(candidate).diagnostics
        self.assertIn(
            "occurrence_coverage_count",
            {item.details.get("gap") for item in diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "OCCURRENCE_COVERAGE_INVALID"):
            encode_analysis_plan_bundle(candidate)


class Phase2Review16RegressionTest(unittest.TestCase):
    def test_all_composed_physical_sources_are_content_addressed(self):
        from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _valid_bundle()
        overlay = bundle.physical_overlay
        forged_source = replace(
            _compiled_identity_source(),
            source_ref="composed_physical:forged",
        )
        candidate = replace(
            bundle,
            physical_overlay=replace(
                overlay,
                launches=(replace(overlay.launches[0], source=forged_source),),
            ),
        )
        diagnostics = validate_vnext_bundle(candidate).diagnostics
        self.assertIn(
            "VNEXT_COMPOSED_PHYSICAL_SOURCE_INVALID",
            {item.code for item in diagnostics},
        )
        with self.assertRaisesRegex(ValueError, "COMPOSED_PHYSICAL_SOURCE_INVALID"):
            encode_analysis_plan_bundle(candidate)

    def test_compiled_constraint_sources_require_a_direct_checkpoint_owner(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.vnext_schema import (
            CompiledScheduleConstraints,
            validate_vnext_bundle,
        )

        bundle = _valid_bundle()
        source = FactSource(
            "generated_cuda",
            "evil.secondary",
            confidence="exact",
            details={},
            source_ref="generated_cuda:evil-secondary",
            extractor_version="9",
        )
        constraints = CompiledScheduleConstraints(
            "constraint:forged",
            "best_effort",
            best_effort_input_ids=(bundle.candidate_actions[0].id,),
            sources=(source,),
        )
        diagnostics = validate_vnext_bundle(
            replace(bundle, compiled_constraints=constraints)
        ).diagnostics
        self.assertIn(
            "VNEXT_COMPILED_CONSTRAINT_SOURCE_OWNER_MISSING",
            {item.code for item in diagnostics},
        )


class Phase0FixtureManifestTest(unittest.TestCase):
    def test_manifest_paths_and_digests_are_immutable(self):
        from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        manifest_path = (
            REPO_ROOT / "tests" / "fixtures" / "vnext-phase0" / "manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "1.35")
        case_ids = {case["case_id"] for case in manifest["cases"]}
        self.assertTrue(
            {
                "gemm-semantic-tir",
                "gemm-census",
                "gemm-current-plan",
                "vnext-valid-minimal",
                "vnext-invalid-purity",
                "vnext-invalid-topology",
                "vnext-invalid-layer-separation",
                "vnext-invalid-dropped-action",
                "vnext-invalid-identity",
                "vnext-invalid-lane-axis",
                "vnext-invalid-loop-context",
                "vnext-invalid-padded-grouping",
                "vnext-invalid-legacy-schema-1.22",
                "vnext-invalid-previous-schema-1.23",
                "vnext-invalid-immediate-previous-schema-1.24",
                "vnext-invalid-immediate-previous-schema-1.25",
                "vnext-invalid-immediate-previous-schema-1.26",
                "vnext-invalid-immediate-previous-schema-1.27",
                "vnext-invalid-immediate-previous-schema-1.28",
                "vnext-invalid-immediate-previous-schema-1.29",
                "vnext-invalid-immediate-previous-schema-1.30",
                "vnext-invalid-immediate-previous-schema-1.31",
                "vnext-invalid-immediate-previous-schema-1.32",
                "vnext-invalid-immediate-previous-schema-1.33",
                "vnext-invalid-immediate-previous-schema-1.34",
            }.issubset(case_ids)
        )
        for case in manifest["cases"]:
            path = REPO_ROOT / case["path"]
            self.assertTrue(path.is_file(), case)
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), case["sha256"])

        generated = REPO_ROOT / "tests" / "fixtures" / "vnext-phase0" / "generated"
        valid = json.loads((generated / "vnext-valid-minimal.json").read_text())
        invalid = json.loads(
            (generated / "vnext-invalid-dropped-action.json").read_text()
        )
        self.assertEqual(len(valid["candidate_actions"]), 1)
        self.assertEqual(invalid["candidate_actions"], [])
        self.assertIn("facts_digest", valid)

        decoded = decode_analysis_plan_bundle(valid)
        self.assertTrue(validate_vnext_bundle(decoded).valid)
        previous = json.loads(
            (generated / "vnext-invalid-previous-schema-1.23.json").read_text()
        )
        with self.assertRaisesRegex(ValueError, "SCHEMA_MISMATCH"):
            decode_analysis_plan_bundle(previous)
        immediate_previous = json.loads(
            (
                generated / "vnext-invalid-immediate-previous-schema-1.33.json"
            ).read_text()
        )
        with self.assertRaisesRegex(ValueError, "SCHEMA_MISMATCH"):
            decode_analysis_plan_bundle(immediate_previous)
        tampered = json.loads(json.dumps(valid))
        tampered["candidate_actions"][0]["requested_completion_semantics"] = "issue"
        with self.assertRaisesRegex(ValueError, "facts_digest"):
            decode_analysis_plan_bundle(tampered)
        expected_codes = {
            "vnext-invalid-purity.json": "VNEXT_DERIVED_FACT_IN_SEMANTIC_TREE",
            "vnext-invalid-topology.json": "VNEXT_RESOLVED_REGION_PHASE_COVERAGE",
            "vnext-invalid-layer-separation.json": "VNEXT_LANE_UNKNOWN_LAYOUT",
            "vnext-invalid-dropped-action.json": "VNEXT_SEMANTIC_FACT_WITHOUT_ACTION",
            "vnext-invalid-identity.json": "VNEXT_INVALID_IDENTITY",
            "vnext-invalid-lane-axis.json": "VNEXT_DANGLING_RESOLUTION_REFERENCE",
            "vnext-invalid-loop-context.json": "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION",
            "vnext-invalid-padded-grouping.json": "VNEXT_DERIVED_UNUSED_INPUT",
            "vnext-invalid-legacy-schema-1.22.json": "VNEXT_SEMANTIC_SCHEMA_MISMATCH",
        }
        for name, expected_code in expected_codes.items():
            payload = json.loads((generated / name).read_text())
            with self.assertRaisesRegex(ValueError, expected_code):
                decode_analysis_plan_bundle(payload)
            decoded_invalid = decode_analysis_plan_bundle(payload, validate=False)
            self.assertIn(
                expected_code,
                {
                    item.code
                    for item in validate_vnext_bundle(decoded_invalid).diagnostics
                },
            )


if __name__ == "__main__":
    unittest.main()
