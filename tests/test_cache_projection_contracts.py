from __future__ import annotations

import json
import sys
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from tests.test_vnext_phase3_schedule import _unresolved_fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.lowering.cache import (
    AccessCostOwnership,
    CacheAccessBinding,
    CacheArchitectureSnapshot,
    CacheModelAssumptionSnapshot,
    CacheModelConfigSnapshot,
    CacheProjectionPolicy,
    CacheProjectionReport,
    CacheProjectionRequest,
    CacheProjectionResult,
    CacheTraversalSnapshot,
    MemoryResourceCostOwnership,
    MemoryServiceCapacitySnapshot,
)
from tilesight_for_tilelang.lowering.cache_cost import (
    CachePhaseCostProvider,
    PhaseMemoryServiceDemand,
    build_cache_phase_cost_provider,
    build_cache_phase_cost_provider_detailed,
)
from tilesight_for_tilelang.lowering.cache_projection import (
    evaluate_cache_projection,
    project_cache_problem,
)
from tilesight_for_tilelang.lowering.contracts import (
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    MultiplicityMirror,
)
from tilesight_for_tilelang.physical_overlay import compiled_kernel_name_from_cuda
from tilesight_for_tilelang.schedule_resolver import resolve_schedule
from tilesight_for_tilelang.vnext_schema import (
    VNEXT_SCHEMA_VERSION,
    AnalysisPlanBundle,
    PeriodicRegionAnnotation,
    ResolvedExecutionRegion,
    SemanticLoopFact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_TILESIGHT_ROOT = REPO_ROOT.parent / ".codex-tmp-tilesight-official-20260827"


def _real_gemm_bundle(*, contraction_m: int | None = None) -> AnalysisPlanBundle:
    """Load the committed real TileLang GEMM capture across schema 1.34/1.35."""

    from tilesight_for_tilelang import vnext_codec

    payload = json.loads(
        (REPO_ROOT / "tests/fixtures/stage7/tileops-ws-gemm-semantic.json").read_text(
            encoding="utf-8"
        )
    )

    def migrate(value):
        if type(value) is dict:
            if value.get("schema_version") == "1.34":
                value["schema_version"] = VNEXT_SCHEMA_VERSION
            if value.get("$type") == "KernelPlan":
                value.setdefault("calls", [])
                value.setdefault("variable_definitions", [])
            if value.get("$type") == "ValueExpressionFact":
                value.setdefault("definition_id", None)
            if value.get("$type") == "SemanticOperationFact":
                value.setdefault("call_occurrence_id", None)
            for item in value.values():
                migrate(item)
        elif type(value) is list:
            for item in value:
                migrate(item)

    migrate(payload)
    registry = vnext_codec._type_registry()
    init_fields = (
        "semantic",
        "derived_evidence",
        "candidate_actions",
        "phase_grouping_evidence",
        "unresolved_semantic_fact_ids",
        "accepted_hints",
        "physical_overlay",
        "compiled_constraints",
        "resolved_schedule",
        "realized_trace",
    )
    bundle = AnalysisPlanBundle(
        **{name: vnext_codec._decode(payload[name], registry) for name in init_fields}
    )
    if contraction_m is not None:
        operations = []
        for operation in bundle.semantic.operations:
            if operation.kind != "contraction":
                operations.append(operation)
                continue
            assert operation.primitive_payload is not None
            arguments = tuple(
                replace(argument, literal=contraction_m)
                if argument.name == "m"
                else argument
                for argument in operation.primitive_payload.arguments
            )
            operations.append(
                replace(
                    operation,
                    primitive_payload=replace(
                        operation.primitive_payload,
                        arguments=arguments,
                    ),
                )
            )
        bundle = replace(
            bundle,
            semantic=replace(bundle.semantic, operations=tuple(operations)),
        )
    return resolve_schedule(bundle)


def _import_official_cache():
    try:
        from tilesight.tilesight_new_api.cache import (  # type: ignore[import-not-found]
            SamplingConfig,
            gemm_cache_problem,
            model_cache,
        )
    except (ImportError, OSError):
        if not OFFICIAL_TILESIGHT_ROOT.is_dir():
            raise unittest.SkipTest("official TileSight source is unavailable")
        sys.path.insert(0, str(OFFICIAL_TILESIGHT_ROOT))
        from tilesight.tilesight_new_api.cache import (
            SamplingConfig,
            gemm_cache_problem,
            model_cache,
        )
    return SamplingConfig, gemm_cache_problem, model_cache


def _bundle():
    return resolve_schedule(_unresolved_fixture())


def _pointwise_cache_bundle(*, broadcast: bool) -> AnalysisPlanBundle:
    """Turn the small schedule fixture into a four-CTA cache access."""

    bundle = _unresolved_fixture()
    semantic = bundle.semantic
    axis = replace(
        semantic.axes[0],
        name="bx",
        extent=4,
        kind="block_binding",
        binding_tag="blockIdx.x",
    )
    expression = replace(
        semantic.expressions[0],
        opcode="intimm" if broadcast else "var:bx",
        expression_class="literal" if broadcast else "reference",
        literal=0 if broadcast else None,
    )
    semantic = replace(
        semantic,
        launch=replace(semantic.launch, grid=(4, 1, 1)),
        axes=(axis,),
        expressions=(expression,),
        domains=(replace(semantic.domains[0], shape=(1,)),),
    )
    return resolve_schedule(replace(bundle, semantic=semantic, physical_overlay=None))


def _periodic_pointwise_cache_bundle() -> AnalysisPlanBundle:
    """Add one 64-iteration loop around one scalar pointwise access."""

    bundle = _pointwise_cache_bundle(broadcast=False)
    semantic = bundle.semantic
    block_axis = semantic.axes[0]
    periodic_axis = replace(
        block_axis,
        id="axis:k",
        stable_id="axis:k",
        occurrence_ids=("occ:op",),
        name="k",
        extent=64,
        kind="serial",
        binding_tag=None,
    )
    # TileLang may materialize a second axis fact for an operation domain even
    # though the surrounding semantic loop owns the same occurrence factor.
    # The cache projector must use ledger relations, not axis-ID equality.
    domain_axis = replace(
        periodic_axis,
        id="axis:k-domain",
        stable_id="axis:k-domain",
    )
    old_root, old_operation_region = semantic.regions
    loop_region = replace(
        old_operation_region,
        id="region:k",
        stable_id="region:k",
        occurrence_ids=("occ:op",),
        kind="pipelined_loop",
        parent_id=old_root.id,
        child_ids=(old_operation_region.id,),
        loop_axis_id=periodic_axis.id,
        operation_id=None,
    )
    operation_region = replace(old_operation_region, parent_id=loop_region.id)
    root = replace(old_root, child_ids=(loop_region.id,))
    loop = SemanticLoopFact(
        "loop:k",
        "loop:k",
        block_axis.source,
        ("occ:op",),
        loop_region.id,
        periodic_axis.id,
        "pipelined",
        64,
        pipeline_stages=2,
    )
    access = replace(
        semantic.accesses[0],
        enclosing_axis_ids=(block_axis.id, periodic_axis.id, domain_axis.id),
    )
    domain = replace(
        semantic.domains[0],
        axis_ids=(block_axis.id, domain_axis.id),
        shape=(1, 64),
    )
    semantic = replace(
        semantic,
        axes=(block_axis, periodic_axis, domain_axis),
        accesses=(access,),
        domains=(domain,),
        regions=(root, loop_region, operation_region),
        loops=(loop,),
        dispositions=tuple(
            replace(
                item,
                fact_ids=(
                    *item.fact_ids,
                    periodic_axis.id,
                    domain_axis.id,
                    loop_region.id,
                    loop.id,
                ),
            )
            if item.occurrence_id == "occ:op"
            else item
            for item in semantic.dispositions
        ),
    )

    graph = bundle.resolved_schedule
    assert graph is not None
    resolved_root, resolved_operation = graph.execution_regions
    periodic_region = ResolvedExecutionRegion(
        "resolved_region:k",
        "periodic_loop",
        resolved_root.id,
        child_ids=(resolved_operation.id,),
        semantic_region_ids=(loop_region.id,),
        phase_ids=(graph.phases[0].id,),
        periodic_annotation_id="periodic:k",
    )
    resolved_root = replace(resolved_root, child_ids=(periodic_region.id,))
    resolved_operation = replace(
        resolved_operation,
        parent_id=periodic_region.id,
        phase_ids=(),
    )
    annotation = PeriodicRegionAnnotation(
        "periodic:k",
        periodic_region.id,
        (loop.id,),
        64,
        stages=2,
        boundary_anchor_phase_id=graph.phases[0].id,
        selection_evidence_ids=(loop.id,),
    )
    graph = replace(
        graph,
        execution_regions=(resolved_root, periodic_region, resolved_operation),
        periodic_annotations=(annotation,),
    )
    return replace(bundle, semantic=semantic, resolved_schedule=graph)


def _periodic_pointwise_multiplicity() -> MultiplicityLedger:
    return MultiplicityLedger(
        (
            MultiplicityLedgerEntry(
                entry_id="periodic.factor.periodic.k",
                axis_fact_id="axis:k-domain",
                slice_spec={"periodic_descriptor_id": "periodic:k"},
                extent=64,
                applied_multiplier_owner="periodic_iteration",
                representational_mirrors=(
                    MultiplicityMirror(
                        "tilesight.periodic.periodic.k.iterations",
                        64,
                        ("loop:k",),
                    ),
                ),
                proof_evidence_ids=("loop:k",),
            ),
        )
    )


def _architecture() -> CacheArchitectureSnapshot:
    return CacheArchitectureSnapshot(
        architecture_id="h200-sxm",
        source_revision="c8be8db3e0230cb739effeae01fc65a5fd981561",
        sm_count=132,
        l2_capacity_bytes=50 * 1024 * 1024,
        l1_5_group_size=8,
        l1_5_capacity_per_group_bytes=180 * 1024,
        l1_5_associativity=8,
        l1_5_cacheline_bytes=128,
        smem_capacity_per_sm_bytes=228 * 1024,
    )


def _model_config() -> CacheModelConfigSnapshot:
    return CacheModelConfigSnapshot(
        model_revision="cache-ir-v2-tile-units",
        backend="tile_reuse_distance",
        distance_unit="tile_allocation",
        reuse_unit_policy="minimum_enabled_allocation",
        l2_associativity=8,
        l2_cacheline_bytes=128,
        field_sources=(
            ("l2_associativity", "pinned TileSight general GEMM helper"),
            ("l2_cacheline_bytes", "pinned TileSight general GEMM helper"),
        ),
    )


class CacheProjectionContractTests(unittest.TestCase):
    def test_phase_memory_services_scale_once_by_active_sms(self):
        capacity = MemoryServiceCapacitySnapshot(
            "c8be8db3e0230cb739effeae01fc65a5fd981561",
            "H200_SXM.set_to_microbench",
            "a" * 64,
            "locked",
            1000.0,
            2000.0,
            4000.0,
            8000.0,
            (
                ("memory.ddr", "fixture"),
                ("memory.l2", "fixture"),
                ("memory.l1_5", "fixture"),
                ("memory.smem", "fixture"),
            ),
        )
        demand = PhaseMemoryServiceDemand(
            "phase.transfer",
            (
                ("memory.ddr", 100.0),
                ("memory.l2", 200.0),
                ("memory.smem", 400.0),
            ),
            ("access:x",),
            ("b" * 64,),
            shared_memory_evidence_digests=("c" * 64,),
        )
        provider = CachePhaseCostProvider(capacity, (demand,))
        full, digest, evidence_digests, shared_digests = provider.services(
            "phase.transfer", active_physical_sms=10
        )
        tail, same_digest, same_evidence_digests, same_shared_digests = (
            provider.services("phase.transfer", active_physical_sms=4)
        )
        self.assertEqual(
            full,
            {"memory.ddr": 1.0, "memory.l2": 1.0, "memory.smem": 0.5},
        )
        self.assertEqual(
            tail,
            {"memory.ddr": 0.4, "memory.l2": 0.4, "memory.smem": 0.2},
        )
        self.assertEqual(digest, same_digest)
        self.assertEqual(evidence_digests, ("b" * 64,))
        self.assertEqual(evidence_digests, same_evidence_digests)
        self.assertEqual(shared_digests, ("c" * 64,))
        self.assertEqual(shared_digests, same_shared_digests)

    def test_unequal_demands_fail_closed_without_frequency_contract(self):
        capacity = MemoryServiceCapacitySnapshot(
            "c8be8db3e0230cb739effeae01fc65a5fd981561",
            "H200_SXM.set_to_microbench",
            "a" * 64,
            "locked",
            1000.0,
            2000.0,
            None,
            8000.0,
            (("memory.ddr", "fixture"),),
        )
        provider = CachePhaseCostProvider(
            capacity,
            (
                PhaseMemoryServiceDemand(
                    "resolved.a", (("memory.l2", 32.0),), ("access:a",), ("b" * 64,)
                ),
                PhaseMemoryServiceDemand(
                    "resolved.b", (("memory.ddr", 32.0),), ("access:b",), ("c" * 64,)
                ),
            ),
        )
        mapping = {"resolved.a": "phase.guard", "resolved.b": "phase.guard"}
        with self.assertRaisesRegex(ValueError, "frequency is not part"):
            provider.remap_phase_ids(mapping)

    def test_generic_pointwise_projection_distinguishes_streaming_and_broadcast(self):
        _import_official_cache()
        results = []
        for broadcast in (False, True):
            bundle = _pointwise_cache_bundle(broadcast=broadcast)
            projected = project_cache_problem(
                CacheProjectionRequest(
                    "cache-projection-request/v1",
                    bundle,
                    bundle.resolved_schedule.root_execution_region_id,
                    _architecture(),
                    _model_config(),
                    CacheProjectionPolicy(
                        sample_budget=None,
                        transaction_policy="payload_only",
                    ),
                )
            )
            self.assertEqual(projected.report.status, "approximate")
            self.assertEqual(len(projected.bindings), 1)
            self.assertEqual(projected.bindings[0].transport, "coalesced_ldst")
            self.assertEqual(projected.bindings[0].payload_bytes_per_request, 2.0)
            results.append(
                evaluate_cache_projection(
                    projected,
                    tilesight_revision=_architecture().source_revision,
                )
            )
        streaming, broadcast = results
        self.assertLess(
            broadcast.total_traffic.ddr_read_bytes,
            streaming.total_traffic.ddr_read_bytes,
        )

    def test_direct_write_only_access_uses_exact_enclosing_axis_domain(self):
        _import_official_cache()
        bundle = _pointwise_cache_bundle(broadcast=False)
        semantic = bundle.semantic
        axis = replace(
            semantic.axes[0],
            extent=4,
            kind="parallel",
            binding_tag=None,
        )
        access = replace(semantic.accesses[0], access_kind="write")
        operation = replace(
            semantic.operations[0],
            domain_id=None,
            side_effect_status="write",
        )
        bundle = replace(
            bundle,
            semantic=replace(
                semantic,
                axes=(axis,),
                accesses=(access,),
                operations=(operation,),
            ),
        )
        projected = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                bundle.resolved_schedule.root_execution_region_id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(
                    sample_budget=None,
                    transaction_policy="payload_only",
                ),
            )
        )
        self.assertEqual(projected.report.status, "approximate")
        self.assertEqual(projected.bindings[0].mode, "write")
        self.assertEqual(projected.bindings[0].payload_bytes_per_request, 8.0)
        self.assertIn(
            "direct access domain is reconstructed from exact enclosing axes",
            projected.report.assumptions,
        )
        self.assertIn(
            "write-only cache programs use the smallest exact store allocation as the reuse unit",
            projected.report.assumptions,
        )

    def test_generic_periodic_axis_is_not_counted_in_per_request_payload(self):
        _import_official_cache()
        bundle = _periodic_pointwise_cache_bundle()
        projected = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                bundle.resolved_schedule.root_execution_region_id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(
                    sample_budget=None,
                    transaction_policy="payload_only",
                ),
                _periodic_pointwise_multiplicity(),
            )
        )

        self.assertEqual(projected.problem.inner_iterations, 64)
        self.assertEqual(projected.bindings[0].payload_bytes_per_request, 2.0)
        self.assertEqual(
            projected.bindings[0].inner_expansion_factor_for_kernel_report,
            64,
        )
        self.assertIn(
            "periodic axes are owned by inner_iterations, not per-request payload",
            projected.report.assumptions,
        )
        self.assertTrue(
            any(
                item.startswith(
                    "periodic factor ownership follows shared multiplicity ledger entries:"
                )
                for item in projected.report.assumptions
            )
        )

    def test_generic_periodic_axis_requires_matching_shared_ownership(self):
        _import_official_cache()
        bundle = _periodic_pointwise_cache_bundle()
        wrong = replace(
            _periodic_pointwise_multiplicity().entries[0],
            applied_multiplier_owner="work",
        )
        projected = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                bundle.resolved_schedule.root_execution_region_id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(
                    sample_budget=None,
                    transaction_policy="payload_only",
                ),
                MultiplicityLedger((wrong,)),
            )
        )
        self.assertEqual(projected.report.status, "insufficient_evidence")
        self.assertIn(
            "does not own domain factor",
            projected.report.diagnostics[0].message,
        )

    def test_partial_region_set_disables_cache_provider_instead_of_leaking_demand(self):
        _import_official_cache()
        from tilesight.arch import H200_SXM

        bundle = _pointwise_cache_bundle(broadcast=False)
        regions = bundle.resolved_schedule.execution_regions
        self.assertGreaterEqual(len(regions), 2)
        usable = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                regions[0].id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(
                    sample_budget=None,
                    transaction_policy="payload_only",
                ),
            )
        )
        self.assertIsNotNone(usable.problem)

        def one_success_one_failure(request):
            if request.modeling_region_id == regions[0].id:
                return replace(usable, request_digest=request.request_digest)
            access_ids = usable.report.covered_access_ids
            owners = tuple(
                AccessCostOwnership(
                    access_id,
                    "phase:unresolved",
                    "unresolved",
                    (access_id,),
                )
                for access_id in access_ids
            )
            return CacheProjectionResult(
                request.request_digest,
                None,
                None,
                (),
                owners,
                (),
                CacheProjectionReport(
                    "insufficient_evidence",
                    None,
                    (),
                    access_ids,
                    (),
                    (),
                ),
            )

        with patch(
            "tilesight_for_tilelang.lowering.cache_cost.project_cache_problem",
            side_effect=one_success_one_failure,
        ):
            provider = build_cache_phase_cost_provider(
                bundle,
                modeling_region_ids=(regions[0].id, regions[1].id),
                arch=H200_SXM().set_to_microbench(),
                tilesight_revision=_architecture().source_revision,
            )
        self.assertIsNone(provider)

    def test_empty_modeling_region_set_is_a_typed_cache_fallback(self):
        _import_official_cache()
        from tilesight.arch import H200_SXM

        outcome = build_cache_phase_cost_provider_detailed(
            _pointwise_cache_bundle(broadcast=False),
            modeling_region_ids=(),
            arch=H200_SXM().set_to_microbench(),
            tilesight_revision=_architecture().source_revision,
        )
        self.assertIsNone(outcome.provider)
        self.assertEqual(len(outcome.blockers), 1)
        self.assertEqual(
            outcome.blockers[0].code,
            "CACHE_PROJECTION_EMPTY_REGION_SET",
        )

    def test_gemm_projection_rejects_fact_inconsistency_instead_of_using_shape_side_channel(
        self,
    ):
        _import_official_cache()
        bundle = _real_gemm_bundle(contraction_m=64)
        request = CacheProjectionRequest(
            "cache-projection-request/v1",
            bundle,
            bundle.resolved_schedule.root_execution_region_id,
            _architecture(),
            _model_config(),
            CacheProjectionPolicy(
                sample_budget=None,
                unknown_traversal="row_major_if_proved",
                transaction_policy="payload_only",
            ),
        )
        projected = project_cache_problem(request)
        self.assertEqual(projected.report.status, "insufficient_evidence")
        self.assertIsNone(projected.problem)
        self.assertIn(
            "lhs access tile differs from contraction M/K tile",
            projected.report.diagnostics[0].message,
        )

    def test_default_cache_coordinates_follow_launch_binding_not_operand_role(self):
        _import_official_cache()
        from tilesight.tilesight_new_api.cache.traversal import iter_coordinates

        original = _real_gemm_bundle()
        for swap in (False, True):
            with self.subTest(swap_xy=swap):
                tags = {"blockIdx.x": "blockIdx.y", "blockIdx.y": "blockIdx.x"}
                semantic = replace(
                    original.semantic,
                    axes=tuple(
                        replace(
                            axis,
                            extent=3 if axis.binding_tag == "blockIdx.x" else 2,
                            binding_tag=tags[axis.binding_tag]
                            if swap
                            else axis.binding_tag,
                        )
                        if axis.binding_tag in tags
                        else axis
                        for axis in original.semantic.axes
                    ),
                )
                bundle = replace(original, semantic=semantic)
                projected = project_cache_problem(
                    CacheProjectionRequest(
                        "cache-projection-request/v1",
                        bundle,
                        bundle.resolved_schedule.root_execution_region_id,
                        _architecture(),
                        _model_config(),
                        CacheProjectionPolicy(
                            sample_budget=None,
                            unknown_traversal="row_major_if_proved",
                            transaction_policy="payload_only",
                        ),
                    )
                )
                self.assertIsNotNone(projected.problem, projected.report.diagnostics)
                problem = projected.problem
                coords = list(iter_coordinates(problem.grid, problem.traversal))
                self.assertEqual(len(coords), 6)
                a, b = problem.accesses[:2]
                accesses = [
                    (a.region.index_map.key(c)[0], b.region.index_map.key(c)[0])
                    for c in coords
                ]
                expected = (
                    [(m, n) for n in range(3) for m in range(2)]
                    if swap
                    else [(m, n) for m in range(2) for n in range(3)]
                )
                self.assertEqual(accesses, expected)
                self.assertEqual(
                    projected.report.traversal_provenance.kind, "row_major"
                )
                self.assertEqual(
                    projected.report.traversal_provenance.coordinate_bindings[-1][1],
                    "blockIdx.x",
                )
                self.assertTrue(
                    any(
                        "not observed CTA execution order" in s
                        for s in projected.report.assumptions
                    )
                )

    def test_generic_cache_grid_uses_the_same_x_fastest_policy(self):
        _import_official_cache()
        from tilesight.tilesight_new_api.cache.traversal import iter_coordinates

        original = _pointwise_cache_bundle(broadcast=False)
        x = original.semantic.axes[0]
        y = replace(
            x,
            id="axis:y",
            stable_id="axis:y",
            name="by",
            extent=3,
            binding_tag="blockIdx.y",
        )
        z = replace(
            x,
            id="axis:z",
            stable_id="axis:z",
            name="bz",
            extent=2,
            binding_tag="blockIdx.z",
        )
        semantic = replace(
            original.semantic,
            axes=(x, y, z),
            launch=replace(original.semantic.launch, grid=(4, 3, 2)),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, y.id, z.id))
                if item.occurrence_id in x.occurrence_ids
                else item
                for item in original.semantic.dispositions
            ),
        )
        bundle = replace(original, semantic=semantic)
        result = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                bundle.resolved_schedule.root_execution_region_id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(sample_budget=None),
            )
        )
        self.assertIsNotNone(result.problem, result.report.diagnostics)
        self.assertEqual(result.problem.grid.axes, ("z", "y", "x"))
        self.assertEqual(result.problem.grid.shape, (2, 3, 4))
        coords = list(iter_coordinates(result.problem.grid, result.problem.traversal))
        self.assertEqual(
            coords, [(z, y, x) for z in range(2) for y in range(3) for x in range(4)]
        )
        self.assertEqual(
            result.report.traversal_provenance.coordinate_bindings,
            (("z", "blockIdx.z"), ("y", "blockIdx.y"), ("x", "blockIdx.x")),
        )

    def test_explicit_swizzle_keeps_its_panel_traversal(self):
        _import_official_cache()
        from tilesight.tilesight_new_api.cache import PanelTraversal

        from tilesight_for_tilelang.vnext_schema import SemanticAnnotationFact

        original = _real_gemm_bundle()
        expr = original.semantic.expressions[0]
        name = replace(
            expr,
            id="swizzle:name",
            stable_id="swizzle:name",
            opcode="stringimm",
            literal="rasterization2DRow",
            operand_ids=(),
        )
        panel = replace(
            expr,
            id="swizzle:panel",
            stable_id="swizzle:panel",
            opcode="intimm",
            literal=4,
            operand_ids=(),
        )
        pair = replace(
            expr,
            id="swizzle:pair",
            stable_id="swizzle:pair",
            expression_class="compute",
            literal=None,
            operand_ids=(name.id, panel.id),
        )
        annotation = SemanticAnnotationFact(
            "swizzle",
            "swizzle",
            expr.source,
            expr.occurrence_ids,
            "threadblock_swizzle_pattern",
            value_expr_ids=(pair.id,),
        )
        semantic = replace(
            original.semantic,
            expressions=(*original.semantic.expressions, name, panel, pair),
            annotations=(annotation,),
            dispositions=tuple(
                replace(
                    item,
                    fact_ids=(
                        *item.fact_ids,
                        name.id,
                        panel.id,
                        pair.id,
                        annotation.id,
                    ),
                )
                if item.occurrence_id in expr.occurrence_ids
                else item
                for item in original.semantic.dispositions
            ),
        )
        bundle = replace(original, semantic=semantic)
        result = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                bundle.resolved_schedule.root_execution_region_id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(sample_budget=None),
            )
        )
        self.assertIsNotNone(result.problem, result.report.diagnostics)
        self.assertEqual(
            result.problem.traversal, PanelTraversal(row_panel=4, sm_count=132)
        )
        self.assertEqual(
            result.report.traversal_provenance.source, "semantic_threadblock_swizzle"
        )

    def test_real_gemm_facts_match_official_cache_helper(self):
        SamplingConfig, gemm_cache_problem, model_cache = _import_official_cache()
        from tilesight.tilesight_new_api.cache import RowMajorTraversal

        bundle = _real_gemm_bundle()
        request = CacheProjectionRequest(
            "cache-projection-request/v1",
            bundle,
            bundle.resolved_schedule.root_execution_region_id,
            _architecture(),
            _model_config(),
            CacheProjectionPolicy(
                sample_budget=None,
                unknown_traversal="row_major_if_proved",
                transaction_policy="payload_only",
            ),
        )
        projected = project_cache_problem(request)
        self.assertEqual(projected.report.status, "approximate")
        self.assertEqual(len(projected.bindings), 3)
        self.assertEqual(
            tuple(
                item.inner_expansion_factor_for_kernel_report
                for item in projected.bindings
            ),
            (16, 16, 1),
        )
        official = gemm_cache_problem(
            M=1024,
            N=1024,
            K=1024,
            tb_m=128,
            tb_n=128,
            tb_k=64,
            l2_capacity_bytes=50 * 1024 * 1024,
            sm_count=132,
            mem_levels={
                "in1": (1, 0, 0, 2),
                "in2": (1, 0, 0, 2),
                "out1": (1, 0, 0, 2),
            },
            row_panel=1,
            l1_5_group_size=8,
            l1_5_capacity_per_group=180 * 1024,
            l1_5_associativity=8,
            l1_5_cacheline_bytes=128,
            sampling=SamplingConfig(seed=0, sample_budget=None),
        )
        # The helper defaults to a legacy panel traversal. The source has no
        # swizzle and maps blockIdx.x to N, so the comparison must explicitly
        # bind the source x-first policy, not inherit the helper's default.
        official = replace(
            official, traversal=RowMajorTraversal(wave_size=132, sm_count=132)
        )
        self.assertEqual(projected.problem.grid, official.grid)
        self.assertEqual(projected.problem.traversal, official.traversal)
        self.assertEqual(projected.problem.l2, official.l2)
        self.assertEqual(projected.problem.l1_5, official.l1_5)
        self.assertEqual(projected.problem.inner_iterations, official.inner_iterations)
        self.assertEqual(projected.problem.reduction, official.reduction)
        self.assertEqual(projected.problem.sampling, official.sampling)
        for actual, expected in zip(projected.problem.accesses, official.accesses):
            actual_payload = actual.canonical()
            expected_payload = expected.canonical()
            actual_payload["name"] = expected_payload["name"]
            actual_payload["region"]["value"] = expected_payload["region"]["value"]
            self.assertEqual(actual_payload, expected_payload)

        projected_result = model_cache(projected.problem)
        official_result = model_cache(official)
        self.assertEqual(
            len(projected_result.per_access), len(official_result.per_access)
        )
        for actual, expected in zip(
            projected_result.per_access, official_result.per_access
        ):
            for item in fields(type(expected)):
                if item.name == "name":
                    continue
                self.assertEqual(
                    getattr(actual, item.name), getattr(expected, item.name)
                )
        self.assertEqual(projected_result.aggregate, official_result.aggregate)
        self.assertEqual(projected_result.traffic, official_result.traffic)

        stable = evaluate_cache_projection(
            projected,
            tilesight_revision=_architecture().source_revision,
        )
        self.assertEqual(
            stable.aggregate_l2_hit_rate_of_l1_5_misses,
            official_result.aggregate.l2_hit_rate,
        )
        self.assertEqual(
            tuple(
                getattr(stable.total_traffic, item.name)
                for item in fields(stable.total_traffic)
            ),
            tuple(
                getattr(official_result.traffic, item.name)
                for item in fields(stable.total_traffic)
            ),
        )

    def test_full_bundle_entry_adds_only_available_physical_occupancy(self):
        from tilesight_for_tilelang.lowering import build_stage4_reports

        bundle = _bundle()
        old_analysis, old_suite = build_stage4_reports(
            bundle.semantic, case_id="equivalence", arch=object()
        )
        new_analysis, new_suite = build_stage4_reports(
            bundle, case_id="equivalence", arch=object()
        )
        self.assertEqual(new_analysis, old_analysis)
        self.assertEqual(set(new_suite.reports), set(old_suite.reports))
        old_native = old_suite.reports["native.full_kernel"].request_template
        new_native = new_suite.reports["native.full_kernel"].request_template
        self.assertEqual(old_native.launch_binding.residency, "auto")
        self.assertEqual(new_native.launch_binding.residency, 1)
        self.assertEqual(new_native.native_execution.resident_ctas_per_sm, 1)
        self.assertEqual(
            next(
                item
                for item in new_native.launch_binding.provenance
                if item.field == "launch.residency"
            ).source_kind,
            "physical_fact",
        )

    def test_formal_profile_entry_passes_resolved_bundle_to_stage4(self):
        from tilesight_for_tilelang.lowering import build_stage4_reports
        from tilesight_for_tilelang.vnext_api import profile_primfunc

        unresolved = _unresolved_fixture()
        expected = resolve_schedule(unresolved)
        analysis, readiness = build_stage4_reports(
            expected.semantic, case_id="formal-entry", arch=object()
        )
        observed: list[object] = []
        tilelang_module = ModuleType("tilelang")
        tilelang_module.__version__ = "test"
        tilesight_module = ModuleType("tilesight")
        tilesight_module.__version__ = "test"

        def capture(plan, **_kwargs):
            observed.append(plan)
            return analysis, readiness

        with (
            patch(
                "tilesight_for_tilelang.vnext_api.analyze_semantic_primfunc_vnext",
                return_value=(
                    SimpleNamespace(
                        provenance=SimpleNamespace(structural_hash="f" * 64)
                    ),
                    SimpleNamespace(call_op_counts={}),
                    unresolved,
                ),
            ),
            patch("tilesight_for_tilelang.lowering.build_stage4_reports", capture),
            patch.dict(
                sys.modules,
                {"tilelang": tilelang_module, "tilesight": tilesight_module},
            ),
        ):
            report = profile_primfunc(
                object(),
                gpu="h200",
                kernel_id="formal-entry",
                ir_only=True,
                calibration=None,
                arch=object(),
            )
        self.assertTrue(observed)
        self.assertIs(type(observed[0]), AnalysisPlanBundle)
        self.assertIsNotNone(observed[0].resolved_schedule)
        self.assertEqual(observed[0].facts_digest, expected.facts_digest)
        self.assertIsNotNone(report.semantic_plan)

    def test_formal_profile_keeps_numeric_path_when_optional_compilation_is_unavailable(
        self,
    ):
        from tilesight_for_tilelang.compiler import CompilationResult
        from tilesight_for_tilelang.lowering import build_stage4_reports
        from tilesight_for_tilelang.lowering.contracts import (
            TileSightReadinessSuite,
            validate_tilesight_readiness,
        )
        from tilesight_for_tilelang.lowering.results import TileSightLoweringSuite
        from tilesight_for_tilelang.models import DeviceInfo, Diagnostic
        from tilesight_for_tilelang.vnext_api import profile_primfunc

        _import_official_cache()
        unresolved = _unresolved_fixture()
        real_bundle = _real_gemm_bundle()
        analysis, _readiness_all = build_stage4_reports(
            real_bundle.semantic,
            case_id="formal-entry",
            arch=object(),
        )
        # This test exercises the profile orchestration boundary, not legacy
        # component selection for the captured GEMM fixture.  Use the frozen
        # ready-contract fixture so changes in semantic Work classification do
        # not silently change what this test is proving.
        from tests.test_dag_lowering_stage2_contracts import _ready_facts

        facts = _ready_facts()
        ready = validate_tilesight_readiness(
            request_id=facts.request_template.request_id,
            facts=facts,
        )
        readiness = TileSightReadinessSuite(
            "formal-entry",
            {ready.request_id: ready},
        )
        observed: list[object] = []
        tilelang_module = ModuleType("tilelang")
        tilelang_module.__version__ = "0.1.12"
        tilesight_module = sys.modules["tilesight"]

        def capture(plan, **kwargs):
            observed.append(plan)
            return analysis, readiness, TileSightLoweringSuite(kwargs["case_id"], {})

        compile_failure = CompilationResult(
            None,
            diagnostics=(
                Diagnostic(
                    "COMPILATION_FAILED",
                    "error",
                    "optional physical artifact unavailable",
                    category="compilation",
                    stage="compilation",
                    boundary="tilelang.compile",
                ),
            ),
        )
        with (
            patch(
                "tilesight_for_tilelang.vnext_api.analyze_semantic_primfunc_vnext",
                return_value=(
                    SimpleNamespace(
                        provenance=SimpleNamespace(structural_hash="f" * 64),
                        prim_func=object(),
                    ),
                    SimpleNamespace(call_op_counts={}),
                    unresolved,
                ),
            ),
            patch(
                "tilesight_for_tilelang.compiler.TileLangCompiler.compile",
                return_value=compile_failure,
            ),
            patch(
                "tilesight_for_tilelang.device.query_cuda_device",
                return_value=(
                    DeviceInfo(0, "NVIDIA H200", (9, 0), 132, 140 * 1024**3),
                    (),
                ),
            ),
            patch(
                "tilesight_for_tilelang.lowering.build_stage4_reports",
                return_value=(analysis, readiness),
            ),
            patch(
                "tilesight_for_tilelang.lowering.build_stage6_lowering_results",
                side_effect=capture,
            ),
            patch.dict(
                sys.modules,
                {"tilelang": tilelang_module, "tilesight": tilesight_module},
            ),
        ):
            report = profile_primfunc(
                object(),
                gpu="h200",
                kernel_id="formal-entry",
                device=0,
                calibration="auto",
                arch=object(),
            )
        self.assertTrue(observed)
        self.assertIs(type(observed[0]), AnalysisPlanBundle)
        self.assertIsNotNone(observed[0].resolved_schedule)
        self.assertEqual(
            next(item for item in report.stages if item.stage == "compilation").status,
            "failed",
        )
        self.assertNotEqual(
            next(item for item in report.stages if item.stage == "model").status,
            "skipped",
        )

    def test_compiled_kernel_identity_has_one_product_parser(self):
        source = (
            'extern "C" __global__ void '
            "__launch_bounds__(256, 1) main_kernel(float* a) { a[0] = 0; }"
        )
        self.assertEqual(compiled_kernel_name_from_cuda(source), "main_kernel")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            compiled_kernel_name_from_cuda(
                source + source.replace("main_kernel", "other")
            )

    def test_request_digest_is_deterministic_and_index_is_internal(self):
        bundle = _bundle()
        region = next(
            item
            for item in bundle.resolved_schedule.execution_regions
            if item.phase_ids
        )
        first = CacheProjectionRequest(
            "cache-projection-request/v1",
            bundle,
            region.id,
            _architecture(),
            _model_config(),
            CacheProjectionPolicy(sample_budget=None),
        )
        second = CacheProjectionRequest(
            "cache-projection-request/v1",
            bundle,
            region.id,
            _architecture(),
            _model_config(),
            CacheProjectionPolicy(sample_budget=None),
        )
        self.assertEqual(first.request_digest, second.request_digest)
        self.assertEqual(
            first.phase_fact_index().bundle.facts_digest, bundle.facts_digest
        )
        self.assertEqual(
            first.request_digest,
            content_digest(
                {
                    "schema_version": first.schema_version,
                    "facts_digest": bundle.facts_digest,
                    "modeling_region_id": region.id,
                    "architecture": first.architecture,
                    "model_config": first.model_config,
                    "policy": first.policy,
                    "multiplicity": first.multiplicity,
                }
            ),
        )
        root = CacheProjectionRequest(
            "cache-projection-request/v1",
            bundle,
            bundle.resolved_schedule.root_execution_region_id,
            _architecture(),
            _model_config(),
        )
        self.assertNotEqual(root.request_digest, first.request_digest)

    def test_result_enforces_access_and_resource_ownership(self):
        digest = "a" * 64
        assumptions = CacheModelAssumptionSnapshot(
            "cache-ir-v2-tile-units",
            "tile_reuse_distance",
            "tile_allocation",
            32768.0,
            "minimum_enabled_allocation",
            8,
            128,
            _model_config().field_sources,
        )
        binding = CacheAccessBinding(
            "load_access_a",
            ("access:a",),
            "phase:a",
            "buffer:a",
            "buffer:a",
            "read",
            "tma",
            32768.0,
            "inner",
            "tile",
            "once_per_inner_iteration",
            1,
            4,
            1,
            1.0,
        )
        result = CacheProjectionResult(
            digest,
            object(),
            assumptions,
            (binding,),
            (
                AccessCostOwnership(
                    "access:a", "phase:a", "cache_hierarchy", ("fact:a",)
                ),
            ),
            (
                MemoryResourceCostOwnership(
                    "phase:a", "access:a", "memory.ddr", "cache_hierarchy", ("fact:a",)
                ),
                MemoryResourceCostOwnership(
                    "phase:a", "access:a", "memory.l2", "cache_hierarchy", ("fact:a",)
                ),
            ),
            CacheProjectionReport(
                "complete",
                "b" * 64,
                ("access:a",),
                (),
                (),
                (),
                CacheTraversalSnapshot(
                    "row_major",
                    "semantic_default_launch_order",
                    132,
                    wave_size=132,
                ),
            ),
        )
        self.assertNotIn("problem", result.public_payload())
        with self.assertRaisesRegex(ValueError, "exactly one numeric owner"):
            CacheProjectionResult(
                digest,
                object(),
                assumptions,
                (binding,),
                result.cost_ownership,
                (*result.resource_cost_ownership, result.resource_cost_ownership[0]),
                result.report,
            )

    def test_outer_tile_event_cannot_multiply_inner_iterations(self):
        with self.assertRaisesRegex(ValueError, "cannot expand"):
            CacheAccessBinding(
                "store_access_c",
                ("access:c",),
                "phase:c",
                "buffer:c",
                "buffer:c",
                "write",
                "tma",
                32768.0,
                "post_loop",
                "legacy_wave_boundary",
                "once_per_outer_tile",
                1,
                4,
                1,
                1.0,
            )

    def test_incomplete_projection_cannot_keep_partial_problem(self):
        with self.assertRaisesRegex(ValueError, "no problem"):
            CacheProjectionReport(
                "insufficient_evidence",
                "b" * 64,
                (),
                ("access:unknown",),
                (),
                (),
            )


if __name__ == "__main__":
    unittest.main()
