from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from unittest.mock import patch

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.lowering.components import builtin_work_component_registry
from tilesight_for_tilelang.lowering.contracts import CalibrationRequirement
from tilesight_for_tilelang.lowering.costs import (
    TileLangWorkloadCostOracle,
    WorkCostEnvironment,
    default_work_cost_profile_path,
    load_work_cost_profile,
)

PROFILE_PATH = (
    Path(__file__).resolve().parents[1]
    / "calibration_packs"
    / "h200-sm90a-1500mhz-work-v1"
    / "manifest.json"
)
ENVIRONMENT = WorkCostEnvironment(
    target_arch="sm_90a",
    gpu_name="NVIDIA H200",
    sm_clock_mhz=1500,
    clock_lock_state="locked",
    physical_sm_count=132,
    tilelang_version="0.1.12+cuda.test",
)


@dataclass(frozen=True)
class _Work:
    kind: str
    flops: float
    bytes: float
    attrs: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class _Phase:
    name: str
    work: _Work


@dataclass(frozen=True)
class _Topology:
    kind: str = "independent_cta"
    cluster_size: int = 1
    tma_multicast: bool = False
    operand_plan: tuple[object, ...] = ()
    peer_smem_resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class _OfficialContext:
    wave_kind: str
    physical_sm_count: int
    logical_slot_count: int
    active_physical_sms: int
    active_logical_slots: int
    resident_work_units_per_slot: int
    work_units: int
    topology: _Topology = _Topology()


def _model_key(model, **overrides):
    key = dict(model.selector_fields)
    signature = (
        (
            ("arithmetic", "tirx.multiply", "float32", 1),
            ("sfu", "tirx.exp2", "float32", 1),
        )
        if key.get("tl.work.has_sfu") is True
        else (("arithmetic", "tirx.add", "float32", 1),)
    )
    values = {
        "tl.work.shape": (128, 128, 32),
        "tl.work.domain_shape": (64, 128),
        "tl.work.dtype": "float32",
        "tl.work.request_bytes": 8192,
        "tl.work.logical_elements": 1024,
        "tl.work.expression_signature": signature,
        "tl.work.combine_count": 8128,
        "tl.work.finalize_count": 64,
        "tl.work.flops": 0,
        "tl.work.bytes": 0,
        "tl.topology.semantic_threads": 128,
        "tl.topology.pipeline_stages": 3,
        "tl.topology.dependency_pattern": "acyclic",
    }
    for name in model.variable_fields + model.invariant_fields:
        key[name] = values[name]
    key.update(overrides)
    if model.model_kind == "tensor_workload" and "tl.work.flops" not in overrides:
        key["tl.work.flops"] = 2 * prod(key["tl.work.shape"])
    elif model.model_kind == "transfer_bandwidth" and "tl.work.bytes" not in overrides:
        key["tl.work.bytes"] = key["tl.work.request_bytes"]
    elif (
        model.model_kind == "pointwise_operation_mix"
        and "tl.work.flops" not in overrides
    ):
        key["tl.work.flops"] = key["tl.work.logical_elements"] * sum(
            item[3]
            for item in key["tl.work.expression_signature"]
            if item[0] != "assignment"
        )
    elif model.model_kind == "reduction_workload" and "tl.work.flops" not in overrides:
        domain = key["tl.work.domain_shape"]
        axis = key["tl.work.reduction_axis"]
        output_elements = prod(
            item for index, item in enumerate(domain) if index != axis
        )
        if "tl.work.combine_count" not in overrides:
            key["tl.work.combine_count"] = output_elements * (domain[axis] - 1)
        if "tl.work.finalize_count" not in overrides:
            key["tl.work.finalize_count"] = output_elements
        key["tl.work.flops"] = key["tl.work.combine_count"]
    return key


def _subject(profile, calibration_id: str, **overrides):
    model = next(
        item for item in profile.models if item.calibration_id == calibration_id
    )
    key = _model_key(model, **overrides)
    requirement = CalibrationRequirement(
        phase_id="phase.test",
        component_id=model.component_id,
        calibration_key_fields=key,
        logical_resources=model.logical_resources,
        context_fields=(
            *profile.context_contract(model.context_contract_id).variable_fields,
            *profile.context_contract(model.context_contract_id).invariant_fields,
        ),
    )
    attrs = tuple(
        (name, value)
        for name, value in key.items()
        if name.startswith("tl.work.")
        and name not in {"tl.work.kind", "tl.work.flops", "tl.work.bytes"}
    )
    phase = _Phase(
        "phase.test",
        _Work(key["tl.work.kind"], key["tl.work.flops"], key["tl.work.bytes"], attrs),
    )
    return model, requirement, phase


class DagLoweringStage5CostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_work_cost_profile(PROFILE_PATH)

    def test_default_profile_is_checkout_resolvable(self):
        self.assertEqual(default_work_cost_profile_path(), PROFILE_PATH.resolve())

    def test_formal_direct_store_cost_is_composed_inside_the_existing_oracle(self):
        from math import ceil

        from tilesight_for_tilelang.lowering.direct_access_cost import (
            DirectAccessPhaseBinding,
            H200DirectAccessCostProvider,
            default_direct_store_v4_pack_path,
            load_direct_store_v4_pack,
        )
        from tilesight_for_tilelang.lowering.transfer_contracts import (
            ExactAccessStreamFact,
        )

        stimulus = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "docs/manifests/h200-transfer-spatial-v4-holdout.json"
            ).read_text(encoding="utf-8")
        )["cases"][0]["stimulus"]
        stream = ExactAccessStreamFact(
            direction="write",
            total_logical_bytes=stimulus["total_logical_bytes_per_cta"],
            participating_threads=stimulus["participating_threads"],
            semantic_access_bytes=stimulus["semantic_access_bytes"],
            total_access_count=stimulus["total_access_count"],
            max_accesses_per_thread=stimulus["max_accesses_per_thread"],
            coalescing_policy="ideal_contiguous",
            source_access_ids=("access:store",),
        )
        provider = H200DirectAccessCostProvider(
            pack=load_direct_store_v4_pack(default_direct_store_v4_pack_path()),
            bindings=(
                DirectAccessPhaseBinding(
                    phase_id="phase.test",
                    stream=stream,
                    physical_bytes_per_cta=ceil(stream.total_logical_bytes / 128)
                    * 128,
                    memory_demand_digest="a" * 64,
                    memory_hierarchy_evidence_digests=("b" * 64,),
                    shared_memory_evidence_digests=(),
                    memory_capacity_digest="c" * 64,
                ),
            ),
            total_work_units=stimulus["grid_ctas"],
            block_threads=stimulus["block_threads"],
            configured_residency=stimulus["requested_resident_ctas_per_sm"],
        )
        _model, requirement, phase = _subject(
            self.profile,
            "pointwise.cuda.operation-mix.v1",
        )
        context = _OfficialContext(
            wave_kind="underfilled",
            physical_sm_count=132,
            logical_slot_count=132,
            active_physical_sms=131,
            active_logical_slots=131,
            resident_work_units_per_slot=1,
            work_units=131,
        )
        resolution = TileLangWorkloadCostOracle(
            (requirement,),
            self.profile,
            ENVIRONMENT,
            direct_access_cost_provider=provider,
        ).bind_context(context).try_resolve_evidence(phase)
        self.assertEqual(resolution.status, "complete")
        evidence = resolution.evidence
        assert evidence is not None
        self.assertEqual(evidence.evidence_schema_version, "phase-cost-evidence/v2")
        self.assertIn("memory.ddr", {item.resource for item in evidence.resources})
        self.assertEqual(evidence.memory_demand_digest, "a" * 64)
        self.assertEqual(
            evidence.calibration_id,
            "tilelang.phase-cost.compose.max.v2",
        )

    def test_profile_locator_declares_wheel_target_and_prefix_roots(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "tilesight_for_tilelang"
            / "lowering"
            / "costs.py"
        ).read_text(encoding="utf-8")
        self.assertIn("Path(__file__).resolve().parents[2]", source)
        self.assertIn("Path(sys.prefix)", source)

    def test_profile_and_all_payload_digests_are_verified(self):
        self.assertEqual(
            self.profile.profile_digest,
            json.loads(PROFILE_PATH.read_text())["profile_digest"],
        )
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "pack"
            shutil.copytree(PROFILE_PATH.parent, copied)
            payload = copied / "payloads" / "pointwise-operation-model.json"
            raw = json.loads(payload.read_text(encoding="utf-8"))
            raw["tampered"] = True
            payload.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source digest mismatch"):
                load_work_cost_profile(copied / "manifest.json")

    def test_manifest_parameters_are_exact_projections_of_source_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "pack"
            shutil.copytree(PROFILE_PATH.parent, copied)
            manifest_path = copied / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            source = next(
                item
                for item in manifest["sources"]
                if item["source_id"] == "tensor-workload-model-20260901"
            )
            payload_path = copied / source["path"]
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            payload["device_tensor_flops_per_s"] *= 2
            payload_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            source["payload_digest"] = content_digest(payload)
            manifest["profile_digest"] = content_digest(
                {
                    key: value
                    for key, value in manifest.items()
                    if key != "profile_digest"
                }
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "parameters differ from source projection"
            ):
                load_work_cost_profile(manifest_path)

    def test_manifest_validity_is_an_exact_source_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "pack"
            shutil.copytree(PROFILE_PATH.parent, copied)
            manifest_path = copied / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            model = next(
                item
                for item in manifest["models"]
                if item["calibration_id"] == "pointwise.cuda.operation-mix.v1"
            )
            model["validity"]["supported_dtypes"].append("float64")
            manifest["profile_digest"] = content_digest(
                {
                    key: value
                    for key, value in manifest.items()
                    if key != "profile_digest"
                }
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "validity differs from source projection"
            ):
                load_work_cost_profile(manifest_path)

    def test_composite_payload_inputs_are_digest_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "pack"
            shutil.copytree(PROFILE_PATH.parent, copied)
            manifest_path = copied / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            source = next(
                item
                for item in manifest["sources"]
                if item["source_id"] == "reduction-workload-model-20260901"
            )
            payload_path = copied / source["path"]
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            input_id = next(iter(payload["input_sources"]))
            payload["input_sources"][input_id] = "0" * 64
            payload_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            source["payload_digest"] = content_digest(payload)
            manifest["profile_digest"] = content_digest(
                {
                    key: value
                    for key, value in manifest.items()
                    if key != "profile_digest"
                }
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "input digest mismatch"):
                load_work_cost_profile(manifest_path)

    def test_every_model_partitions_the_complete_frozen_key(self):
        for model in self.profile.models:
            with self.subTest(calibration_id=model.calibration_id):
                key = _model_key(model)
                self.assertEqual(model.consumed_key_fields, frozenset(key))
                _model, requirement, phase = _subject(
                    self.profile, model.calibration_id
                )
                resolution = TileLangWorkloadCostOracle(
                    (requirement,), self.profile, ENVIRONMENT
                ).try_resolve_evidence(phase)
                self.assertEqual(resolution.status, "complete")

    def test_production_oracle_consumes_component_calibration_contract(self):
        _model, requirement, phase = _subject(
            self.profile, "pointwise.cuda.operation-mix.v1"
        )
        pointwise = next(
            item
            for item in builtin_work_component_registry().descriptors()
            if item.component_id == requirement.component_id
        )

        class _Registry:
            def descriptors(self):
                return (replace(pointwise, calibration_model_kind=None),)

        with patch(
            "tilesight_for_tilelang.lowering.components.builtin_work_component_registry",
            return_value=_Registry(),
        ):
            resolution = TileLangWorkloadCostOracle(
                (requirement,), self.profile, ENVIRONMENT
            ).try_resolve_evidence(phase)
        self.assertEqual(resolution.status, "partial")
        self.assertEqual(
            tuple(item.code for item in resolution.diagnostics),
            ("DAG_COST_CALIBRATION_MISSING",),
        )

    def test_pointwise_held_out_shape_matches_independent_cupti_slopes(self):
        cases = (
            (
                "pointwise-arithmetic-32x128-heldout-20260901",
                "pointwise.cuda.operation-mix.v1",
                (
                    ("arithmetic", "tirx.multiply", "float32", 1),
                    ("arithmetic", "tirx.add", "float32", 1),
                ),
            ),
            (
                "pointwise-compare-conversion-32x128-heldout-20260901",
                "pointwise.cuda.operation-mix.v1",
                (
                    ("conversion", "tirx.cast", "float32", 2),
                    ("compare", "tirx.less", "float32", 1),
                    ("select_predicate", "tirx.select", "float32", 1),
                    ("arithmetic", "tirx.negate", "float32", 1),
                ),
            ),
            (
                "pointwise-exp2-32x128-heldout-20260901",
                "pointwise.cuda-sfu.operation-mix.v1",
                (
                    ("arithmetic", "tirx.multiply", "float32", 1),
                    ("arithmetic", "tirx.subtract", "float32", 1),
                    ("sfu", "tirx.exp2", "float32", 1),
                ),
            ),
            (
                "pointwise-tanh-32x128-heldout-20260901",
                "pointwise.cuda-sfu.operation-mix.v1",
                (
                    ("arithmetic", "tirx.divide", "float32", 1),
                    ("sfu", "sfu.tanh.approx.f32", "float32", 1),
                    ("arithmetic", "tirx.multiply", "float32", 1),
                ),
            ),
        )
        for source_id, calibration_id, signature in cases:
            with self.subTest(source=source_id):
                model, requirement, phase = _subject(
                    self.profile,
                    calibration_id,
                    **{
                        "tl.work.logical_elements": 4096,
                        "tl.work.expression_signature": signature,
                    },
                )
                evidence = (
                    TileLangWorkloadCostOracle(
                        (requirement,), self.profile, ENVIRONMENT
                    )
                    .try_resolve_evidence(phase)
                    .evidence
                )
                self.assertIsNotNone(evidence)
                source = self.profile.source(source_id)
                measured = json.loads(
                    (PROFILE_PATH.parent / source.path).read_text(encoding="utf-8")
                )["dependent_latency_s_per_iteration"]
                tolerance = dict(source.provenance)["relative_error_limit"]
                self.assertLessEqual(abs(evidence.latency_s / measured - 1), tolerance)
                clock_period = dict(model.parameters)["clock_period_s"]
                self.assertGreaterEqual(evidence.latency_s, clock_period)

    def test_sfu_model_distinguishes_exp2_and_tanh_calibration(self):
        exp_signature = (
            ("arithmetic", "tirx.multiply", "float32", 1),
            ("sfu", "tirx.exp2", "float32", 1),
        )
        tanh_signature = (
            ("arithmetic", "tirx.multiply", "float32", 1),
            ("sfu", "sfu.tanh.approx.f32", "float32", 1),
        )
        _model, exp_requirement, exp_phase = _subject(
            self.profile,
            "pointwise.cuda-sfu.operation-mix.v1",
            **{"tl.work.expression_signature": exp_signature},
        )
        _model, tanh_requirement, tanh_phase = _subject(
            self.profile,
            "pointwise.cuda-sfu.operation-mix.v1",
            **{"tl.work.expression_signature": tanh_signature},
        )
        exp_evidence = (
            TileLangWorkloadCostOracle((exp_requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(exp_phase)
            .evidence
        )
        tanh_evidence = (
            TileLangWorkloadCostOracle((tanh_requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(tanh_phase)
            .evidence
        )
        self.assertIsNotNone(exp_evidence)
        self.assertIsNotNone(tanh_evidence)
        self.assertGreater(tanh_evidence.latency_s, exp_evidence.latency_s * 10)

    def test_tileops_gap_calibrations_are_resolvable(self):
        pointwise = next(
            item
            for item in self.profile.models
            if item.calibration_id == "pointwise.cuda-sfu.operation-mix.v1"
        )
        validity = dict(pointwise.validity)
        self.assertTrue(
            {
                "tirx.exp",
                "tirx.log",
                "tirx.log2",
                "tirx.sqrt",
                "tirx.rsqrt",
                "tirx.sin",
                "tirx.cos",
                "tirx.tanh",
            }.issubset(validity["supported_sfu"])
        )
        self.assertTrue(
            {"bfloat16", "int8", "uint8"}.issubset(validity["supported_dtypes"])
        )
        for operation in validity["supported_sfu"]:
            with self.subTest(sfu=operation):
                _model, requirement, phase = _subject(
                    self.profile,
                    pointwise.calibration_id,
                    **{
                        "tl.work.expression_signature": (
                            ("assignment", "tirx.assignment", "float32", 1),
                            ("sfu", operation, "float32", 1),
                        )
                    },
                )
                resolution = TileLangWorkloadCostOracle(
                    (requirement,), self.profile, ENVIRONMENT
                ).try_resolve_evidence(phase)
                self.assertEqual(resolution.status, "complete")

        shared, requirement, phase = _subject(
            self.profile,
            "transfer.copy.shared-fragment.v1",
            **{"tl.work.request_bytes": 32768},
        )
        self.assertEqual(
            dict(shared.selector_fields)["tl.work.source_scope"],
            "dynamic_shared",
        )
        self.assertEqual(
            TileLangWorkloadCostOracle((requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(phase)
            .status,
            "complete",
        )

        tensor, requirement, phase = _subject(
            self.profile,
            "tensor.generic-transpose-a-true-b-false.fp16-accfp32.v1",
        )
        tensor_evidence = (
            TileLangWorkloadCostOracle((requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(phase)
            .evidence
        )
        self.assertIsNotNone(tensor_evidence)
        tensor_source = self.profile.source("tensor-transpose-a-bfalse-20260902")
        measured = json.loads(
            (PROFILE_PATH.parent / tensor_source.path).read_text(encoding="utf-8")
        )["profile"]["dependent_latency_s_per_iteration"]
        self.assertAlmostEqual(tensor_evidence.latency_s, measured)
        self.assertEqual(
            dict(tensor.validity)["operand_orientation"],
            "transpose_a_true_transpose_b_false",
        )

        reduction_pairs = (
            ("sum", True, 32, (64, 32)),
            ("sum", True, 128, (64, 64)),
            ("sum", True, 128, (32, 256)),
            ("sum", True, 128, (2, 4096)),
            ("sum", True, 128, (1, 8192)),
            ("sum", True, 256, (16, 256)),
            ("max", False, 128, (64, 64)),
            ("max", False, 256, (16, 256)),
            ("max", True, 128, (8, 512)),
        )
        for kind, clear, threads, shape in reduction_pairs:
            with self.subTest(
                reduction=kind, clear=clear, threads=threads, shape=shape
            ):
                calibration_id = f"reduction.{kind}{'-clear' if clear else ''}.fp32.v2"
                _model, requirement, phase = _subject(
                    self.profile,
                    calibration_id,
                    **{
                        "tl.work.domain_shape": shape,
                        "tl.topology.semantic_threads": threads,
                    },
                )
                resolution = TileLangWorkloadCostOracle(
                    (requirement,), self.profile, ENVIRONMENT
                ).try_resolve_evidence(phase)
                self.assertEqual(resolution.status, "complete")

    def test_reduction_held_out_shapes_match_cupti_and_clear_is_explicit(self):
        for kind in ("sum", "max"):
            with self.subTest(kind=kind):
                source_id = f"reduction-{kind}-32x128-heldout-20260901"
                _model, requirement, phase = _subject(
                    self.profile,
                    f"reduction.{kind}.fp32.v2",
                    **{"tl.work.domain_shape": (32, 128)},
                )
                evidence = (
                    TileLangWorkloadCostOracle(
                        (requirement,), self.profile, ENVIRONMENT
                    )
                    .try_resolve_evidence(phase)
                    .evidence
                )
                self.assertIsNotNone(evidence)
                source = self.profile.source(source_id)
                measured = json.loads(
                    (PROFILE_PATH.parent / source.path).read_text(encoding="utf-8")
                )["dependent_latency_s_per_iteration"]
                tolerance = dict(source.provenance)["relative_error_limit"]
                self.assertLessEqual(abs(evidence.latency_s / measured - 1), tolerance)

        _model, plain_requirement, plain_phase = _subject(
            self.profile,
            "reduction.sum.fp32.v2",
            **{"tl.work.domain_shape": (64, 128)},
        )
        _model, clear_requirement, clear_phase = _subject(
            self.profile,
            "reduction.sum-clear.fp32.v2",
            **{"tl.work.domain_shape": (64, 128)},
        )
        plain = (
            TileLangWorkloadCostOracle((plain_requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(plain_phase)
            .evidence
        )
        clear = (
            TileLangWorkloadCostOracle((clear_requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(clear_phase)
            .evidence
        )
        self.assertIsNotNone(plain)
        self.assertIsNotNone(clear)
        self.assertGreater(clear.latency_s, plain.latency_s)

    def test_wave_binding_changes_capacity_service_without_changing_key(self):
        _model, requirement, phase = _subject(
            self.profile, "transfer.tma.global-shared.v1"
        )
        oracle = TileLangWorkloadCostOracle((requirement,), self.profile, ENVIRONMENT)
        full = oracle.try_resolve_evidence(phase).evidence
        half_context = _OfficialContext(
            wave_kind="tail",
            physical_sm_count=132,
            logical_slot_count=132,
            active_physical_sms=66,
            active_logical_slots=66,
            resident_work_units_per_slot=1,
            work_units=66,
        )
        half = oracle.bind_context(half_context).try_resolve_evidence(phase).evidence
        self.assertIsNotNone(full)
        self.assertIsNotNone(half)
        self.assertAlmostEqual(
            half.resources[0].service_time_s / full.resources[0].service_time_s,
            0.5,
        )
        self.assertEqual(full.key_digest, half.key_digest)
        self.assertNotEqual(full.context_digest, half.context_digest)

    def test_transfer_completion_respects_clock_floor_but_service_stays_capacity(self):
        model, requirement, phase = _subject(
            self.profile,
            "transfer.copy.fragment-fragment.v1",
            **{"tl.work.request_bytes": 256},
        )
        evidence = (
            TileLangWorkloadCostOracle((requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(phase)
            .evidence
        )
        self.assertIsNotNone(evidence)
        floor = dict(model.parameters)["clock_period_s"]
        self.assertGreaterEqual(evidence.latency_s, floor)
        self.assertLess(evidence.resources[0].service_time_s, floor)
        self.assertEqual(evidence.latency_s, floor)

    def test_global_fragment_transfer_is_cupti_bound_and_exactly_selected(self):
        model, requirement, phase = _subject(
            self.profile,
            "transfer.copy.global-fragment.v1",
            **{"tl.work.request_bytes": 32768},
        )
        selectors = dict(model.selector_fields)
        self.assertEqual(selectors["tl.work.engine"], "copy")
        self.assertEqual(selectors["tl.work.source_scope"], "global")
        self.assertEqual(selectors["tl.work.target_scope"], "fragment")

        source = self.profile.source("global-fragment-stream-64x128-20260901")
        self.assertEqual(
            dict(source.provenance)["kind"], "local_workload_microbenchmark"
        )
        payload = json.loads(
            (PROFILE_PATH.parent / source.path).read_text(encoding="utf-8")
        )
        self.assertEqual(payload["timing_source"], "CUPTI activity")
        self.assertFalse(payload["key"]["stream_addresses_reused_within_launch"])
        self.assertTrue(payload["key"]["disjoint_slab_per_launch"])
        self.assertAlmostEqual(
            payload["raw_dependent_latency_s_per_iteration"]
            - payload["checksum_latency_s_per_iteration"],
            payload["transfer_latency_s_per_iteration"],
        )
        self.assertAlmostEqual(
            payload["key"]["request_bytes_per_iteration_per_cta"]
            * payload["key"]["sm_count"]
            / payload["transfer_latency_s_per_iteration"],
            payload["effective_device_bandwidth_bytes_per_s"],
        )
        self.assertGreater(payload["r_squared"], 0.999)

        evidence = (
            TileLangWorkloadCostOracle((requirement,), self.profile, ENVIRONMENT)
            .try_resolve_evidence(phase)
            .evidence
        )
        self.assertIsNotNone(evidence)
        self.assertEqual(evidence.calibration_id, model.calibration_id)
        expected_service = (
            32768
            * self.profile.physical_sm_count
            / payload["effective_device_bandwidth_bytes_per_s"]
        )
        self.assertAlmostEqual(evidence.resources[0].service_time_s, expected_service)

    def test_missing_model_is_partial_and_ambiguity_is_failed(self):
        _model, requirement, phase = _subject(
            self.profile, "pointwise.cuda.operation-mix.v1"
        )
        missing_profile = replace(self.profile, models=())
        missing = TileLangWorkloadCostOracle(
            (requirement,), missing_profile, ENVIRONMENT
        ).try_resolve_evidence(phase)
        self.assertEqual(missing.status, "partial")
        self.assertEqual(missing.diagnostics[0].code, "DAG_COST_CALIBRATION_MISSING")

        original = next(
            item
            for item in self.profile.models
            if item.calibration_id == "pointwise.cuda.operation-mix.v1"
        )
        duplicate = replace(
            original, calibration_id="pointwise.cuda.operation-mix.copy"
        )
        ambiguous_profile = replace(
            self.profile, models=self.profile.models + (duplicate,)
        )
        ambiguous = TileLangWorkloadCostOracle(
            (requirement,), ambiguous_profile, ENVIRONMENT
        ).try_resolve_evidence(phase)
        self.assertEqual(ambiguous.status, "failed")
        self.assertEqual(ambiguous.diagnostics[0].code, "DAG_COST_COMPOSITION_FAILED")

    def test_matched_but_malformed_model_fails_instead_of_looking_missing(self):
        _model, requirement, phase = _subject(
            self.profile, "pointwise.cuda.operation-mix.v1"
        )
        original = next(
            item
            for item in self.profile.models
            if item.calibration_id == "pointwise.cuda.operation-mix.v1"
        )
        malformed = replace(
            original,
            parameters=tuple(
                item for item in original.parameters if item[0] != "device_rates_per_s"
            ),
            parameter_projection=tuple(
                item
                for item in original.parameter_projection
                if item[0] != "device_rates_per_s"
            ),
        )
        profile = replace(
            self.profile,
            models=tuple(
                malformed if item is original else item for item in self.profile.models
            ),
        )
        resolution = TileLangWorkloadCostOracle(
            (requirement,), profile, ENVIRONMENT
        ).try_resolve_evidence(phase)
        self.assertEqual(resolution.status, "failed")
        self.assertEqual(resolution.diagnostics[0].code, "DAG_COST_COMPOSITION_FAILED")

    def test_official_work_mismatch_fails_closed(self):
        _model, requirement, phase = _subject(
            self.profile, "pointwise.cuda.operation-mix.v1"
        )
        mutations = {
            "kind": replace(phase.work, kind="reduction"),
            "flops": replace(phase.work, flops=phase.work.flops + 1),
            "bytes": replace(phase.work, bytes=phase.work.bytes + 1),
        }
        for name, work in mutations.items():
            with self.subTest(field=name):
                resolution = TileLangWorkloadCostOracle(
                    (requirement,), self.profile, ENVIRONMENT
                ).try_resolve_evidence(replace(phase, work=work))
                self.assertEqual(resolution.status, "failed")
                self.assertEqual(
                    resolution.diagnostics[0].code, "DAG_COST_WORK_MISMATCH"
                )

    def test_pointwise_dtype_validity_is_enforced_at_both_levels(self):
        for overrides in (
            {"tl.work.dtype": "float64"},
            {
                "tl.work.expression_signature": (
                    ("arithmetic", "tirx.add", "float64", 1),
                )
            },
        ):
            with self.subTest(overrides=overrides):
                _model, requirement, phase = _subject(
                    self.profile,
                    "pointwise.cuda.operation-mix.v1",
                    **overrides,
                )
                resolution = TileLangWorkloadCostOracle(
                    (requirement,), self.profile, ENVIRONMENT
                ).try_resolve_evidence(phase)
                self.assertEqual(resolution.status, "partial")
                self.assertEqual(
                    resolution.diagnostics[0].code,
                    "DAG_COST_CALIBRATION_MISSING",
                )

    def test_environment_and_context_contracts_are_enforced(self):
        _model, requirement, phase = _subject(
            self.profile, "pointwise.cuda.operation-mix.v1"
        )
        mismatches = {
            "target": replace(ENVIRONMENT, target_arch="sm_100a"),
            "clock": replace(ENVIRONMENT, sm_clock_mhz=1499),
            "version": replace(ENVIRONMENT, tilelang_version="0.2.0"),
            "sm_count": replace(ENVIRONMENT, physical_sm_count=131),
        }
        for name, environment in mismatches.items():
            with (
                self.subTest(environment=name),
                self.assertRaisesRegex(ValueError, "incompatible"),
            ):
                TileLangWorkloadCostOracle((requirement,), self.profile, environment)

        incomplete = replace(
            requirement, context_fields=requirement.context_fields[:-1]
        )
        resolution = TileLangWorkloadCostOracle(
            (incomplete,), self.profile, ENVIRONMENT
        ).try_resolve_evidence(phase)
        self.assertEqual(resolution.status, "failed")
        self.assertEqual(resolution.diagnostics[0].code, "DAG_COST_COMPOSITION_FAILED")

    def test_cost_module_does_not_import_legacy_graph_or_backend(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "tilesight_for_tilelang"
            / "lowering"
            / "costs.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("AnalysisPlanBundle", source)
        self.assertNotIn("tilesight_new_api_bridge", source)
        self.assertNotIn("semantic_extractor", source)


if __name__ == "__main__":
    unittest.main()
