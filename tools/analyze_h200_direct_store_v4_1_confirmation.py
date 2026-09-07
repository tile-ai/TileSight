"""Analyze the frozen direct-store v4.1 confirmation through TileSight."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import tilesight_for_tilelang.architecture as _adapter_architecture
import tilesight_for_tilelang.contracts as _adapter_contracts
import tilesight_for_tilelang.lowering.components as _adapter_components
import tilesight_for_tilelang.lowering.contracts as _adapter_lowering_contracts
import tilesight_for_tilelang.lowering.costs as _adapter_costs
import tilesight_for_tilelang.lowering.direct_access_cost as _adapter_direct_access_cost
import tilesight_for_tilelang.lowering.transfer_contracts as _adapter_transfer_contracts

if __package__:
    from tools.analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from tools.analyze_h200_transfer_formal_p3_v4 import (
        _admission_models,
        _admission_s,
        _bootstrap_bias,
        _metrics,
        _stream,
    )
    from tools.h200_direct_store_v4_1_inventory import (
        build_v4_1_artifacts,
        match_support_candidate,
        portable_text_sha256,
        validate_frozen_admission,
        validate_frozen_model_pack,
        validate_program_contract,
    )
    from tools.run_h200_transfer_calibration import _validate_resumed_result
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from analyze_h200_transfer_formal_p3_v4 import (
        _admission_models,
        _admission_s,
        _bootstrap_bias,
        _metrics,
        _stream,
    )
    from h200_direct_store_v4_1_inventory import (
        build_v4_1_artifacts,
        match_support_candidate,
        portable_text_sha256,
        validate_frozen_admission,
        validate_frozen_model_pack,
        validate_program_contract,
    )
    from run_h200_transfer_calibration import _validate_resumed_result
    from tileops_cupti_validation import file_sha256, stable_json_digest

from tilesight_for_tilelang.lowering.direct_access_cost import (
    DirectAccessPhaseBinding,
    H200DirectAccessCostProvider,
    load_direct_store_v4_pack,
)

_DIGEST = "a" * 64
_TILESIGHT_REVISION = "c8be8db3e0230cb739effeae01fc65a5fd981561"
_EXECUTED_ADAPTER_MODULES = {
    "direct_access_cost": _adapter_direct_access_cost,
    "work_cost_oracle": _adapter_costs,
    "work_component_router": _adapter_components,
    "direct_access_contracts": _adapter_transfer_contracts,
    "lowering_contracts": _adapter_lowering_contracts,
    "adapter_contracts": _adapter_contracts,
    "architecture_bridge": _adapter_architecture,
}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def validate_executed_adapter_modules(
    manifest: Mapping[str, Any], *, root: Path
) -> dict[str, dict[str, str]]:
    """Prove that imported adapter code is the preregistered repository code."""

    files = manifest["program_contract"]["files"]
    evidence = {}
    for contract_name, module in _EXECUTED_ADAPTER_MODULES.items():
        actual_path = Path(inspect.getfile(module)).resolve()
        expected_path = (root / files[contract_name]["path"]).resolve()
        if actual_path != expected_path:
            raise ValueError(
                f"executed adapter module {contract_name} came from {actual_path}, "
                f"not preregistered path {expected_path}"
            )
        actual_sha256 = portable_text_sha256(actual_path)
        expected_sha256 = files[contract_name]["sha256"]
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"executed adapter module {contract_name} differs from preregistration"
            )
        evidence[contract_name] = {
            "path": actual_path.as_posix(),
            "sha256": actual_sha256,
        }
    return evidence


@dataclass(frozen=True)
class _CandidateProvider(H200DirectAccessCostProvider):
    support_candidate: Mapping[str, Any]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "support_candidate", MappingProxyType(dict(self.support_candidate))
        )

    def _validate_domain(self, binding: DirectAccessPhaseBinding) -> None:
        stream = binding.stream
        stimulus = {
            "direction": stream.direction,
            "coalescing_policy": stream.coalescing_policy,
            "address_layout": "lane_major_contiguous_disjoint",
            "dependency_chain": "independent_accesses",
            "block_threads": self.block_threads,
            "requested_resident_ctas_per_sm": self.configured_residency,
            "participating_threads": stream.participating_threads,
            "semantic_access_bytes": stream.semantic_access_bytes,
            "total_logical_bytes_per_cta": stream.total_logical_bytes,
            "total_access_count": stream.total_access_count,
            "max_accesses_per_thread": stream.max_accesses_per_thread,
            "grid_ctas": self.total_work_units,
        }
        matched = match_support_candidate(self.support_candidate, stimulus)
        if matched is None or matched[1] != "v4.1-confirmation":
            raise ValueError("candidate provider rejected a non-confirmation workload")


def _provider(
    stimulus: Mapping[str, Any],
    pack: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> _CandidateProvider:
    logical_bytes = int(stimulus["total_logical_bytes_per_cta"])
    return _CandidateProvider(
        pack=pack,
        bindings=(
            DirectAccessPhaseBinding(
                phase_id="phase:store",
                stream=_stream(stimulus),
                physical_bytes_per_cta=math.ceil(logical_bytes / 128) * 128,
                memory_demand_digest=_DIGEST,
                memory_hierarchy_evidence_digests=("b" * 64,),
                shared_memory_evidence_digests=(),
                memory_capacity_digest="c" * 64,
            ),
        ),
        total_work_units=int(stimulus["grid_ctas"]),
        block_threads=int(stimulus["block_threads"]),
        configured_residency=int(stimulus["requested_resident_ctas_per_sm"]),
        support_candidate=candidate,
    )


class _CandidateTileSightModeler:
    """Use the official TileSight API with only candidate-domain admission changed."""

    def __init__(
        self,
        *,
        source_root: Path,
        pack: Mapping[str, Any],
        candidate: Mapping[str, Any],
        expected_work_profile: Mapping[str, Any],
    ) -> None:
        source_root = source_root.resolve()
        revision = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(source_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if revision != _TILESIGHT_REVISION or status:
            raise ValueError("TileSight source is not the frozen clean revision")
        sys.path.insert(0, str(source_root))
        import tilesight

        from tilesight_for_tilelang.architecture import make_tilesight_arch
        from tilesight_for_tilelang.lowering.costs import (
            WorkCostEnvironment,
            default_work_cost_profile_path,
            load_work_cost_profile,
        )

        module_path = Path(inspect.getfile(tilesight)).resolve()
        try:
            module_path.relative_to(source_root)
        except ValueError as error:
            raise ValueError(
                "imported TileSight is outside the frozen source"
            ) from error
        self.pack = pack
        self.candidate = candidate
        self.profile = load_work_cost_profile(default_work_cost_profile_path())
        if (
            self.profile.profile_id != expected_work_profile["profile_id"]
            or self.profile.profile_digest != expected_work_profile["profile_digest"]
            or portable_text_sha256(Path(self.profile.source_path))
            != expected_work_profile["file_sha256"]
        ):
            raise ValueError("loaded Work cost profile differs from preregistration")
        self.environment = WorkCostEnvironment(
            target_arch="sm_90a",
            gpu_name="NVIDIA H200",
            sm_clock_mhz=1500,
            clock_lock_state="locked",
            physical_sm_count=132,
            tilelang_version="0.1.12",
        )
        self.arch = make_tilesight_arch("h200", "microbench")
        self.source_root = source_root
        self.revision = revision
        self.module_path = module_path

    def __call__(self, stimulus: Mapping[str, Any]) -> dict[str, Any]:
        from tilesight.tilesight_new_api import (
            ActorIR,
            ExecutionDomain,
            KernelIR,
            LaunchIR,
            LoopRegion,
            NativeModelOptions,
            PeriodicAxisIR,
            PeriodicLoopIR,
            Phase,
            PhaseRegion,
            Work,
            model_native,
        )

        from tilesight_for_tilelang.lowering.contracts import CalibrationRequirement
        from tilesight_for_tilelang.lowering.costs import (
            TileLangWorkloadCostOracle,
            phase_cost_evidence_payload,
        )

        provider = _provider(stimulus, self.pack, self.candidate)
        threads = int(stimulus["block_threads"])
        grid = int(stimulus["grid_ctas"])
        residency = int(stimulus["requested_resident_ctas_per_sm"])
        logical_elements = int(stimulus["total_access_count"])
        signature = (("assignment", "store", "float32", 1),)
        key = {
            "tl.work.kind": "pointwise",
            "tl.work.has_sfu": False,
            "tl.work.flops": 0,
            "tl.work.bytes": 0,
            "tl.work.dtype": "float32",
            "tl.work.expression_signature": signature,
            "tl.work.logical_elements": logical_elements,
            "tl.topology.semantic_threads": threads,
            "tl.topology.pipeline_stages": 1,
            "tl.topology.dependency_pattern": "acyclic",
        }
        model = next(
            item
            for item in self.profile.models
            if item.calibration_id == "pointwise.cuda.operation-mix.v1"
        )
        contract = self.profile.context_contract(model.context_contract_id)
        requirement = CalibrationRequirement(
            phase_id="phase:store",
            component_id=model.component_id,
            calibration_key_fields=key,
            logical_resources=model.logical_resources,
            context_fields=(*contract.variable_fields, *contract.invariant_fields),
        )
        work = Work(
            "pointwise",
            flops=0,
            bytes=0,
            attrs=tuple(
                (name, value)
                for name, value in key.items()
                if name.startswith("tl.work.")
                and name not in {"tl.work.kind", "tl.work.flops", "tl.work.bytes"}
            ),
        )
        owner = "v4.1-direct-store-loop"
        phase = Phase("phase:store", "cta", owner, work)
        actor = ActorIR(
            "cta",
            None,
            (phase,),
            execution_scope="cta",
            execution_domain=ExecutionDomain("cta", 1, threads, "v4.1-store"),
        )
        loop = PeriodicLoopIR(
            "iteration", owner, 1, 1, (), (actor,), (), (), (), (), ()
        )
        launch = LaunchIR(
            "main", (grid,), (grid,), threads, (1,), residency, "static", (), (loop,)
        )
        kernel = KernelIR("v4.1-direct-store", (), (launch,))
        region = LoopRegion(
            "root",
            1,
            PhaseRegion(phase),
            periodic_axis=PeriodicAxisIR(
                loop_name="iteration", ii_mode="periodic_best"
            ),
        )
        oracle = TileLangWorkloadCostOracle(
            (requirement,),
            self.profile,
            self.environment,
            direct_access_cost_provider=provider,
        )
        result = model_native(
            kernel,
            region,
            self.arch,
            NativeModelOptions(
                resident_ctas_per_sm=residency,
                multi_cta_policy="resource_bound",
                kernel_launch_s=0.0,
                host_dispatch_s=0.0,
            ),
            oracle=oracle,
        )
        if not math.isclose(
            result.total_s, result.kernel_body_s, rel_tol=0.0, abs_tol=1e-18
        ):
            raise ValueError("candidate TileSight call contains host or launch time")
        evidence = tuple(
            item.evidence
            for item in oracle.audit_resolutions(estimate_scope="official_wave")
            if item.evidence is not None
        )
        if not evidence or any(
            item.calibration_id != "tilelang.phase-cost.compose.max.v2"
            for item in evidence
        ):
            raise ValueError("candidate call did not consume v4 phase composition")
        payloads = tuple(phase_cost_evidence_payload(item) for item in evidence)
        expected_calibrations = {
            "pointwise.cuda.operation-mix.v1",
            "h200.direct-store.local-completion.v4",
            "h200.direct-store.resource-service.v4",
        }
        if any(
            set(item.supporting_calibration_ids) != expected_calibrations
            or len(item.supporting_calibration_ids) != len(expected_calibrations)
            for item in evidence
        ):
            raise ValueError("candidate phase evidence cost owners are not exact")
        if any(
            "base_compute_and_direct_store_overlap"
            not in item.local_completion.assumptions
            for item in evidence
            if item.local_completion is not None
        ):
            raise ValueError("candidate phase evidence lost max-overlap composition")
        parameters = dict(model.parameters)
        lane_span = math.ceil(logical_elements / threads)
        scalar_lane_latency_s = max(
            float(parameters["startup_s"])
            + lane_span
            * float(dict(parameters["cta_latency_s_per_lane_op"])["assignment"]),
            float(parameters["clock_period_s"]),
        )
        direct_local_s = provider._local_completion_s(provider.bindings[0])
        owner_audits = []
        for item in evidence:
            resources = {resource.resource: resource for resource in item.resources}
            if len(resources) != len(item.resources) or set(resources) != {
                "scalar_cuda",
                "memory.ddr",
            }:
                raise ValueError("candidate phase resource owners are not unique")
            base_latency_s = max(
                scalar_lane_latency_s,
                resources["scalar_cuda"].service_time_s,
            )
            expected_local_s = max(base_latency_s, direct_local_s)
            expected_phase_s = max(
                expected_local_s,
                *(
                    resource.offset_s + resource.service_time_s
                    for resource in item.resources
                ),
            )
            owner_audit = {
                "scalar_store_issue_latency_s": base_latency_s,
                "direct_cta_local_completion_s": direct_local_s,
                "composed_local_completion_s": item.local_completion.latency_s,
                "expected_composed_local_completion_s": expected_local_s,
                "phase_latency_s": item.latency_s,
                "expected_phase_latency_s": expected_phase_s,
                "exact_calibration_owners": True,
                "unique_resource_owners": True,
                "composition_matches": math.isclose(
                    item.local_completion.latency_s,
                    expected_local_s,
                    rel_tol=0.0,
                    abs_tol=1e-18,
                )
                and math.isclose(
                    item.latency_s,
                    expected_phase_s,
                    rel_tol=0.0,
                    abs_tol=1e-18,
                ),
            }
            if not owner_audit["composition_matches"]:
                raise ValueError(
                    "candidate phase cost does not match owner composition"
                )
            owner_audits.append(owner_audit)
        return {
            "body_s": float(result.kernel_body_s),
            "waves": int(result.grid.waves),
            "full_waves": int(result.grid.full_waves),
            "tail_work_units": int(result.grid.tail_work_units),
            "phase_cost_evidence": payloads,
            "cost_owner_audit": owner_audits,
        }

    def evidence(self) -> dict[str, Any]:
        return {
            "tilesight_source_root": self.source_root.as_posix(),
            "tilesight_revision": self.revision,
            "tilesight_module": self.module_path.as_posix(),
            "work_profile_id": self.profile.profile_id,
            "work_profile_digest": self.profile.profile_digest,
            "formal_entry": "TileLangWorkloadCostOracle -> TileSight model_native",
            "candidate_domain_override_only": True,
        }


def _load_results(
    *,
    manifest: Mapping[str, Any],
    pack_path: Path,
    index_paths: Sequence[Path],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    expected = {case["case_id"]: case for case in manifest["cases"]}
    results: dict[tuple[str, str], dict[str, Any]] = {}
    sources = []
    for index_path in index_paths:
        index = _read(index_path)
        run = _read(index_path.parent / "run-identity.json")
        compilation = _read(index_path.parent / "compilation.json")
        _validate_digest(index, "index_digest", "v4.1 results index")
        _validate_digest(run, "run_identity_digest", "v4.1 run identity")
        _validate_digest(compilation, "compilation_digest", "v4.1 compilation")
        if (
            index.get("dataset_role") != manifest["role"]
            or index.get("fit_allowed") is not False
            or run.get("dataset_role") != manifest["role"]
        ):
            raise ValueError("v4.1 result role drifted")
        if (
            index.get("inventory_digest") != manifest["inventory_digest"]
            or run.get("inventory_digest") != manifest["inventory_digest"]
        ):
            raise ValueError("v4.1 inventory identity drifted")
        if index.get("model_pack_sha256") != portable_text_sha256(pack_path) or run.get(
            "model_pack_sha256"
        ) != portable_text_sha256(pack_path):
            raise ValueError("v4.1 run is not bound to the frozen v4 pack")
        if index.get("run_identity_digest") != run["run_identity_digest"]:
            raise ValueError("v4.1 index/run identity mismatch")
        if (
            run.get("program_contract_digest")
            != manifest["program_contract"]["program_contract_digest"]
        ):
            raise ValueError("v4.1 run/program contract mismatch")
        if run.get("compilation_digest") != compilation["compilation_digest"]:
            raise ValueError("v4.1 run/compilation identity mismatch")
        if run.get("target") != manifest["target"]:
            raise ValueError("v4.1 run target drifted")
        binary = index_path.parent / "h200-transfer-calibration-control"
        sass = index_path.parent / "h200-transfer-calibration-control.sass"
        source_evidence = index_path.parent / str(
            compilation.get("cuda_source_evidence_filename", "")
        )
        if not source_evidence.is_file() or compilation.get(
            "cuda_source_sha256"
        ) != file_sha256(source_evidence):
            raise ValueError("v4.1 raw compilation source evidence drifted")
        canonical_source_sha256 = portable_text_sha256(source_evidence)
        if (
            compilation.get("cuda_source_canonical_sha256") != canonical_source_sha256
            or canonical_source_sha256
            != manifest["program_contract"]["files"]["cuda_source"]["sha256"]
        ):
            raise ValueError("v4.1 canonical compilation source drifted")
        if compilation.get("binary_sha256") != file_sha256(binary):
            raise ValueError("v4.1 binary evidence drifted")
        if compilation.get("sass_sha256") != file_sha256(sass):
            raise ValueError("v4.1 SASS evidence drifted")
        gpu_label = str(run["gpu_label"])
        expected_replication = (
            f"environment_sentinel_{gpu_label}"
            if manifest["role"] == "v4_1_environment_sentinel"
            else f"accuracy_{gpu_label}"
        )
        if (
            gpu_label not in {"gpu_a", "gpu_b"}
            or index.get("gpu_label") != gpu_label
            or run.get("replication_label") != expected_replication
        ):
            raise ValueError("v4.1 GPU or replication label drifted")
        indexed = {item["case_id"]: item["result_digest"] for item in index["results"]}
        if len(indexed) != len(index["results"]) or indexed.keys() != set(
            run["case_ids"]
        ):
            raise ValueError("v4.1 partition case inventory drifted")
        if index.get("result_count") != len(indexed):
            raise ValueError("v4.1 result index count drifted")
        actual_observation_count = 0
        for case_id in run["case_ids"]:
            if case_id not in expected or (case_id, gpu_label) in results:
                raise ValueError("v4.1 partitions overlap or contain an unknown case")
            case = expected[case_id]
            if (
                manifest["role"] == "v4_1_confirmation"
                and case["execution_assignment"]["gpu_label"] != gpu_label
            ):
                raise ValueError("v4.1 accuracy case ran on the wrong GPU label")
            case_dir = index_path.parent / case_id.replace(".", "-")
            result = _read(case_dir / "result.json")
            _validate_resumed_result(
                result,
                case=case,
                case_dir=case_dir,
                run_digest=run["run_identity_digest"],
            )
            if indexed[case_id] != result["result_digest"]:
                raise ValueError("v4.1 indexed result digest drifted")
            if result.get("gpu_uuid") != run["gpu_uuid"]:
                raise ValueError("v4.1 result GPU UUID differs from its run")
            if result.get("replication_label") != run["replication_label"]:
                raise ValueError(
                    "v4.1 result replication identity differs from its run"
                )
            raw = result["raw_observation_tuples"]
            expected_repetitions = int(
                manifest["capture_contract"]["measurement_repetitions"]
            )
            if len(raw) != expected_repetitions:
                raise ValueError(
                    f"v4.1 case {case_id} has {len(raw)} observations; "
                    f"expected {expected_repetitions}"
                )
            actual_observation_count += len(raw)
            for repetition, observation in enumerate(raw):
                identity = {
                    "stimulus_digest": case["stimulus"]["stimulus_digest"],
                    "dataset_role": case["role"],
                    "gpu_uuid": run["gpu_uuid"],
                    "replication_label": run["replication_label"],
                    "repetition": repetition,
                    "run_identity_digest": run["run_identity_digest"],
                }
                if observation.get("repetition") != repetition or observation.get(
                    "observation_identity_digest"
                ) != stable_json_digest(identity):
                    raise ValueError("v4.1 observation identity drifted")
            results[(case_id, gpu_label)] = result
        if index.get("observation_count") != actual_observation_count:
            raise ValueError("v4.1 observation index count drifted")
        sources.append(
            {
                "index_path": index_path.as_posix(),
                "index_sha256": file_sha256(index_path),
                "index_digest": index["index_digest"],
                "run_identity_digest": run["run_identity_digest"],
                "compilation_digest": compilation["compilation_digest"],
                "gpu_label": gpu_label,
                "gpu_uuid": run["gpu_uuid"],
            }
        )
    return results, sources


def _sentinel_gate(
    *,
    manifest: Mapping[str, Any],
    results: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    threshold = float(
        manifest["execution_contract"]["sentinel_maximum_relative_difference"]
    )
    rows = []
    for case in manifest["cases"]:
        summaries = {}
        for gpu_label in ("gpu_a", "gpu_b"):
            result = results[(case["case_id"], gpu_label)]
            summaries[gpu_label] = {
                "zero_median_s": float(result["zero_measurement"]["median_s"]),
                "store_median_s": float(result["store_measurement"]["median_s"]),
            }

        zero_left = summaries["gpu_a"]["zero_median_s"]
        zero_right = summaries["gpu_b"]["zero_median_s"]
        store_left = summaries["gpu_a"]["store_median_s"]
        store_right = summaries["gpu_b"]["store_median_s"]
        zero_difference = abs(zero_left - zero_right) / ((zero_left + zero_right) / 2)
        store_difference = abs(store_left - store_right) / (
            (store_left + store_right) / 2
        )
        rows.append(
            {
                "case_id": case["case_id"],
                "stimulus": case["stimulus"],
                "by_gpu": summaries,
                "zero_relative_difference": zero_difference,
                "store_relative_difference": store_difference,
                "within_10_percent": max(zero_difference, store_difference)
                <= threshold,
            }
        )
    gate = {
        "case_count": len(rows),
        "maximum_zero_relative_difference": max(
            row["zero_relative_difference"] for row in rows
        ),
        "maximum_store_relative_difference": max(
            row["store_relative_difference"] for row in rows
        ),
        "all_within_10_percent": all(row["within_10_percent"] for row in rows),
    }
    return gate, rows


def _gpu_identity_gate(
    confirmation_sources: Sequence[Mapping[str, Any]],
    sentinel_sources: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_label: dict[str, set[str]] = defaultdict(set)
    roles_by_label: dict[str, set[str]] = defaultdict(set)
    for role, sources in (
        ("confirmation", confirmation_sources),
        ("sentinel", sentinel_sources),
    ):
        for source in sources:
            label = str(source["gpu_label"])
            by_label[label].add(str(source["gpu_uuid"]))
            roles_by_label[label].add(role)
    if set(by_label) != {"gpu_a", "gpu_b"}:
        raise ValueError("v4.1 GPU labels are incomplete")
    if any(len(values) != 1 for values in by_label.values()):
        raise ValueError("one v4.1 GPU label maps to multiple UUIDs")
    if any(
        values != {"confirmation", "sentinel"} for values in roles_by_label.values()
    ):
        raise ValueError("v4.1 GPU label is not shared across both datasets")
    resolved = {label: next(iter(values)) for label, values in by_label.items()}
    if resolved["gpu_a"] == resolved["gpu_b"]:
        raise ValueError("v4.1 GPU labels refer to the same physical GPU")
    return {
        "label_to_uuid": resolved,
        "labels_are_distinct_physical_gpus": True,
        "label_is_stable_across_partitions_and_datasets": True,
    }


def compose_cupti_kernel_s(
    *, body_s: float, admission_s: float, admission_enabled: bool
) -> float:
    """Compose the externally owned admission term exactly once."""

    if not math.isfinite(body_s) or body_s <= 0:
        raise ValueError("TileSight body must be positive and finite")
    if not math.isfinite(admission_s) or admission_s < 0:
        raise ValueError("device admission must be non-negative and finite")
    return body_s + admission_s if admission_enabled else body_s


def paired_body_diagnostic(body_s: float, observed_body_s: float) -> dict[str, Any]:
    """Return a non-gating paired-body diagnostic without unsafe division."""

    value: dict[str, Any] = {
        "cupti_paired_body_median_s": observed_body_s,
        "paired_body_diagnostic_status": (
            "available" if observed_body_s > 0 else "non_positive_difference"
        ),
    }
    if observed_body_s > 0:
        value["paired_signed_relative_error"] = (
            body_s - observed_body_s
        ) / observed_body_s
    return value


def analyze(
    *,
    support_candidate: Mapping[str, Any],
    confirmation_manifest: Mapping[str, Any],
    sentinel_manifest: Mapping[str, Any],
    pack_path: Path,
    admission_path: Path,
    confirmation_index_paths: Sequence[Path],
    sentinel_index_paths: Sequence[Path],
    tilesight_source_root: Path,
) -> dict[str, Any]:
    expected = build_v4_1_artifacts()
    if support_candidate != expected["support_candidate"]:
        raise ValueError("v4.1 support candidate differs from frozen builder")
    if confirmation_manifest != expected["confirmation"]:
        raise ValueError("v4.1 confirmation differs from frozen builder")
    if sentinel_manifest != expected["sentinel"]:
        raise ValueError("v4.1 sentinel differs from frozen builder")
    validate_program_contract(confirmation_manifest)
    validate_program_contract(sentinel_manifest)
    adapter_module_evidence = validate_executed_adapter_modules(
        confirmation_manifest, root=Path(__file__).resolve().parents[1]
    )
    validate_frozen_model_pack(confirmation_manifest, pack_path)
    validate_frozen_model_pack(sentinel_manifest, pack_path)
    admission = validate_frozen_admission(confirmation_manifest, admission_path)
    validate_frozen_admission(sentinel_manifest, admission_path)
    pack = load_direct_store_v4_pack(pack_path)
    admission_models = _admission_models(admission, confirmation_manifest["target"])
    confirmation_results, confirmation_sources = _load_results(
        manifest=confirmation_manifest,
        pack_path=pack_path,
        index_paths=confirmation_index_paths,
    )
    sentinel_results, sentinel_sources = _load_results(
        manifest=sentinel_manifest,
        pack_path=pack_path,
        index_paths=sentinel_index_paths,
    )
    expected_confirmation_keys = {
        (case["case_id"], case["execution_assignment"]["gpu_label"])
        for case in confirmation_manifest["cases"]
    }
    expected_sentinel_keys = {
        (case["case_id"], gpu_label)
        for case in sentinel_manifest["cases"]
        for gpu_label in ("gpu_a", "gpu_b")
    }
    if set(confirmation_results) != expected_confirmation_keys:
        raise ValueError("v4.1 confirmation result union is incomplete")
    if set(sentinel_results) != expected_sentinel_keys:
        raise ValueError("v4.1 sentinel result union is incomplete")
    gpu_identity = _gpu_identity_gate(confirmation_sources, sentinel_sources)

    sentinel_gate, sentinel_rows = _sentinel_gate(
        manifest=sentinel_manifest, results=sentinel_results
    )
    modeler = _CandidateTileSightModeler(
        source_root=tilesight_source_root,
        pack=pack,
        candidate=support_candidate,
        expected_work_profile=confirmation_manifest["frozen_inputs"]["work_profile"],
    )
    rows = []
    observation_ids = set()
    for case in confirmation_manifest["cases"]:
        key = (case["case_id"], case["execution_assignment"]["gpu_label"])
        result = confirmation_results[key]
        raw = result["raw_observation_tuples"]
        for item in raw:
            identity = item["observation_identity_digest"]
            if identity in observation_ids:
                raise ValueError("v4.1 confirmation observation is duplicated")
            observation_ids.add(identity)
        summary = summarize_raw_pairs(raw)
        stimulus = case["stimulus"]
        modeled = modeler(stimulus)
        body_s = float(modeled["body_s"])
        admission_s = _admission_s(stimulus, admission_models)
        observed_kernel_s = float(result["store_measurement"]["median_s"])
        observed_body_s = float(summary["paired_delta_median_s"])
        predicted_kernel_s = compose_cupti_kernel_s(
            body_s=body_s,
            admission_s=admission_s,
            admission_enabled=True,
        )
        row = {
            "case_id": case["case_id"],
            "stimulus": stimulus,
            "gpu_label": key[1],
            "raw_observation_tuples": raw,
            "cupti_zero_median_s": float(result["zero_measurement"]["median_s"]),
            "cupti_store_median_s": observed_kernel_s,
            "formal_tilesight_body_s": body_s,
            "admission_v2_s": admission_s,
            "predicted_cupti_kernel_s": predicted_kernel_s,
            "admission_disabled_prediction_s": compose_cupti_kernel_s(
                body_s=body_s,
                admission_s=admission_s,
                admission_enabled=False,
            ),
            "product_signed_relative_error": (predicted_kernel_s - observed_kernel_s)
            / observed_kernel_s,
            "formal_tilesight_grid": {
                name: modeled[name]
                for name in ("waves", "full_waves", "tail_work_units")
            },
            "phase_cost_evidence": modeled["phase_cost_evidence"],
            "cost_owner_audit": modeled["cost_owner_audit"],
            **paired_body_diagnostic(body_s, observed_body_s),
        }
        rows.append(row)
    if len(observation_ids) != 60 * 20:
        raise ValueError("v4.1 confirmation observation union is incomplete")

    product = _metrics(rows, "product_signed_relative_error")
    paired_available = [
        row for row in rows if row["paired_body_diagnostic_status"] == "available"
    ]
    paired = (
        _metrics(paired_available, "paired_signed_relative_error")
        if paired_available
        else {
            "case_count": 0,
            "median_absolute_relative_error": None,
            "mean_absolute_relative_error": None,
            "maximum_absolute_relative_error": None,
            "over_25_percent_count": None,
            "all_within_25_percent": None,
        }
    )
    paired["unavailable_non_positive_difference_count"] = len(rows) - len(
        paired_available
    )
    by_domain = {}
    for residency, threads in sorted(
        {
            (
                int(row["stimulus"]["requested_resident_ctas_per_sm"]),
                int(row["stimulus"]["block_threads"]),
            )
            for row in rows
        }
    ):
        selected = [
            row
            for row in rows
            if (
                int(row["stimulus"]["requested_resident_ctas_per_sm"]),
                int(row["stimulus"]["block_threads"]),
            )
            == (residency, threads)
        ]
        by_domain[f"r{residency}.t{threads}"] = _metrics(
            selected, "product_signed_relative_error"
        )
    by_payload = {
        str(payload): _metrics(
            [
                row
                for row in rows
                if int(row["stimulus"]["total_logical_bytes_per_cta"]) == payload
            ],
            "product_signed_relative_error",
        )
        for payload in sorted(
            {int(row["stimulus"]["total_logical_bytes_per_cta"]) for row in rows}
        )
    }
    bootstrap = _bootstrap_bias(
        rows,
        draws=10_000,
        seed=int(str(confirmation_manifest["inventory_digest"])[:16], 16),
    )
    product_intervals = (
        bootstrap["aggregate"]["product_median_signed_relative_error_95"],
        *(
            item["product_median_signed_relative_error_95"]
            for item in bootstrap["by_payload_bytes_per_cta"].values()
        ),
    )
    bias_passed = all(
        interval[0] >= -0.125 and interval[1] <= 0.125 for interval in product_intervals
    )
    accuracy_passed = (
        product["all_within_25_percent"]
        and all(item["all_within_25_percent"] for item in by_domain.values())
        and all(item["all_within_25_percent"] for item in by_payload.values())
        and bias_passed
    )
    owner_passed = all(
        math.isclose(
            row["admission_disabled_prediction_s"],
            row["formal_tilesight_body_s"],
            rel_tol=0.0,
            abs_tol=1e-18,
        )
        and all(
            evidence["calibration_id"] == "tilelang.phase-cost.compose.max.v2"
            and "base_compute_and_direct_store_overlap"
            in evidence["local_completion"]["assumptions"]
            for evidence in row["phase_cost_evidence"]
        )
        and all(
            audit["exact_calibration_owners"]
            and audit["unique_resource_owners"]
            and audit["composition_matches"]
            for audit in row["cost_owner_audit"]
        )
        for row in rows
    )
    passed = sentinel_gate["all_within_10_percent"] and accuracy_passed and owner_passed
    report = {
        "schema_version": "h200-direct-store-v4.1-confirmation-report/v1",
        "status": "pass" if passed else "fail",
        "fit_allowed": False,
        "fresh_confirmation_used_for_fit": False,
        "support_candidate_digest": support_candidate["candidate_digest"],
        "model_pack_digest": pack["pack_digest"],
        "admission_analysis_digest": admission["analysis_digest"],
        "confirmation_inventory_digest": confirmation_manifest["inventory_digest"],
        "sentinel_inventory_digest": sentinel_manifest["inventory_digest"],
        "case_count": len(rows),
        "observation_count": len(observation_ids),
        "metrics": {
            "product_kernel": product,
            "paired_body_diagnostic_only": paired,
            "product_by_physical_domain": by_domain,
            "product_by_payload_bytes_per_cta": by_payload,
            "signed_error_bootstrap": bootstrap,
            "cross_gpu_sentinel": sentinel_gate,
            "gpu_identity": gpu_identity,
        },
        "gate": {
            "cross_gpu_environment_consistent": sentinel_gate["all_within_10_percent"],
            "all_60_product_cases_within_25_percent": accuracy_passed,
            "product_bias_intervals_within_12_5_percent": bias_passed,
            "cost_owner_and_kernel_composition_contract_passed": owner_passed,
            "paired_body_is_non_gating": True,
            "whole_candidate_may_promote": passed,
            "shrink_after_reveal_allowed": False,
        },
        "cost_owner_matrix": confirmation_manifest["cost_owner_matrix"],
        "measurement_sources": {
            "confirmation": confirmation_sources,
            "sentinel": sentinel_sources,
        },
        "formal_model_source": modeler.evidence(),
        "executed_adapter_modules": adapter_module_evidence,
        "analyzer_source_sha256": portable_text_sha256(Path(__file__)),
        "sentinel_rows": sentinel_rows,
        "rows": rows,
    }
    report["report_digest"] = stable_json_digest(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--support-candidate", type=Path, required=True)
    parser.add_argument("--confirmation-manifest", type=Path, required=True)
    parser.add_argument("--sentinel-manifest", type=Path, required=True)
    parser.add_argument("--model-pack", type=Path, required=True)
    parser.add_argument("--admission-analysis", type=Path, required=True)
    parser.add_argument("--tilesight-source-root", type=Path, required=True)
    parser.add_argument(
        "--confirmation-results-index", type=Path, action="append", required=True
    )
    parser.add_argument(
        "--sentinel-results-index", type=Path, action="append", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = analyze(
        support_candidate=_read(arguments.support_candidate),
        confirmation_manifest=_read(arguments.confirmation_manifest),
        sentinel_manifest=_read(arguments.sentinel_manifest),
        pack_path=arguments.model_pack,
        admission_path=arguments.admission_analysis,
        confirmation_index_paths=arguments.confirmation_results_index,
        sentinel_index_paths=arguments.sentinel_results_index,
        tilesight_source_root=arguments.tilesight_source_root,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
