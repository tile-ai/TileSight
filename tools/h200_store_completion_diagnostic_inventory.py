"""Freeze the H200 ordinary-store completion discrimination experiment."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import TARGET
    from tools.h200_direct_store_v4_1_inventory import portable_text_sha256
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from h200_admission_split import TARGET
    from h200_direct_store_v4_1_inventory import portable_text_sha256
    from tileops_cupti_validation import stable_json_digest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path("docs/manifests/h200-store-completion-diagnostic-v1.json")
PLAN_PATH = Path("docs/h200-direct-store-v4_1-outcome-and-v4_2-plan-cn.md")
CUDA_SOURCE_PATH = Path("experiments/drivers/h200_store_completion_diagnostic.cu")
RUNNER_PATH = Path("tools/run_h200_store_completion_diagnostic.py")
ANALYZER_PATH = Path("tools/analyze_h200_store_completion_diagnostic.py")
BUILDER_PATH = Path("tools/h200_store_completion_diagnostic_inventory.py")
DEPENDENCY_PATHS = {
    "portable_hash_contract": Path("tools/h200_direct_store_v4_1_inventory.py"),
    "transfer_sass_contract": Path("tools/h200_transfer_calibration_contract.py"),
    "admission_contract": Path("tools/h200_admission_split.py"),
    "gpu_isolation_runner": Path("tools/run_h200_admission_split.py"),
    "gpu_monitor": Path("tools/run_tileops_model_cupti_validation.py"),
    "cupti_parser": Path("tools/tileops_cupti_validation.py"),
}

GPU_ASSIGNMENTS = {
    "gpu_a": "GPU-777ba55d-d138-d53a-4036-ffeba650c10f",
    "gpu_b": "GPU-3a3112ff-837c-3b87-38d1-cb203d656589",
}
CONTROLS = (
    "default-store",
    "zero-store",
    "drain-only",
    "terminal-drain-proxy",
)
WORKSET_BYTES = (16 * 1024**2, 48 * 1024**2, 80 * 1024**2, 160 * 1024**2)
L2_CAPACITY_BYTES = 50 * 1024**2
BYTES_PER_CTA = 4096
BLOCK_THREADS = 128
RESIDENCY = 16
ACCESS_BYTES = 4
DRAIN_BYTES = 2 * L2_CAPACITY_BYTES
PRECONDITION_BYTES = 2 * L2_CAPACITY_BYTES
WARMUP_REPETITIONS = 0
DURATION_REPETITIONS = 20
COUNTER_REPETITIONS = 1
OUTPUT_BUDGET_BYTES = 16 * 1024**3
FREE_MEMORY_RESERVE_BYTES = 16 * 1024**3
COUNTER_METRICS = (
    "lts__t_sectors_op_write.sum",
    "dram__sectors_write.sum",
)
COUNTER_SECTOR_BYTES = 32
HOST_QUIESCENCE_MS = 100


def _program_contract(root: Path) -> dict[str, Any]:
    paths = {
        "cuda_source": CUDA_SOURCE_PATH,
        "runner": RUNNER_PATH,
        "analyzer": ANALYZER_PATH,
        "builder": BUILDER_PATH,
        **DEPENDENCY_PATHS,
    }
    files = {
        name: {
            "path": path.as_posix(),
            "canonical_sha256": portable_text_sha256(root / path),
        }
        for name, path in paths.items()
    }
    external_tools = {
        "nsys_version": "2025.6.3",
        "ncu_version": "2026.1.1.0",
        "ncu_chip": "gh100",
        "nvcc_version_contains": "release 13.2, V13.2.78",
    }
    payload = {"files": files, "external_tools": external_tools}
    return {**payload, "program_contract_digest": stable_json_digest(payload)}


def _walk_json(value: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def historical_stimulus_evidence(root: Path = ROOT) -> dict[str, Any]:
    """Summarize every pre-existing recorded stimulus digest."""

    paths = sorted(
        path
        for directory in (
            root / "calibration_packs",
            root / "docs" / "manifests",
            root / "docs" / "validation",
        )
        if directory.is_dir()
        for path in directory.rglob("*.json")
        if path.resolve() != (root / MANIFEST_PATH).resolve()
    )
    digests: set[str] = set()
    sources: list[dict[str, Any]] = []
    for path in paths:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        found = {
            item["stimulus_digest"]
            for item in _walk_json(value)
            if isinstance(item.get("stimulus_digest"), str)
        }
        if found:
            digests.update(found)
            sources.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "canonical_sha256": portable_text_sha256(path),
                    "stimulus_digest_count": len(found),
                }
            )
    return {
        "source_count": len(sources),
        "stimulus_digest_count": len(digests),
        "stimulus_digest_set_digest": stable_json_digest(sorted(digests)),
        "sources": sources,
        "digests": frozenset(digests),
    }


def _stimulus(
    *, program_contract_digest: str, control: str, workset_bytes: int
) -> dict[str, Any]:
    if control not in CONTROLS:
        raise ValueError(f"unsupported completion control: {control}")
    if workset_bytes % BYTES_PER_CTA:
        raise ValueError("workset must be exactly divisible by bytes per CTA")
    total_access_count = BYTES_PER_CTA // ACCESS_BYTES
    payload = {
        "schema_version": "h200-store-completion-stimulus/v1",
        "target": TARGET,
        "program_contract_digest": program_contract_digest,
        "control": control,
        "direction": "write",
        "dependency_chain": (
            "store_then_dependency_preserving_eviction"
            if control == "terminal-drain-proxy"
            else "independent_accesses"
        ),
        "address_layout": "lane_major_contiguous_disjoint",
        "block_threads": BLOCK_THREADS,
        "participating_threads": BLOCK_THREADS,
        "semantic_access_bytes": ACCESS_BYTES,
        "total_access_count": total_access_count,
        "max_accesses_per_thread": total_access_count // BLOCK_THREADS,
        "total_logical_bytes_per_cta": BYTES_PER_CTA,
        "grid_ctas": workset_bytes // BYTES_PER_CTA,
        "requested_resident_ctas_per_sm": RESIDENCY,
        "logical_store_workset_bytes": workset_bytes,
        "modeled_l2_capacity_bytes": L2_CAPACITY_BYTES,
        "drain_stream_bytes": (
            DRAIN_BYTES
            if control in ("drain-only", "terminal-drain-proxy")
            else 0
        ),
    }
    digest = stable_json_digest(payload)
    return {
        **payload,
        "stimulus_digest": digest,
        "stimulus_id": f"stimulus.{digest[:24]}",
    }


def _case(ordinal: int, stimulus: Mapping[str, Any]) -> dict[str, Any]:
    launches = WARMUP_REPETITIONS + DURATION_REPETITIONS
    store_allocation = int(stimulus["logical_store_workset_bytes"]) * launches
    drain_allocation = int(stimulus["drain_stream_bytes"]) * launches
    payload = {
        "schema_version": "h200-store-completion-case/v1",
        "case_id": f"h200.store-completion.diagnostic.{ordinal:03d}",
        "role": "mechanism_discrimination_only",
        "fit_allowed": False,
        "stimulus": dict(stimulus),
        "duration_allocation_bytes": (
            store_allocation + drain_allocation + PRECONDITION_BYTES
        ),
    }
    return {**payload, "case_spec_digest": stable_json_digest(payload)}


def build_manifest(root: Path = ROOT) -> dict[str, Any]:
    program = _program_contract(root)
    history = historical_stimulus_evidence(root)
    cases: list[dict[str, Any]] = []
    for workset_bytes in WORKSET_BYTES:
        for control in CONTROLS:
            cases.append(
                _case(
                    len(cases),
                    _stimulus(
                        program_contract_digest=program["program_contract_digest"],
                        control=control,
                        workset_bytes=workset_bytes,
                    ),
                )
            )
    new_digests = {case["stimulus"]["stimulus_digest"] for case in cases}
    overlap = sorted(new_digests & history["digests"])
    if overlap:
        raise ValueError(f"diagnostic stimuli overlap historical evidence: {overlap}")
    if len(new_digests) != len(cases):
        raise ValueError("diagnostic stimulus identities are not unique")
    history_payload = {key: value for key, value in history.items() if key != "digests"}
    payload = {
        "schema_version": "h200-store-completion-diagnostic/v1",
        "role": "mechanism_discrimination_only",
        "status": "preregistered_before_measurement",
        "frozen_before_measurement": True,
        "fit_allowed": False,
        "decision_use": "accept_reject_or_unresolved_completion_policy_only",
        "plan": {
            "path": PLAN_PATH.as_posix(),
            "canonical_sha256": portable_text_sha256(root / PLAN_PATH),
        },
        "target": TARGET,
        "device_contract": {
            "gpu_assignments": GPU_ASSIGNMENTS,
            "identity_authority": "gpu_uuid",
            "both_gpus_run_every_case": True,
            "sm_clock_mhz": 1500,
            "memory_clock_mhz": 3201,
            "foreign_compute_processes_allowed": False,
        },
        "program_contract": program,
        "capture_contract": {
            "duration_source": "Nsight Systems CUPTI kernel activity",
            "duration_warmup_repetitions": WARMUP_REPETITIONS,
            "duration_measurement_repetitions": DURATION_REPETITIONS,
            "counter_source": "Nsight Compute raw metrics",
            "counter_repetitions": COUNTER_REPETITIONS,
            "counter_metrics": list(COUNTER_METRICS),
            "counter_sector_bytes": COUNTER_SECTOR_BYTES,
            "counter_replay_mode": "application",
            "counter_cache_control": "none",
            "counter_clock_control": "none",
            "counter_timing_is_ground_truth": False,
            "cuda_events_used": False,
            "per_observation_precondition": "clean_read_stream_larger_than_l2",
            "precondition_completion_fence": "cudaDeviceSynchronize",
            "host_quiescence_ms_per_observation": HOST_QUIESCENCE_MS,
            "target_warmup_forbidden": True,
            "sequence_duration_definition": "store_start_to_drain_end_elapsed",
        },
        "memory_contract": {
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "free_memory_reserve_bytes": FREE_MEMORY_RESERVE_BYTES,
            "modeled_l2_capacity_bytes": L2_CAPACITY_BYTES,
            "drain_stream_bytes": DRAIN_BYTES,
            "precondition_stream_bytes": PRECONDITION_BYTES,
            "precondition_initialization": "host_roundtrip_before_capture",
            "precondition_is_part_of_target_duration": False,
            "launch_intervals_disjoint": True,
        },
        "decision_contract": {
            "cross_gpu_duration_max_relative_difference": 0.10,
            "cross_gpu_counter_max_relative_difference": 0.10,
            "relative_difference_formula": "abs(a-b) / ((a+b)/2)",
            "l2_request_ratio_interval": [0.80, 1.20],
            "byte_residual_absolute_floor": 4 * 1024**2,
            "byte_residual_relative_limit": 0.25,
            "default_eviction_formula": "max(0, workset_bytes - l2_capacity_bytes)",
            "terminal_drain_increment_formula": (
                "sequence_dram_write_bytes - drain_only_dram_write_bytes"
            ),
            "terminal_drain_expected_increment": "workset_bytes",
            "duration_capacity_breakpoint": {
                "under_l2_worksets_bytes": [16 * 1024**2, 48 * 1024**2],
                "over_l2_worksets_bytes": [80 * 1024**2, 160 * 1024**2],
                "minimum_pre_capacity_growth_ratio": 1.5,
                "minimum_post_capacity_plateau_ratio": 0.5,
                "maximum_post_capacity_plateau_ratio": 1.5,
                "minimum_effect_size_s": 100e-9,
                "effect_size_mad_multiplier": 3.0,
                "required_positive_extra_drain_time": True,
                "extra_drain_formula": (
                    "(terminal_elapsed - matched_zero_drain_elapsed) - "
                    "(default_store_elapsed - zero_store_elapsed)"
                ),
            },
            "all_checks_required_to_accept_l2_completion": True,
            "failed_or_inconclusive_result": "unresolved",
            "thresholds_may_change_after_measurement": False,
        },
        "historical_disjoint_evidence": history_payload,
        "case_count": len(cases),
        "gpu_case_count": len(cases) * len(GPU_ASSIGNMENTS),
        "duration_observation_count": (
            len(cases) * len(GPU_ASSIGNMENTS) * DURATION_REPETITIONS
        ),
        "counter_observation_count": (
            len(cases) * len(GPU_ASSIGNMENTS) * COUNTER_REPETITIONS
        ),
        "cases": cases,
    }
    return {**payload, "inventory_digest": stable_json_digest(payload)}


def validate_manifest(value: Mapping[str, Any], root: Path = ROOT) -> None:
    expected = build_manifest(root)
    if dict(value) != expected:
        raise ValueError("store-completion diagnostic manifest drifted")
    if value["case_count"] != 16 or value["gpu_case_count"] != 32:
        raise ValueError("store-completion diagnostic cardinality drifted")
    if value["duration_observation_count"] != 640:
        raise ValueError("duration observation cardinality drifted")
    if value["counter_observation_count"] != 32:
        raise ValueError("counter observation cardinality drifted")


def main() -> int:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / MANIFEST_PATH)
    arguments = parser.parse_args()
    manifest = build_manifest()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
