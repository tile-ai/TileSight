"""Freeze disjoint H200 transfer calibration, holdout, and P3 inventories."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import OBSERVED_RESIDENCY_THREAD_PAIRS, TARGET
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from h200_admission_split import OBSERVED_RESIDENCY_THREAD_PAIRS, TARGET
    from tileops_cupti_validation import stable_json_digest

CUDA_SOURCE_PATH = Path("experiments/drivers/h200_transfer_calibration_control.cu")
RUNNER_PATH = Path("tools/run_h200_transfer_calibration.py")
VERIFIER_PATH = Path("tools/h200_transfer_calibration_contract.py")
WARMUP_REPETITIONS = 5
MEASUREMENT_REPETITIONS = 20
OUTPUT_BUDGET_BYTES = 32 * 1024**3
FREE_MEMORY_RESERVE_BYTES = 16 * 1024**3
ROLES = ("calibration", "holdout", "p3_replacement")
FIT_ALLOWED = {"calibration": True, "holdout": False, "p3_replacement": False}
P3_PAYLOAD_BYTES = (2048, 16384, 65536)
P3_POSITION_ROLES = (
    "one_third_wave",
    "exact_one_wave",
    "exact_three_waves",
    "three_and_two_thirds_waves",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _program_contract(root: Path) -> dict[str, Any]:
    files = {
        "cuda_source": CUDA_SOURCE_PATH,
        "runner": RUNNER_PATH,
        "sass_and_metadata_verifier": VERIFIER_PATH,
    }
    entries = {
        name: {"path": path.as_posix(), "sha256": _sha256(root / path)}
        for name, path in files.items()
    }
    return {"files": entries, "program_contract_digest": stable_json_digest(entries)}


def _stimulus(
    *,
    program_contract_digest: str,
    block_threads: int,
    participating_threads: int,
    semantic_access_bytes: int,
    max_accesses_per_thread: int,
    grid_ctas: int,
    requested_resident_ctas_per_sm: int,
    total_access_count: int | None = None,
) -> dict[str, Any]:
    access_count = (
        participating_threads * max_accesses_per_thread
        if total_access_count is None
        else total_access_count
    )
    if (
        access_count + participating_threads - 1
    ) // participating_threads != max_accesses_per_thread:
        raise ValueError("maximum accesses per thread does not match total accesses")
    payload = {
        "schema_version": "h200-transfer-stimulus/v1",
        "target": TARGET,
        "program_contract_digest": program_contract_digest,
        "direction": "write",
        "dependency_chain": "independent_accesses",
        "address_layout": "lane_major_contiguous_disjoint",
        "block_threads": block_threads,
        "participating_threads": participating_threads,
        "semantic_access_bytes": semantic_access_bytes,
        "total_access_count": access_count,
        "max_accesses_per_thread": max_accesses_per_thread,
        "total_logical_bytes_per_cta": access_count * semantic_access_bytes,
        "grid_ctas": grid_ctas,
        "requested_resident_ctas_per_sm": requested_resident_ctas_per_sm,
    }
    digest = stable_json_digest(payload)
    return {
        **payload,
        "stimulus_digest": digest,
        "stimulus_id": f"stimulus.{digest[:24]}",
    }


def _case(
    *,
    role: str,
    ordinal: int,
    purpose: str,
    stimulus: Mapping[str, Any],
) -> dict[str, Any]:
    launch_bytes = int(stimulus["grid_ctas"]) * int(
        stimulus["total_logical_bytes_per_cta"]
    )
    launch_pitch = (launch_bytes + 127) // 128 * 128
    allocation_bytes = launch_pitch * (WARMUP_REPETITIONS + MEASUREMENT_REPETITIONS)
    case = {
        "schema_version": "h200-transfer-case/v1",
        "case_id": f"h200.transfer.{role}.{ordinal:04d}",
        "role": role,
        "fit_allowed": FIT_ALLOWED[role],
        "purpose": purpose,
        "stimulus": dict(stimulus),
        "memory_contract": {
            "launch_logical_bytes": launch_bytes,
            "launch_pitch_bytes": launch_pitch,
            "allocation_bytes": allocation_bytes,
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "required_free_bytes": allocation_bytes + FREE_MEMORY_RESERVE_BYTES,
        },
    }
    case["case_spec_digest"] = stable_json_digest(case)
    return case


def _calibration_cases(program_digest: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    ordinal = 0
    participant_sets = {
        128: (8, 32, 64, 128),
        256: (8, 32, 64, 128, 256),
        512: (8, 32, 64, 128, 256, 512),
    }
    for block_threads, participants in participant_sets.items():
        for participating_threads in participants:
            for width in (4, 8, 16):
                for accesses_per_thread in (1, 8, 128):
                    for grid_ctas in (88, 264):
                        stimulus = _stimulus(
                            program_contract_digest=program_digest,
                            block_threads=block_threads,
                            participating_threads=participating_threads,
                            semantic_access_bytes=width,
                            max_accesses_per_thread=accesses_per_thread,
                            grid_ctas=grid_ctas,
                            requested_resident_ctas_per_sm=2,
                        )
                        cases.append(
                            _case(
                                role="calibration",
                                ordinal=ordinal,
                                purpose="completion_surface",
                                stimulus=stimulus,
                            )
                        )
                        ordinal += 1

    # Sparse orthogonal rows cover the remaining access-round values promised
    # by the design without turning the entire matrix into a Cartesian product.
    for accesses_per_thread in (2, 4, 32, 512):
        for participating_threads in (8, 128, 512):
            for width in (4, 16):
                stimulus = _stimulus(
                    program_contract_digest=program_digest,
                    block_threads=512,
                    participating_threads=participating_threads,
                    semantic_access_bytes=width,
                    max_accesses_per_thread=accesses_per_thread,
                    grid_ctas=264,
                    requested_resident_ctas_per_sm=2,
                )
                cases.append(
                    _case(
                        role="calibration",
                        ordinal=ordinal,
                        purpose="completion_surface",
                        stimulus=stimulus,
                    )
                )
                ordinal += 1

    for residency in (1, 4, 8):
        capacity = TARGET["sm_count"] * residency
        grids = (44 * residency, capacity, 3 * capacity, 3 * capacity + 88 * residency)
        for payload_bytes in (2048, 65536, 262144):
            for grid_ctas in grids:
                stimulus = _stimulus(
                    program_contract_digest=program_digest,
                    block_threads=128,
                    participating_threads=128,
                    semantic_access_bytes=16,
                    max_accesses_per_thread=payload_bytes // (128 * 16),
                    grid_ctas=grid_ctas,
                    requested_resident_ctas_per_sm=residency,
                )
                cases.append(
                    _case(
                        role="calibration",
                        ordinal=ordinal,
                        purpose="service_surface",
                        stimulus=stimulus,
                    )
                )
                ordinal += 1
    return cases


def _holdout_cases(program_digest: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    ordinal = 0
    participant_sets = {128: (16, 96), 256: (16, 192), 512: (16, 384)}
    for block_threads, participants in participant_sets.items():
        for participating_threads in participants:
            for width in (4, 8, 16):
                for accesses_per_thread, grid_ctas in ((16, 176), (256, 265)):
                    stimulus = _stimulus(
                        program_contract_digest=program_digest,
                        block_threads=block_threads,
                        participating_threads=participating_threads,
                        semantic_access_bytes=width,
                        max_accesses_per_thread=accesses_per_thread,
                        grid_ctas=grid_ctas,
                        requested_resident_ctas_per_sm=2,
                    )
                    cases.append(
                        _case(
                            role="holdout",
                            ordinal=ordinal,
                            purpose="completion_surface",
                            stimulus=stimulus,
                        )
                    )
                    ordinal += 1

    for residency in (3, 5):
        capacity = TARGET["sm_count"] * residency
        for payload_bytes in (12288, 49152, 196608):
            for grid_ctas in (capacity - 1, capacity + 1, 5 * capacity // 2):
                stimulus = _stimulus(
                    program_contract_digest=program_digest,
                    block_threads=256,
                    participating_threads=192,
                    semantic_access_bytes=8,
                    max_accesses_per_thread=payload_bytes // (192 * 8),
                    grid_ctas=grid_ctas,
                    requested_resident_ctas_per_sm=residency,
                )
                cases.append(
                    _case(
                        role="holdout",
                        ordinal=ordinal,
                        purpose="service_surface",
                        stimulus=stimulus,
                    )
                )
                ordinal += 1
    return cases


def _p3_grids(residency: int) -> tuple[int, ...]:
    capacity = TARGET["sm_count"] * residency
    return (
        44 * residency,
        capacity,
        3 * capacity,
        3 * capacity + 88 * residency,
    )


def _p3_cases(program_digest: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    ordinal = 0
    for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS:
        for position_role, grid_ctas in zip(
            P3_POSITION_ROLES, _p3_grids(residency), strict=True
        ):
            for payload_bytes in P3_PAYLOAD_BYTES:
                access_count = payload_bytes // 4
                participating_threads = min(threads, access_count)
                stimulus = _stimulus(
                    program_contract_digest=program_digest,
                    block_threads=threads,
                    participating_threads=participating_threads,
                    semantic_access_bytes=4,
                    max_accesses_per_thread=(access_count + participating_threads - 1)
                    // participating_threads,
                    grid_ctas=grid_ctas,
                    requested_resident_ctas_per_sm=residency,
                    total_access_count=access_count,
                )
                cases.append(
                    _case(
                        role="p3_replacement",
                        ordinal=ordinal,
                        purpose=f"additivity_{position_role}_{payload_bytes // 1024}k",
                        stimulus=stimulus,
                    )
                )
                ordinal += 1
    return cases


def _matrix_rank(rows: list[list[int]]) -> int:
    matrix = [[Fraction(value) for value in row] for row in rows]
    rank = 0
    columns = len(matrix[0]) if matrix else 0
    for column in range(columns):
        pivot = next(
            (index for index in range(rank, len(matrix)) if matrix[index][column]),
            None,
        )
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        divisor = matrix[rank][column]
        matrix[rank] = [value / divisor for value in matrix[rank]]
        for index in range(len(matrix)):
            if index == rank or not matrix[index][column]:
                continue
            factor = matrix[index][column]
            matrix[index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(matrix[index], matrix[rank], strict=True)
            ]
        rank += 1
    return rank


def _design_evidence(
    cases: list[dict[str, Any]], *, required_rank: int
) -> dict[str, Any]:
    rows: list[list[int]] = []
    by_bytes: dict[int, set[tuple[int, int, int]]] = {}
    for case in cases:
        stimulus = case["stimulus"]
        rows.append(
            [
                1,
                stimulus["participating_threads"],
                stimulus["semantic_access_bytes"],
                stimulus["max_accesses_per_thread"],
                stimulus["total_logical_bytes_per_cta"],
                stimulus["grid_ctas"],
                stimulus["requested_resident_ctas_per_sm"],
            ]
        )
        by_bytes.setdefault(stimulus["total_logical_bytes_per_cta"], set()).add(
            (
                stimulus["participating_threads"],
                stimulus["semantic_access_bytes"],
                stimulus["max_accesses_per_thread"],
            )
        )
    orthogonal_byte_values = sorted(
        total_bytes for total_bytes, shapes in by_bytes.items() if len(shapes) >= 2
    )
    return {
        "feature_order": [
            "intercept",
            "participating_threads",
            "semantic_access_bytes",
            "max_accesses_per_thread",
            "total_logical_bytes_per_cta",
            "grid_ctas",
            "requested_resident_ctas_per_sm",
        ],
        "matrix_rank": _matrix_rank(rows),
        "required_rank": required_rank,
        "same_byte_orthogonal_control_values": orthogonal_byte_values,
    }


def _manifest(
    *, role: str, program_contract: Mapping[str, Any], cases: list[dict[str, Any]]
) -> dict[str, Any]:
    manifest = {
        "schema_version": "h200-transfer-inventory/v1",
        "role": role,
        "fit_allowed": FIT_ALLOWED[role],
        "frozen_before_measurement": True,
        "target": TARGET,
        "program_contract": dict(program_contract),
        "capture_contract": {
            "timing_source": "external_cupti_activity_timestamp",
            "cuda_events_used": False,
            "warmup_repetitions_per_body": WARMUP_REPETITIONS,
            "measurement_repetitions": MEASUREMENT_REPETITIONS,
            "raw_tuple": ["zero_activity_s", "store_activity_s"],
            "counterbalanced_order": "even:zero-store;odd:store-zero",
            "same_process_pair": True,
            "same_gpu_run_pair": True,
        },
        "memory_contract": {
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "free_memory_reserve_bytes": FREE_MEMORY_RESERVE_BYTES,
            "one_case_allocation_live_at_a_time": True,
            "release_after_each_case": True,
        },
        "selection_contract": {
            "role_may_fit_model": FIT_ALLOWED[role],
            "role_not_part_of_stimulus_identity": True,
            "existing_p3_v2_durations_read": False,
            "replication_observations_count_as_acceptance_points": False,
            "failed_holdout_or_p3_is_retired_before_model_change": True,
        },
        "gpu_payload_assignment": {
            "strategy": "complete_payload_crossover_on_each_participating_gpu",
            "primary_gpu": "locked H200 at 183.166.183.33 GPU 2",
            "replication_only_stimuli": [],
        },
        "design_evidence": _design_evidence(
            cases, required_rank=7 if role == "calibration" else 0
        ),
        "case_count": len(cases),
        "maximum_allocation_bytes": max(
            case["memory_contract"]["allocation_bytes"] for case in cases
        ),
        "cases": cases,
    }
    manifest["inventory_digest"] = stable_json_digest(manifest)
    return manifest


def build_transfer_inventories(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Build all three frozen inventories from one shared program contract."""

    repository = root or Path(__file__).resolve().parents[1]
    program = _program_contract(repository)
    program_digest = str(program["program_contract_digest"])
    manifests = {
        "calibration": _manifest(
            role="calibration",
            program_contract=program,
            cases=_calibration_cases(program_digest),
        ),
        "holdout": _manifest(
            role="holdout",
            program_contract=program,
            cases=_holdout_cases(program_digest),
        ),
        "p3_replacement": _manifest(
            role="p3_replacement",
            program_contract=program,
            cases=_p3_cases(program_digest),
        ),
    }
    validate_transfer_inventory_suite(manifests)
    return manifests


def validate_transfer_inventory_suite(
    manifests: Mapping[str, Mapping[str, Any]],
) -> None:
    """Reject role leakage, drift, duplicate stimuli, or an underpowered design."""

    if set(manifests) != set(ROLES):
        raise ValueError("transfer inventory roles are incomplete")
    program_digests = {
        manifest.get("program_contract", {}).get("program_contract_digest")
        for manifest in manifests.values()
    }
    if len(program_digests) != 1 or None in program_digests:
        raise ValueError("transfer inventories do not share one program contract")
    role_stimuli: dict[str, set[str]] = {}
    for role in ROLES:
        manifest = manifests[role]
        if (
            manifest.get("role") != role
            or manifest.get("fit_allowed") is not FIT_ALLOWED[role]
        ):
            raise ValueError(f"transfer inventory role contract drifted: {role}")
        cases = manifest.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"transfer inventory has no cases: {role}")
        if manifest.get("case_count") != len(cases):
            raise ValueError(f"transfer inventory case count drifted: {role}")
        ids: set[str] = set()
        stimuli: set[str] = set()
        for case in cases:
            payload = {
                key: value for key, value in case.items() if key != "case_spec_digest"
            }
            if case.get("case_spec_digest") != stable_json_digest(payload):
                raise ValueError(f"transfer case digest drifted: {case.get('case_id')}")
            if (
                case.get("role") != role
                or case.get("fit_allowed") is not FIT_ALLOWED[role]
            ):
                raise ValueError(f"transfer case role drifted: {case.get('case_id')}")
            case_id = str(case["case_id"])
            stimulus = case["stimulus"]
            stimulus_payload = {
                key: value
                for key, value in stimulus.items()
                if key not in {"stimulus_digest", "stimulus_id"}
            }
            digest = stable_json_digest(stimulus_payload)
            if stimulus.get("stimulus_digest") != digest:
                raise ValueError(f"transfer stimulus digest drifted: {case_id}")
            if stimulus.get("stimulus_id") != f"stimulus.{digest[:24]}":
                raise ValueError(f"transfer stimulus ID drifted: {case_id}")
            participants = int(stimulus["participating_threads"])
            block_threads = int(stimulus["block_threads"])
            total_accesses = int(stimulus["total_access_count"])
            access_bytes = int(stimulus["semantic_access_bytes"])
            maximum = int(stimulus["max_accesses_per_thread"])
            if not 0 < participants <= block_threads:
                raise ValueError(f"transfer participation is invalid: {case_id}")
            if total_accesses < participants:
                raise ValueError(f"transfer access count is invalid: {case_id}")
            if access_bytes not in {4, 8, 16}:
                raise ValueError(f"transfer access width is invalid: {case_id}")
            if (total_accesses + participants - 1) // participants != maximum:
                raise ValueError(f"transfer access rounds drifted: {case_id}")
            if (
                stimulus.get("total_logical_bytes_per_cta")
                != total_accesses * access_bytes
            ):
                raise ValueError(f"transfer logical bytes drifted: {case_id}")
            if case["memory_contract"]["allocation_bytes"] > OUTPUT_BUDGET_BYTES:
                raise ValueError(f"transfer case exceeds output budget: {case_id}")
            if case_id in ids or digest in stimuli:
                raise ValueError(f"duplicate transfer case or stimulus: {case_id}")
            ids.add(case_id)
            stimuli.add(digest)
        role_stimuli[role] = stimuli
        design = manifest.get("design_evidence", {})
        if int(design.get("matrix_rank", 0)) < int(design.get("required_rank", 7)):
            raise ValueError(f"transfer design matrix is rank deficient: {role}")
        manifest_payload = {
            key: value for key, value in manifest.items() if key != "inventory_digest"
        }
        if manifest.get("inventory_digest") != stable_json_digest(manifest_payload):
            raise ValueError(f"transfer inventory digest drifted: {role}")
        expected_maximum = max(
            case["memory_contract"]["allocation_bytes"] for case in cases
        )
        if manifest.get("maximum_allocation_bytes") != expected_maximum:
            raise ValueError(f"transfer maximum allocation drifted: {role}")
    for index, left in enumerate(ROLES):
        for right in ROLES[index + 1 :]:
            overlap = role_stimuli[left] & role_stimuli[right]
            if overlap:
                raise ValueError(f"transfer acceptance stimuli overlap: {left}/{right}")


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    inventories = build_transfer_inventories()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for role, manifest in inventories.items():
        path = arguments.output_dir / f"h200-transfer-{role}.json"
        path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
