"""Freeze the disjoint calibration/holdout suite for transfer composition v2."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import TARGET
    from tools.h200_transfer_calibration_inventory import (
        FREE_MEMORY_RESERVE_BYTES,
        MEASUREMENT_REPETITIONS,
        OUTPUT_BUDGET_BYTES,
        WARMUP_REPETITIONS,
        _design_evidence,
        _stimulus,
        build_transfer_inventories,
    )
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from h200_admission_split import TARGET
    from h200_transfer_calibration_inventory import (
        FREE_MEMORY_RESERVE_BYTES,
        MEASUREMENT_REPETITIONS,
        OUTPUT_BUDGET_BYTES,
        WARMUP_REPETITIONS,
        _design_evidence,
        _stimulus,
        build_transfer_inventories,
    )
    from tileops_cupti_validation import stable_json_digest


CUDA_SOURCE_PATH = Path("experiments/drivers/h200_transfer_calibration_control.cu")
RUNNER_PATH = Path("tools/run_h200_transfer_composition_v2.py")
RUNNER_HELPER_PATH = Path("tools/run_h200_transfer_calibration.py")
VERIFIER_PATH = Path("tools/h200_transfer_calibration_contract.py")
BUILDER_PATH = Path("tools/h200_transfer_composition_inventory_v2.py")
ROLES = ("calibration", "holdout")
FIT_ALLOWED = {"calibration": True, "holdout": False}
FILENAMES = {
    "calibration": "h200-transfer-composition-v2-calibration.json",
    "holdout": "h200-transfer-composition-v2-holdout.json",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _program_contract(root: Path) -> dict[str, Any]:
    files = {
        "cuda_source": CUDA_SOURCE_PATH,
        "runner": RUNNER_PATH,
        "runner_helper": RUNNER_HELPER_PATH,
        "sass_and_metadata_verifier": VERIFIER_PATH,
        "inventory_builder": BUILDER_PATH,
    }
    entries = {
        name: {"path": path.as_posix(), "sha256": _sha256(root / path)}
        for name, path in files.items()
    }
    return {"files": entries, "program_contract_digest": stable_json_digest(entries)}


def _case(
    *, role: str, ordinal: int, purpose: str, stimulus: Mapping[str, Any]
) -> dict[str, Any]:
    launch_bytes = int(stimulus["grid_ctas"]) * int(
        stimulus["total_logical_bytes_per_cta"]
    )
    launch_pitch = (launch_bytes + 127) // 128 * 128
    allocation_bytes = launch_pitch * (WARMUP_REPETITIONS + MEASUREMENT_REPETITIONS)
    case = {
        "schema_version": "h200-transfer-case/v1",
        "case_id": f"h200.transfer.composition_v2.{role}.{ordinal:04d}",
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
    execution_shapes = (
        (128, 64),
        (256, 128),
        (512, 256),
        (512, 512),
    )
    for block_threads, participating_threads in execution_shapes:
        for width in (4, 8, 16):
            for rounds in (12, 16, 24, 64):
                for grid_ctas in (88, 176, 264):
                    stimulus = _stimulus(
                        program_contract_digest=program_digest,
                        block_threads=block_threads,
                        participating_threads=participating_threads,
                        semantic_access_bytes=width,
                        max_accesses_per_thread=rounds,
                        grid_ctas=grid_ctas,
                        requested_resident_ctas_per_sm=2,
                    )
                    cases.append(
                        _case(
                            role="calibration",
                            ordinal=ordinal,
                            purpose="composition_surface",
                            stimulus=stimulus,
                        )
                    )
                    ordinal += 1
    return cases


def _holdout_cases(program_digest: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    ordinal = 0
    execution_shapes = ((128, 80), (256, 160), (512, 320))
    for block_threads, participating_threads in execution_shapes:
        for width in (4, 8, 16):
            for rounds in (16, 48):
                for grid_ctas in (132, 220, 265):
                    stimulus = _stimulus(
                        program_contract_digest=program_digest,
                        block_threads=block_threads,
                        participating_threads=participating_threads,
                        semantic_access_bytes=width,
                        max_accesses_per_thread=rounds,
                        grid_ctas=grid_ctas,
                        requested_resident_ctas_per_sm=2,
                    )
                    cases.append(
                        _case(
                            role="holdout",
                            ordinal=ordinal,
                            purpose="composition_surface",
                            stimulus=stimulus,
                        )
                    )
                    ordinal += 1
    return cases


def _manifest(
    *, role: str, program: Mapping[str, Any], cases: list[dict[str, Any]]
) -> dict[str, Any]:
    manifest = {
        "schema_version": "h200-transfer-composition-inventory/v2",
        "role": role,
        "fit_allowed": FIT_ALLOWED[role],
        "frozen_before_measurement": True,
        "target": TARGET,
        "program_contract": dict(program),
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
            "retired_holdout_durations_read_for_fit": False,
            "original_p3_durations_read": False,
            "failed_holdout_is_retired_before_model_change": True,
        },
        "design_evidence": _design_evidence(
            # Residency was already accepted by the retired holdout.  This
            # extension deliberately holds it at two while varying the other
            # six independent columns around the missing composition surface.
            cases,
            required_rank=6 if role == "calibration" else 0,
        ),
        "case_count": len(cases),
        "maximum_allocation_bytes": max(
            case["memory_contract"]["allocation_bytes"] for case in cases
        ),
        "cases": cases,
    }
    manifest["inventory_digest"] = stable_json_digest(manifest)
    return manifest


def build_composition_v2_inventories(
    root: Path | None = None,
) -> dict[str, dict[str, Any]]:
    repository = root or Path(__file__).resolve().parents[1]
    program = _program_contract(repository)
    digest = str(program["program_contract_digest"])
    manifests = {
        "calibration": _manifest(
            role="calibration", program=program, cases=_calibration_cases(digest)
        ),
        "holdout": _manifest(
            role="holdout", program=program, cases=_holdout_cases(digest)
        ),
    }
    validate_composition_v2_inventories(manifests)
    return manifests


def validate_composition_v2_inventories(
    manifests: Mapping[str, Mapping[str, Any]],
) -> None:
    if set(manifests) != set(ROLES):
        raise ValueError("composition v2 inventory roles are incomplete")
    program_digests = {
        manifest.get("program_contract", {}).get("program_contract_digest")
        for manifest in manifests.values()
    }
    if len(program_digests) != 1 or None in program_digests:
        raise ValueError("composition v2 inventories do not share one program")
    role_stimuli: dict[str, set[str]] = {}
    for role in ROLES:
        manifest = manifests[role]
        if (
            manifest.get("role") != role
            or manifest.get("fit_allowed") is not FIT_ALLOWED[role]
        ):
            raise ValueError(f"composition v2 role drifted: {role}")
        cases = manifest.get("cases")
        if not isinstance(cases, list) or manifest.get("case_count") != len(cases):
            raise ValueError(f"composition v2 cases are incomplete: {role}")
        ids: set[str] = set()
        stimuli: set[str] = set()
        for case in cases:
            case_payload = {
                key: value for key, value in case.items() if key != "case_spec_digest"
            }
            if case.get("case_spec_digest") != stable_json_digest(case_payload):
                raise ValueError(
                    f"composition v2 case digest drifted: {case.get('case_id')}"
                )
            stimulus = case["stimulus"]
            stimulus_payload = {
                key: value
                for key, value in stimulus.items()
                if key not in {"stimulus_digest", "stimulus_id"}
            }
            stimulus_digest = stable_json_digest(stimulus_payload)
            if stimulus.get("stimulus_digest") != stimulus_digest:
                raise ValueError(f"composition v2 stimulus drifted: {case['case_id']}")
            if case["case_id"] in ids or stimulus_digest in stimuli:
                raise ValueError("composition v2 contains duplicate case or stimulus")
            ids.add(case["case_id"])
            stimuli.add(stimulus_digest)
        role_stimuli[role] = stimuli
        if int(manifest["design_evidence"]["matrix_rank"]) < int(
            manifest["design_evidence"]["required_rank"]
        ):
            raise ValueError(f"composition v2 design is rank deficient: {role}")
        payload = {
            key: value for key, value in manifest.items() if key != "inventory_digest"
        }
        if manifest.get("inventory_digest") != stable_json_digest(payload):
            raise ValueError(f"composition v2 manifest digest drifted: {role}")
    if role_stimuli["calibration"] & role_stimuli["holdout"]:
        raise ValueError("composition v2 calibration and holdout overlap")

    legacy = build_transfer_inventories()
    def acceptance_key(stimulus: Mapping[str, Any]) -> str:
        return stable_json_digest(
            {
                key: value
                for key, value in stimulus.items()
                if key
                not in {
                    "program_contract_digest",
                    "stimulus_digest",
                    "stimulus_id",
                }
            }
        )

    legacy_stimuli = {
        acceptance_key(case["stimulus"])
        for manifest in legacy.values()
        for case in manifest["cases"]
    }
    for role in ROLES:
        acceptance_stimuli = {
            acceptance_key(case["stimulus"])
            for case in manifests[role]["cases"]
        }
        if acceptance_stimuli & legacy_stimuli:
            raise ValueError(f"composition v2 overlaps a legacy stimulus: {role}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    inventories = build_composition_v2_inventories()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for role, manifest in inventories.items():
        (arguments.output_dir / FILENAMES[role]).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
