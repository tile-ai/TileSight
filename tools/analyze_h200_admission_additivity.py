"""Check whether a TileSight phase body and H200 admission add without overlap.

The observable-store control differs from its zero-semantic-work pair by one
``int32`` global store issued by thread 0 of every CTA.  This tool represents
that difference as an ordinary TileSight transfer Work, schedules it through
``model_native``, and then checks the frozen P3 identities::

    predicted activity = TileSight scheduled body + admission surface
    interaction residual = CUPTI store activity - predicted activity

Store observations never fit or modify either term.  A failed result therefore
returns the work to phase-cost calibration; it must not create another device
constant.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_admission_split import _validate_index, _write
    from tools.h200_admission_split import (
        validate_admission_confirmation,
        validate_admission_split,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_admission_split import (  # type: ignore[no-redef]
        _validate_index,
        _write,
    )
    from h200_admission_split import (  # type: ignore[no-redef]
        validate_admission_confirmation,
        validate_admission_split,
    )
    from tileops_cupti_validation import (  # type: ignore[no-redef]
        file_sha256,
        stable_json_digest,
    )

BOOTSTRAP_DRAWS = 2048
RELATIVE_ERROR_THRESHOLD = 0.25


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("percentile requires values and a probability in [0, 1]")
    ordered = sorted(float(item) for item in values)
    coordinate = probability * (len(ordered) - 1)
    left = math.floor(coordinate)
    right = math.ceil(coordinate)
    if left == right:
        return ordered[left]
    weight = coordinate - left
    return ordered[left] * (1.0 - weight) + ordered[right] * weight


def _bootstrap_intervals(
    *,
    store_samples: Sequence[float],
    zero_samples: Sequence[float],
    store_median_s: float,
    zero_median_s: float,
    admission_s: float,
    tilesight_body_s: float,
    seed_text: str,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, list[float]]:
    """Return deterministic percentile-bootstrap intervals for both residuals.

    The reconstruction interval is conditional on the frozen admission model.
    Zero-work resampling contributes the measurement uncertainty around that
    model without changing the residual's center.  The paired-body interval
    cancels admission entirely and is an additional cause-isolation diagnostic.
    """

    if not store_samples or not zero_samples or draws <= 0:
        raise ValueError("bootstrap inputs must be non-empty and draws positive")
    seed = int(stable_json_digest({"pair_id": seed_text})[:16], 16)
    generator = random.Random(seed)
    reconstruction: list[float] = []
    paired_body: list[float] = []
    store_count = len(store_samples)
    zero_count = len(zero_samples)
    for _draw in range(draws):
        store_sample = statistics.median(
            store_samples[generator.randrange(store_count)]
            for _index in range(store_count)
        )
        zero_sample = statistics.median(
            zero_samples[generator.randrange(zero_count)]
            for _index in range(zero_count)
        )
        reconstruction.append(
            store_sample
            - tilesight_body_s
            - admission_s
            - (zero_sample - zero_median_s)
        )
        paired_body.append(store_sample - zero_sample - tilesight_body_s)
    return {
        "interaction_residual_95_s": [
            _percentile(reconstruction, 0.025),
            _percentile(reconstruction, 0.975),
        ],
        "paired_body_residual_95_s": [
            _percentile(paired_body, 0.025),
            _percentile(paired_body, 0.975),
        ],
    }


def _source_revision(source_root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    revision = completed.stdout.strip()
    return revision if completed.returncode == 0 and revision else "unavailable"


class TileSightObservableStoreModeler:
    """Schedule the control's one-store semantic body through official TileSight."""

    def __init__(
        self,
        *,
        tilesight_source_root: Path,
        profile_path: Path,
        target: Mapping[str, Any],
    ) -> None:
        source_root = tilesight_source_root.resolve()
        if not (source_root / "tilesight" / "tilesight_new_api").is_dir():
            raise ValueError("TileSight source root lacks tilesight_new_api")
        sys.path.insert(0, str(source_root))

        from tilesight_for_tilelang.architecture import make_tilesight_arch
        from tilesight_for_tilelang.lowering.costs import (
            WorkCostEnvironment,
            load_work_cost_profile,
        )

        self.profile_path = profile_path.resolve()
        self.profile = load_work_cost_profile(self.profile_path)
        self.environment = WorkCostEnvironment(
            target_arch=str(target["architecture"]),
            gpu_name=str(target["gpu"]),
            sm_clock_mhz=int(target["sm_clock_mhz"]),
            clock_lock_state="locked",
            physical_sm_count=int(target["sm_count"]),
            tilelang_version="0.1.12",
        )
        self.arch = make_tilesight_arch("h200", "microbench")
        if int(self.arch.sm_count) != self.environment.physical_sm_count:
            raise ValueError("TileSight H200 SM count differs from admission target")
        self.source_root = source_root
        self.source_revision = _source_revision(source_root)

    def __call__(self, parameters: Mapping[str, Any]) -> dict[str, Any]:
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
        from tilesight_for_tilelang.lowering.costs import TileLangWorkloadCostOracle

        grid = int(parameters["active_ctas"])
        threads = int(parameters["threads_per_cta"])
        residency = int(parameters["requested_resident_ctas_per_sm"])
        key = {
            "tl.work.kind": "transfer",
            "tl.work.flops": 0,
            "tl.work.bytes": 4,
            "tl.work.engine": "copy",
            "tl.work.source_scope": "fragment",
            "tl.work.target_scope": "global",
            "tl.work.request_bytes": 4,
            "tl.work.dtype": "int32",
            "tl.topology.semantic_threads": threads,
            "tl.topology.pipeline_stages": 1,
            "tl.topology.dependency_pattern": "acyclic",
        }
        requirement = CalibrationRequirement(
            phase_id="observable_store",
            component_id="tilelang.transfer.copy.v1",
            calibration_key_fields=key,
            logical_resources=("memory_copy",),
            context_fields=(
                "physical_sm_count",
                "active_physical_sms",
                "wave_kind",
                "logical_slot_count",
                "active_logical_slots",
                "resident_work_units_per_slot",
                "work_units",
                "topology",
            ),
        )
        work = Work(
            "transfer",
            bytes=4,
            attrs=tuple(
                (name, value)
                for name, value in key.items()
                if name.startswith("tl.work.")
                and name not in {"tl.work.kind", "tl.work.flops", "tl.work.bytes"}
            ),
        )
        owner = "observable-store-loop"
        phase = Phase("observable_store", "cta", owner, work)
        actor = ActorIR(
            "cta",
            None,
            (phase,),
            execution_scope="cta",
            execution_domain=ExecutionDomain(
                "cta", 1, threads, "h200-observable-store-control"
            ),
        )
        loop = PeriodicLoopIR(
            "iteration", owner, 1, 1, (), (actor,), (), (), (), (), ()
        )
        launch = LaunchIR(
            "main",
            (grid,),
            (grid,),
            threads,
            (1,),
            residency,
            "static",
            (),
            (loop,),
        )
        kernel = KernelIR("h200-observable-store-control", (), (launch,))
        region = LoopRegion(
            "root",
            1,
            PhaseRegion(phase),
            periodic_axis=PeriodicAxisIR(
                loop_name="iteration", ii_mode="periodic_best"
            ),
        )
        oracle = TileLangWorkloadCostOracle(
            (requirement,), self.profile, self.environment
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
            raise ValueError("control model contains a non-body timing owner")
        resolutions = oracle.audit_resolutions(estimate_scope="official_wave")
        calibration_ids = sorted(
            {
                item.evidence.calibration_id
                for item in resolutions
                if item.evidence is not None
            }
        )
        if calibration_ids != ["transfer.copy.fragment-global.v1"]:
            raise ValueError("observable store did not use the expected transfer model")
        return {
            "tilesight_scheduled_body_s": float(result.kernel_body_s),
            "per_work_unit_s": float(result.per_work_unit_s),
            "waves": int(result.grid.waves),
            "full_waves": int(result.grid.full_waves),
            "tail_work_units": int(result.grid.tail_work_units),
            "calibration_ids": calibration_ids,
        }

    def evidence(self) -> dict[str, Any]:
        return {
            "tilesight_source_root": self.source_root.as_posix(),
            "tilesight_revision": self.source_revision,
            "work_cost_profile": self.profile_path.as_posix(),
            "work_cost_profile_sha256": file_sha256(self.profile_path),
            "work_cost_profile_id": self.profile.profile_id,
            "work_cost_profile_digest": self.profile.profile_digest,
        }


def _prediction_rows(admission: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if admission.get("schema_version") != "h200-admission-surface-analysis/v2":
        raise ValueError("P3 requires the reviewed v2 admission artifact")
    declared = admission.get("analysis_digest")
    payload = {key: value for key, value in admission.items() if key != "analysis_digest"}
    if declared != stable_json_digest(payload):
        raise ValueError("admission analysis digest mismatch")
    gate = admission.get("gate", {})
    if not gate.get("all_acceptance_checks_passed"):
        raise ValueError("admission v2 acceptance Gate has not passed")
    rows: dict[str, dict[str, Any]] = {}
    for field in (
        "train_cases",
        "original_holdout_diagnostic_cases",
        "confirmation_cases",
    ):
        for item in admission.get(field, ()):  # type: ignore[arg-type]
            pair_id = str(item["pair_id"])
            if pair_id in rows:
                raise ValueError(f"duplicate admission prediction pair: {pair_id}")
            rows[pair_id] = dict(item)
    return rows


def _load_pairs(
    inputs: Sequence[
        tuple[
            Path,
            Mapping[str, Any],
            Sequence[tuple[Path, Mapping[str, Any]]],
        ]
    ],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for manifest_path, manifest, result_indexes in inputs:
        schema = manifest.get("schema_version")
        if schema == "h200-admission-calibration-split/v1":
            validate_admission_split(manifest)
        elif schema == "h200-admission-confirmation-split/v1":
            validate_admission_confirmation(manifest)
        else:
            raise ValueError("unsupported admission manifest in P3")
        cases = {str(item["case_id"]): item for item in manifest["cases"]}
        results: dict[str, dict[str, Any]] = {}
        for index_path, index in result_indexes:
            validated = _validate_index(index, source=index_path)
            sources.append(
                {
                    "manifest": manifest_path.as_posix(),
                    "result_index": index_path.as_posix(),
                    "result_index_sha256": file_sha256(index_path),
                    "index_digest": index["index_digest"],
                }
            )
            for result in validated:
                case_id = str(result["case_id"])
                if case_id in results:
                    raise ValueError(f"duplicate result case: {case_id}")
                results[case_id] = result
        if set(results) != set(cases):
            raise ValueError("P3 result indexes do not exactly cover their manifest")
        for case_id, case in cases.items():
            result = results[case_id]
            if result["case_spec_digest"] != case["case_spec_digest"]:
                raise ValueError(f"P3 case specification drifted: {case_id}")
            pair_id = str(case["pair_id"])
            body = str(case["parameters"]["body"])
            record = pairs.setdefault(
                pair_id,
                {
                    "pair_id": pair_id,
                    "split": case["split"],
                    "position_role": case.get("position_role"),
                    "parameters": {
                        key: value
                        for key, value in case["parameters"].items()
                        if key != "body"
                    },
                    "bodies": {},
                },
            )
            if record["split"] != case["split"] or record["parameters"] != {
                key: value
                for key, value in case["parameters"].items()
                if key != "body"
            }:
                raise ValueError(f"P3 pair parameters disagree: {pair_id}")
            if body in record["bodies"]:
                raise ValueError(f"duplicate P3 pair body: {pair_id}/{body}")
            record["bodies"][body] = result
    for pair_id, record in pairs.items():
        if set(record["bodies"]) != {"zero_semantic_work", "observable_store"}:
            raise ValueError(f"incomplete P3 body pair: {pair_id}")
        zero = record["bodies"]["zero_semantic_work"]
        store = record["bodies"]["observable_store"]
        identities = {
            (zero["gpu_uuid"], zero["run_identity_digest"]),
            (store["gpu_uuid"], store["run_identity_digest"]),
        }
        if len(identities) != 1:
            raise ValueError(f"P3 body pair crossed GPU/run: {pair_id}")
    return [pairs[key] for key in sorted(pairs)], sorted(
        sources, key=lambda item: item["result_index_sha256"]
    )


def _metric(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "pair_count": 0,
            "median_absolute_relative_error": None,
            "p90_absolute_relative_error": None,
            "maximum_absolute_relative_error": None,
            "over_25_percent_count": 0,
            "all_within_25_percent": True,
            "median_interaction_residual_s": None,
            "minimum_interaction_residual_s": None,
            "maximum_interaction_residual_s": None,
            "interaction_interval_contains_zero_count": 0,
            "all_interaction_intervals_contain_zero": True,
        }
    errors = [float(item["absolute_relative_error"]) for item in rows]
    residuals = [float(item["interaction_residual_s"]) for item in rows]
    return {
        "pair_count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "p90_absolute_relative_error": _percentile(errors, 0.9),
        "maximum_absolute_relative_error": max(errors),
        "over_25_percent_count": sum(
            item > RELATIVE_ERROR_THRESHOLD for item in errors
        ),
        "all_within_25_percent": all(
            item <= RELATIVE_ERROR_THRESHOLD for item in errors
        ),
        "median_interaction_residual_s": statistics.median(residuals),
        "minimum_interaction_residual_s": min(residuals),
        "maximum_interaction_residual_s": max(residuals),
        "interaction_interval_contains_zero_count": sum(
            item["interaction_residual_95_s"][0]
            <= 0.0
            <= item["interaction_residual_95_s"][1]
            for item in rows
        ),
        "all_interaction_intervals_contain_zero": all(
            item["interaction_residual_95_s"][0]
            <= 0.0
            <= item["interaction_residual_95_s"][1]
            for item in rows
        ),
    }


def analyze(
    *,
    admission: Mapping[str, Any],
    pairs: Sequence[Mapping[str, Any]],
    body_modeler: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    body_model_evidence: Mapping[str, Any],
    source_evidence: Sequence[Mapping[str, Any]],
    admission_path: Path,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    predictions = _prediction_rows(admission)
    if set(predictions) != {str(item["pair_id"]) for item in pairs}:
        raise ValueError("admission predictions do not exactly cover P3 pairs")
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        pair_id = str(pair["pair_id"])
        prediction = predictions[pair_id]
        zero = pair["bodies"]["zero_semantic_work"]
        store = pair["bodies"]["observable_store"]
        if prediction["result_digest"] != zero["result_digest"]:
            raise ValueError(f"admission prediction is not bound to zero result: {pair_id}")
        modeled = dict(body_modeler(pair["parameters"]))
        body_s = float(modeled["tilesight_scheduled_body_s"])
        admission_s = float(prediction["predicted_s"])
        zero_median = float(zero["measurement"]["median_s"])
        store_median = float(store["measurement"]["median_s"])
        predicted_activity = admission_s + body_s
        intervals = _bootstrap_intervals(
            store_samples=tuple(float(item) for item in store["measurement"]["durations_s"]),
            zero_samples=tuple(float(item) for item in zero["measurement"]["durations_s"]),
            store_median_s=store_median,
            zero_median_s=zero_median,
            admission_s=admission_s,
            tilesight_body_s=body_s,
            seed_text=pair_id,
            draws=draws,
        )
        residual = store_median - predicted_activity
        paired_residual = store_median - zero_median - body_s
        error = abs(predicted_activity - store_median) / store_median
        rows.append(
            {
                "pair_id": pair_id,
                "split": pair["split"],
                "position_role": pair.get("position_role"),
                "parameters": pair["parameters"],
                "gpu_uuid": zero["gpu_uuid"],
                "run_identity_digest": zero["run_identity_digest"],
                "zero_result_digest": zero["result_digest"],
                "store_result_digest": store["result_digest"],
                "cupti_zero_median_s": zero_median,
                "cupti_store_median_s": store_median,
                "admission_surface_s": admission_s,
                **modeled,
                "predicted_cupti_activity_s": predicted_activity,
                "interaction_residual_s": residual,
                "paired_body_residual_s": paired_residual,
                **intervals,
                "absolute_relative_error": error,
                "within_25_percent": error <= RELATIVE_ERROR_THRESHOLD,
            }
        )
    metrics = {
        split: _metric([item for item in rows if item["split"] == split])
        for split in ("train", "holdout", "confirmation")
    }
    all_within = all(item["all_within_25_percent"] for item in metrics.values())
    residuals_close = all(
        item["all_interaction_intervals_contain_zero"]
        for item in metrics.values()
    )
    passed = all_within and residuals_close
    artifact = {
        "schema_version": "h200-admission-additivity-analysis/v1",
        "contract": {
            "observable_store_work": "one int32 fragment-to-global store per CTA",
            "body_owner": "TileSight model_native with Work calibration",
            "admission_owner": "frozen h200-admission-capacity-wave/v2",
            "kernel_launch_s": 0.0,
            "host_dispatch_s": 0.0,
            "small_tile_adjustment": "neutral",
            "store_data_used_for_fit": False,
            "relative_error_threshold": RELATIVE_ERROR_THRESHOLD,
            "bootstrap_draws": draws,
        },
        "metrics": metrics,
        "gate": {
            "all_pairs_modeled": len(rows) == len(predictions),
            "all_predicted_activities_within_25_percent": all_within,
            "all_interaction_residual_intervals_contain_zero": residuals_close,
            "all_acceptance_checks_passed": passed,
            "next_action": (
                "freeze_device_execution_residual_owner"
                if passed
                else "return_to_phase_cost_calibration"
            ),
        },
        "evidence": {
            "admission_analysis": {
                "path": admission_path.as_posix(),
                "sha256": file_sha256(admission_path),
                "analysis_digest": admission["analysis_digest"],
            },
            "body_model": dict(body_model_evidence),
            "result_indexes": list(source_evidence),
        },
        "pairs": rows,
    }
    artifact["analysis_digest"] = stable_json_digest(artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission-analysis", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--result-index", type=Path, action="append", required=True)
    parser.add_argument("--confirmation-manifest", type=Path, required=True)
    parser.add_argument(
        "--confirmation-result-index", type=Path, action="append", required=True
    )
    parser.add_argument("--tilesight-source-root", type=Path, required=True)
    parser.add_argument(
        "--work-cost-profile",
        type=Path,
        default=Path("calibration_packs/h200-sm90a-1500mhz-work-v1/manifest.json"),
    )
    parser.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    admission = _read(arguments.admission_analysis)
    split_manifest = _read(arguments.split_manifest)
    confirmation_manifest = _read(arguments.confirmation_manifest)
    pairs, sources = _load_pairs(
        (
            (
                arguments.split_manifest,
                split_manifest,
                tuple((path, _read(path)) for path in arguments.result_index),
            ),
            (
                arguments.confirmation_manifest,
                confirmation_manifest,
                tuple(
                    (path, _read(path))
                    for path in arguments.confirmation_result_index
                ),
            ),
        )
    )
    modeler = TileSightObservableStoreModeler(
        tilesight_source_root=arguments.tilesight_source_root,
        profile_path=arguments.work_cost_profile,
        target=admission["target"],
    )
    artifact = analyze(
        admission=admission,
        pairs=pairs,
        body_modeler=modeler,
        body_model_evidence=modeler.evidence(),
        source_evidence=sources,
        admission_path=arguments.admission_analysis,
        draws=arguments.bootstrap_draws,
    )
    _write(arguments.output, artifact)
    print(json.dumps(artifact["metrics"], indent=2, sort_keys=True))
    return 0 if artifact["gate"]["all_acceptance_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
