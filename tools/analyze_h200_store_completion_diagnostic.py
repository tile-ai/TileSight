"""Analyze the preregistered H200 store-completion discrimination evidence."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

if __package__:
    from tools.h200_direct_store_v4_1_inventory import portable_text_sha256
    from tools.h200_store_completion_diagnostic_inventory import (
        COUNTER_METRICS,
        GPU_ASSIGNMENTS,
        build_manifest,
        validate_manifest,
    )
    from tools.run_h200_store_completion_diagnostic import (
        DRAIN_SYMBOL,
        STORE_SYMBOL,
        _expected_symbols,
        _parse_ncu_csv,
        _validate_metadata,
        _verify_source_and_sass,
        derive_duration_evidence,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from h200_direct_store_v4_1_inventory import portable_text_sha256
    from h200_store_completion_diagnostic_inventory import (
        COUNTER_METRICS,
        GPU_ASSIGNMENTS,
        build_manifest,
        validate_manifest,
    )
    from run_h200_store_completion_diagnostic import (
        DRAIN_SYMBOL,
        STORE_SYMBOL,
        _expected_symbols,
        _parse_ncu_csv,
        _validate_metadata,
        _verify_source_and_sass,
        derive_duration_evidence,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


L2_METRIC, DRAM_METRIC = COUNTER_METRICS


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _without_digest(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key != field}


def _relative_difference(left: float, right: float) -> float:
    if left == right == 0:
        return 0.0
    denominator = (left + right) / 2.0
    if denominator <= 0 or not math.isfinite(denominator):
        return math.inf
    return abs(left - right) / denominator


def _validate_result(
    value: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    gpu_uuid: str,
    case_dir: Path,
    manifest: Mapping[str, Any],
) -> None:
    if value.get("result_digest") != stable_json_digest(
        _without_digest(value, "result_digest")
    ):
        raise ValueError("store-completion result digest drifted")
    if value.get("status") != "comparable":
        raise ValueError("store-completion result is not comparable")
    if value.get("case_id") != case["case_id"]:
        raise ValueError("store-completion result case identity drifted")
    if value.get("case_spec_digest") != case["case_spec_digest"]:
        raise ValueError("store-completion case specification drifted")
    if value.get("stimulus") != case["stimulus"]:
        raise ValueError("store-completion stimulus drifted")
    if value.get("gpu_uuid") != gpu_uuid:
        raise ValueError("store-completion result GPU drifted")
    symbols = _expected_symbols(case["stimulus"]["control"])
    if value.get("compiled_symbols") != list(symbols):
        raise ValueError("store-completion result symbol set drifted")
    observations = value.get("raw_duration_observations")
    expected_duration = manifest["capture_contract"][
        "duration_measurement_repetitions"
    ]
    if not isinstance(observations, list) or len(observations) != expected_duration:
        raise ValueError("store-completion duration cardinality drifted")
    duration_ids = [item.get("observation_identity_digest") for item in observations]
    if None in duration_ids or len(duration_ids) != len(set(duration_ids)):
        raise ValueError("store-completion duration identities drifted")
    counter = value.get("counter_observation")
    if not isinstance(counter, dict) or not counter.get(
        "observation_identity_digest"
    ):
        raise ValueError("store-completion counter identity is missing")
    expected_artifacts = {
        "nsys_report": "duration/capture.nsys-rep",
        "duration_metadata": "duration/metadata.json",
        "duration_summary": "duration/kernel-summary.csv",
        "duration_trace": "duration/kernel-trace.csv",
        "duration_monitor": "duration/gpu-monitor.json",
        "ncu_csv": "counter/ncu-raw.csv",
        "counter_metadata": "counter/metadata.json",
        "counter_monitor": "counter/gpu-monitor.json",
    }
    recorded = value.get("artifact_sha256")
    if not isinstance(recorded, dict) or set(recorded) != set(expected_artifacts):
        raise ValueError("store-completion artifact inventory drifted")
    for role, relative in expected_artifacts.items():
        path = case_dir / relative
        if not path.is_file() or recorded[role] != file_sha256(path):
            raise ValueError(f"store-completion artifact drifted: {role}")
    duration_metadata = _read(case_dir / expected_artifacts["duration_metadata"])
    counter_metadata = _read(case_dir / expected_artifacts["counter_metadata"])
    _validate_metadata(
        duration_metadata,
        case=dict(case),
        manifest=dict(manifest),
        warmup=manifest["capture_contract"]["duration_warmup_repetitions"],
        repetitions=expected_duration,
    )
    _validate_metadata(
        counter_metadata,
        case=dict(case),
        manifest=dict(manifest),
        warmup=0,
        repetitions=manifest["capture_contract"]["counter_repetitions"],
    )
    for role in ("duration_monitor", "counter_monitor"):
        monitor = _read(case_dir / expected_artifacts[role])
        if monitor.get("monitor_digest") != stable_json_digest(
            _without_digest(monitor, "monitor_digest")
        ):
            raise ValueError(f"store-completion {role} digest drifted")
        samples = monitor.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"store-completion {role} lacks samples")
        if any(sample.get("foreign_compute_pids") for sample in samples):
            raise ValueError(f"store-completion {role} contains foreign work")
        if not all(sample.get("clock_valid") is True for sample in samples):
            raise ValueError(f"store-completion {role} violated clock contract")
        if not all(
            sample.get("gpu_state", {}).get("uuid") == gpu_uuid
            for sample in samples
        ):
            raise ValueError(f"store-completion {role} GPU identity drifted")
    rebuilt_statistics, rebuilt_duration = derive_duration_evidence(
        summary=case_dir / expected_artifacts["duration_summary"],
        trace=case_dir / expected_artifacts["duration_trace"],
        symbols=symbols,
        repetitions=expected_duration,
        stimulus_digest=case["stimulus"]["stimulus_digest"],
        gpu_uuid=gpu_uuid,
        run_identity_digest=value["run_identity_digest"],
    )
    if stable_json_digest(rebuilt_statistics) != stable_json_digest(
        value.get("duration_statistics")
    ):
        raise ValueError("store-completion CUPTI statistics do not match raw CSV")
    if stable_json_digest(rebuilt_duration) != stable_json_digest(observations):
        raise ValueError("store-completion durations do not match raw CUPTI trace")
    rebuilt_counters = _parse_ncu_csv(
        case_dir / expected_artifacts["ncu_csv"], symbols
    )
    if stable_json_digest(rebuilt_counters) != stable_json_digest(
        counter.get("metrics")
    ):
        raise ValueError("store-completion counters do not match raw NCU CSV")
    expected_counter_identity = stable_json_digest(
        {
            "stimulus_digest": case["stimulus"]["stimulus_digest"],
            "gpu_uuid": gpu_uuid,
            "kind": "counter",
            "repetition": 0,
            "run_identity_digest": value["run_identity_digest"],
        }
    )
    if counter["observation_identity_digest"] != expected_counter_identity:
        raise ValueError("store-completion counter observation identity drifted")


def _load_results(
    *,
    manifest: Mapping[str, Any],
    index_paths: Sequence[Path],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    cases = {case["case_id"]: case for case in manifest["cases"]}
    results: dict[tuple[str, str], dict[str, Any]] = {}
    sources = []
    for index_path in index_paths:
        index = _read(index_path)
        if index.get("results_index_digest") != stable_json_digest(
            _without_digest(index, "results_index_digest")
        ):
            raise ValueError("store-completion results index digest drifted")
        if index.get("inventory_digest") != manifest["inventory_digest"]:
            raise ValueError("store-completion results use another inventory")
        gpu_label = index.get("gpu_label")
        if gpu_label not in GPU_ASSIGNMENTS:
            raise ValueError("store-completion results have an unknown GPU label")
        gpu_uuid = GPU_ASSIGNMENTS[gpu_label]
        if index.get("gpu_uuid") != gpu_uuid:
            raise ValueError("store-completion index UUID differs from assignment")
        if index.get("result_count") != manifest["case_count"]:
            raise ValueError("store-completion index result count drifted")
        if index.get("duration_observation_count") != (
            manifest["case_count"]
            * manifest["capture_contract"]["duration_measurement_repetitions"]
        ):
            raise ValueError("store-completion index duration count drifted")
        if index.get("counter_observation_count") != manifest["case_count"]:
            raise ValueError("store-completion index counter count drifted")
        index_dir = index_path.parent
        run_identity_path = index_dir / "run-identity.json"
        compilation_path = index_dir / "compilation.json"
        tools_path = index_dir / "external-tools.json"
        run_identity = _read(run_identity_path)
        if run_identity.get("run_identity_digest") != stable_json_digest(
            _without_digest(run_identity, "run_identity_digest")
        ):
            raise ValueError("store-completion run identity digest drifted")
        if index.get("run_identity_digest") != run_identity["run_identity_digest"]:
            raise ValueError("store-completion index/run identity mismatch")
        if run_identity.get("inventory_digest") != manifest["inventory_digest"]:
            raise ValueError("store-completion run inventory drifted")
        if run_identity.get("program_contract_digest") != manifest[
            "program_contract"
        ]["program_contract_digest"]:
            raise ValueError("store-completion run program contract drifted")
        if run_identity.get("gpu_label") != gpu_label or run_identity.get(
            "gpu_uuid"
        ) != gpu_uuid:
            raise ValueError("store-completion run GPU assignment drifted")
        if run_identity.get("case_ids") != [
            case["case_id"] for case in manifest["cases"]
        ]:
            raise ValueError("store-completion run case set drifted")
        compilation = _read(compilation_path)
        if compilation.get("compilation_digest") != stable_json_digest(
            _without_digest(compilation, "compilation_digest")
        ):
            raise ValueError("store-completion compilation digest drifted")
        if run_identity.get("compilation_digest") != compilation["compilation_digest"]:
            raise ValueError("store-completion run/compilation mismatch")
        tools = _read(tools_path)
        if run_identity.get("external_tools_digest") != stable_json_digest(tools):
            raise ValueError("store-completion external-tool evidence drifted")
        external = manifest["program_contract"]["external_tools"]
        if external["nsys_version"] not in tools.get("nsys_version", ""):
            raise ValueError("store-completion Nsight Systems evidence drifted")
        if external["ncu_version"] not in tools.get("ncu_version", ""):
            raise ValueError("store-completion Nsight Compute evidence drifted")
        if external["nvcc_version_contains"] not in compilation.get(
            "nvcc_version", ""
        ):
            raise ValueError("store-completion nvcc evidence drifted")
        if tools.get("counter_metrics_available") is not True:
            raise ValueError("store-completion metric availability is unproved")
        source_evidence = index_dir / compilation["cuda_source_evidence_filename"]
        binary = index_dir / "h200-store-completion-diagnostic"
        sass = index_dir / "h200-store-completion-diagnostic.sass"
        if compilation["cuda_source_raw_sha256"] != file_sha256(source_evidence):
            raise ValueError("store-completion preserved CUDA source drifted")
        if compilation["cuda_source_canonical_sha256"] != portable_text_sha256(
            source_evidence
        ):
            raise ValueError("store-completion canonical CUDA source drifted")
        if compilation["binary_sha256"] != file_sha256(binary):
            raise ValueError("store-completion binary drifted")
        if compilation["sass_sha256"] != file_sha256(sass):
            raise ValueError("store-completion SASS drifted")
        expected_source = manifest["program_contract"]["files"]["cuda_source"]
        if compilation["cuda_source_canonical_sha256"] != expected_source[
            "canonical_sha256"
        ]:
            raise ValueError("compiled CUDA source differs from preregistration")
        sass_facts = _verify_source_and_sass(
            source_evidence.read_text(encoding="utf-8"),
            sass.read_text(encoding="utf-8"),
        )
        for name, fact in sass_facts.items():
            if compilation.get(name) != fact:
                raise ValueError(f"compiled SASS fact drifted: {name}")
        for record in index.get("results", []):
            case_id = record.get("case_id")
            if case_id not in cases:
                raise ValueError("store-completion index names an unknown case")
            result_path = index_dir / case_id.replace(".", "-") / "result.json"
            result = _read(result_path)
            if result.get("result_digest") != record.get("result_digest"):
                raise ValueError("store-completion index/result digest mismatch")
            if result.get("run_identity_digest") != run_identity[
                "run_identity_digest"
            ]:
                raise ValueError("store-completion result/run identity mismatch")
            _validate_result(
                result,
                case=cases[case_id],
                gpu_uuid=gpu_uuid,
                case_dir=result_path.parent,
                manifest=manifest,
            )
            key = (gpu_label, case_id)
            if key in results:
                raise ValueError("duplicate store-completion GPU/case result")
            results[key] = result
        sources.append(
            {
                "path": index_path.as_posix(),
                "sha256": file_sha256(index_path),
                "gpu_label": gpu_label,
                "gpu_uuid": gpu_uuid,
                "results_index_digest": index["results_index_digest"],
                "run_identity_sha256": file_sha256(run_identity_path),
                "compilation_sha256": file_sha256(compilation_path),
                "external_tools_sha256": file_sha256(tools_path),
                "cuda_source_sha256": file_sha256(source_evidence),
                "binary_sha256": file_sha256(binary),
                "sass_sha256": file_sha256(sass),
            }
        )
    expected = {
        (gpu_label, case_id)
        for gpu_label in GPU_ASSIGNMENTS
        for case_id in cases
    }
    if set(results) != expected:
        raise ValueError("store-completion two-GPU result union is incomplete")
    duration_ids = [
        item["observation_identity_digest"]
        for result in results.values()
        for item in result["raw_duration_observations"]
    ]
    counter_ids = [
        result["counter_observation"]["observation_identity_digest"]
        for result in results.values()
    ]
    if len(duration_ids) != manifest["duration_observation_count"]:
        raise ValueError("store-completion duration union cardinality drifted")
    if len(counter_ids) != manifest["counter_observation_count"]:
        raise ValueError("store-completion counter union cardinality drifted")
    if len(duration_ids) != len(set(duration_ids)) or len(counter_ids) != len(
        set(counter_ids)
    ):
        raise ValueError("store-completion observation union is not unique")
    return results, sources


def _duration_median(result: Mapping[str, Any]) -> float:
    return median(
        float(item["sequence_elapsed_s"])
        for item in result["raw_duration_observations"]
    )


def _duration_samples(result: Mapping[str, Any]) -> list[float]:
    return [
        float(item["sequence_elapsed_s"])
        for item in result["raw_duration_observations"]
    ]


def _counter_bytes(
    result: Mapping[str, Any], symbol: str, metric: str, sector_bytes: int
) -> float:
    return (
        float(result["counter_observation"]["metrics"][symbol][metric])
        * sector_bytes
    )


def evaluate_gpu_workset(
    *,
    gpu_label: str,
    workset_bytes: int,
    default: Mapping[str, Any],
    zero: Mapping[str, Any],
    drain: Mapping[str, Any],
    sequence: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[bool, bool, bool]]:
    """Apply the frozen byte-accounting decision to one GPU/workset."""

    contract = manifest["decision_contract"]
    sector_bytes = manifest["capture_contract"]["counter_sector_bytes"]
    store_l2 = _counter_bytes(default, STORE_SYMBOL, L2_METRIC, sector_bytes)
    store_dram = _counter_bytes(default, STORE_SYMBOL, DRAM_METRIC, sector_bytes)
    drain_l2 = _counter_bytes(drain, DRAIN_SYMBOL, L2_METRIC, sector_bytes)
    sequence_store_l2 = _counter_bytes(
        sequence, STORE_SYMBOL, L2_METRIC, sector_bytes
    )
    sequence_drain_l2 = _counter_bytes(
        sequence, DRAIN_SYMBOL, L2_METRIC, sector_bytes
    )
    drain_dram = _counter_bytes(drain, DRAIN_SYMBOL, DRAM_METRIC, sector_bytes)
    sequence_dram = _counter_bytes(
        sequence, STORE_SYMBOL, DRAM_METRIC, sector_bytes
    ) + _counter_bytes(sequence, DRAIN_SYMBOL, DRAM_METRIC, sector_bytes)
    l2_expected = {
        "default_store": workset_bytes,
        "sequence_store": workset_bytes,
        "drain_only": manifest["memory_contract"]["drain_stream_bytes"],
        "sequence_drain": manifest["memory_contract"]["drain_stream_bytes"],
    }
    l2_observed = {
        "default_store": store_l2,
        "sequence_store": sequence_store_l2,
        "drain_only": drain_l2,
        "sequence_drain": sequence_drain_l2,
    }
    l2_ratios = {
        name: l2_observed[name] / expected
        for name, expected in l2_expected.items()
    }
    l2_passed = all(
        contract["l2_request_ratio_interval"][0]
        <= ratio
        <= contract["l2_request_ratio_interval"][1]
        for ratio in l2_ratios.values()
    )
    expected_default_eviction = max(
        0,
        workset_bytes - manifest["memory_contract"]["modeled_l2_capacity_bytes"],
    )
    tolerance = max(
        contract["byte_residual_absolute_floor"],
        contract["byte_residual_relative_limit"] * workset_bytes,
    )
    default_residual = abs(store_dram - expected_default_eviction)
    default_passed = default_residual <= tolerance
    drain_increment = sequence_dram - drain_dram
    drain_residual = abs(drain_increment - workset_bytes)
    drain_passed = drain_residual <= tolerance
    row = {
        "gpu_label": gpu_label,
        "gpu_uuid": GPU_ASSIGNMENTS[gpu_label],
        "workset_bytes": workset_bytes,
        "duration_median_s": {
            "default-store": _duration_median(default),
            "zero-store": _duration_median(zero),
            "drain-only": _duration_median(drain),
            "terminal-drain-proxy": _duration_median(sequence),
        },
        "duration_observations_s": {
            "default-store": _duration_samples(default),
            "zero-store": _duration_samples(zero),
            "drain-only": _duration_samples(drain),
            "terminal-drain-proxy": _duration_samples(sequence),
        },
        "l2_write_bytes": l2_observed,
        "l2_write_ratios": l2_ratios,
        "default_store_dram_write_bytes": store_dram,
        "expected_default_eviction_bytes": expected_default_eviction,
        "default_eviction_residual_bytes": default_residual,
        "terminal_sequence_dram_write_bytes": sequence_dram,
        "drain_only_dram_write_bytes": drain_dram,
        "terminal_drain_increment_bytes": drain_increment,
        "terminal_drain_residual_bytes": drain_residual,
        "tolerance_bytes": tolerance,
        "gate": {
            "l2_request_ratio": l2_passed,
            "default_eviction": default_passed,
            "terminal_drain_increment": drain_passed,
        },
    }
    return row, (l2_passed, default_passed, drain_passed)


def evaluate_duration_capacity_breakpoint(
    rows: Sequence[Mapping[str, Any]], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """Evaluate the preregistered capacity-shaped elapsed-time relation."""

    extra_by_workset: dict[int, float] = {}
    mad_by_workset: dict[int, float] = {}
    for workset_bytes in sorted({int(row["workset_bytes"]) for row in rows}):
        values: list[float] = []
        for row in rows:
            if int(row["workset_bytes"]) != workset_bytes:
                continue
            observations = row["duration_observations_s"]
            lengths = {
                len(observations[control])
                for control in (
                    "default-store",
                    "zero-store",
                    "drain-only",
                    "terminal-drain-proxy",
                )
            }
            if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
                raise ValueError("duration observation cardinality drifted")
            values.extend(
                terminal - drain - default + zero
                for terminal, drain, default, zero in zip(
                    observations["terminal-drain-proxy"],
                    observations["drain-only"],
                    observations["default-store"],
                    observations["zero-store"],
                    strict=True,
                )
            )
        center = median(values)
        extra_by_workset[workset_bytes] = center
        mad_by_workset[workset_bytes] = median(
            abs(value - center) for value in values
        )
    breakpoint = contract["duration_capacity_breakpoint"]
    under = breakpoint["under_l2_worksets_bytes"]
    over = breakpoint["over_l2_worksets_bytes"]
    expected_worksets = {*under, *over}
    if set(extra_by_workset) != expected_worksets:
        raise ValueError("duration breakpoint workset coverage drifted")
    effect_threshold_by_workset = {
        workset: max(
            breakpoint["minimum_effect_size_s"],
            breakpoint["effect_size_mad_multiplier"] * mad_by_workset[workset],
        )
        for workset in extra_by_workset
    }
    effect_passed_by_workset = {
        workset: extra_by_workset[workset] > effect_threshold_by_workset[workset]
        for workset in extra_by_workset
    }
    positive = all(value > 0.0 for value in extra_by_workset.values())
    effect_size_passed = all(effect_passed_by_workset.values())
    pre_growth_ratio = (
        extra_by_workset[under[1]] / extra_by_workset[under[0]]
        if extra_by_workset[under[0]] > 0.0
        else -math.inf
    )
    post_plateau_ratios = {
        value: (
            extra_by_workset[value] / extra_by_workset[under[1]]
            if extra_by_workset[under[1]] > 0.0
            else math.inf
        )
        for value in over
    }
    growth_passed = pre_growth_ratio >= breakpoint[
        "minimum_pre_capacity_growth_ratio"
    ]
    plateau_passed = all(
        breakpoint["minimum_post_capacity_plateau_ratio"]
        <= ratio
        <= breakpoint["maximum_post_capacity_plateau_ratio"]
        for ratio in post_plateau_ratios.values()
    )
    passed = positive and effect_size_passed and growth_passed and plateau_passed
    return {
        "extra_drain_time_s_by_workset": {
            str(key): value for key, value in extra_by_workset.items()
        },
        "all_extra_drain_times_positive": positive,
        "extra_drain_time_mad_s_by_workset": {
            str(key): value for key, value in mad_by_workset.items()
        },
        "effect_threshold_s_by_workset": {
            str(key): value for key, value in effect_threshold_by_workset.items()
        },
        "effect_size_passed_by_workset": {
            str(key): value for key, value in effect_passed_by_workset.items()
        },
        "all_effect_size_checks_passed": effect_size_passed,
        "pre_capacity_growth_ratio": pre_growth_ratio,
        "minimum_pre_capacity_growth_ratio": breakpoint[
            "minimum_pre_capacity_growth_ratio"
        ],
        "post_capacity_plateau_ratio_by_workset": {
            str(key): value for key, value in post_plateau_ratios.items()
        },
        "minimum_post_capacity_plateau_ratio": breakpoint[
            "minimum_post_capacity_plateau_ratio"
        ],
        "maximum_post_capacity_plateau_ratio": breakpoint[
            "maximum_post_capacity_plateau_ratio"
        ],
        "passed": passed,
    }


def analyze(
    *, manifest: Mapping[str, Any], result_index_paths: Sequence[Path]
) -> dict[str, Any]:
    validate_manifest(manifest)
    if dict(manifest) != build_manifest():
        raise ValueError("analysis manifest differs from frozen builder")
    results, sources = _load_results(
        manifest=manifest, index_paths=result_index_paths
    )
    cases_by_shape = {
        (case["stimulus"]["logical_store_workset_bytes"], case["stimulus"]["control"]): case
        for case in manifest["cases"]
    }
    contract = manifest["decision_contract"]
    sector_bytes = manifest["capture_contract"]["counter_sector_bytes"]
    duration_cross_gpu = []
    counter_cross_gpu = []
    rows = []
    checks: list[bool] = []

    for workset_bytes in sorted({key[0] for key in cases_by_shape}):
        selected = {
            control: cases_by_shape[(workset_bytes, control)]
            for control in (
                "default-store",
                "zero-store",
                "drain-only",
                "terminal-drain-proxy",
            )
        }
        for control, case in selected.items():
            left = results[("gpu_a", case["case_id"])]
            right = results[("gpu_b", case["case_id"])]
            duration_diff = _relative_difference(
                _duration_median(left), _duration_median(right)
            )
            passed = duration_diff <= contract[
                "cross_gpu_duration_max_relative_difference"
            ]
            checks.append(passed)
            duration_cross_gpu.append(
                {
                    "workset_bytes": workset_bytes,
                    "control": control,
                    "gpu_a_median_s": _duration_median(left),
                    "gpu_b_median_s": _duration_median(right),
                    "relative_difference": duration_diff,
                    "passed": passed,
                }
            )
            for symbol in left["compiled_symbols"]:
                for metric in COUNTER_METRICS:
                    left_value = _counter_bytes(left, symbol, metric, sector_bytes)
                    right_value = _counter_bytes(right, symbol, metric, sector_bytes)
                    difference = _relative_difference(left_value, right_value)
                    metric_passed = difference <= contract[
                        "cross_gpu_counter_max_relative_difference"
                    ]
                    checks.append(metric_passed)
                    counter_cross_gpu.append(
                        {
                            "workset_bytes": workset_bytes,
                            "control": control,
                            "symbol": symbol,
                            "metric": metric,
                            "gpu_a_bytes": left_value,
                            "gpu_b_bytes": right_value,
                            "relative_difference": difference,
                            "passed": metric_passed,
                        }
                    )

        for gpu_label in GPU_ASSIGNMENTS:
            default = results[(gpu_label, selected["default-store"]["case_id"])]
            zero = results[(gpu_label, selected["zero-store"]["case_id"])]
            drain = results[(gpu_label, selected["drain-only"]["case_id"])]
            sequence = results[
                (gpu_label, selected["terminal-drain-proxy"]["case_id"])
            ]
            row, row_checks = evaluate_gpu_workset(
                gpu_label=gpu_label,
                workset_bytes=workset_bytes,
                default=default,
                zero=zero,
                drain=drain,
                sequence=sequence,
                manifest=manifest,
            )
            checks.extend(row_checks)
            rows.append(row)

    duration_capacity_breakpoint = evaluate_duration_capacity_breakpoint(
        rows, contract
    )
    checks.append(duration_capacity_breakpoint["passed"])
    accepted = bool(checks) and all(checks)
    payload = {
        "schema_version": "h200-store-completion-diagnostic-report/v1",
        "status": "accept_l2_completion" if accepted else "unresolved",
        "fit_allowed": False,
        "numeric_fit_performed": False,
        "inventory_digest": manifest["inventory_digest"],
        "measurement_sources": sources,
        "gate": {
            "all_preregistered_checks_passed": accepted,
            "completion_policy_may_enter_v4_2": accepted,
            "failed_or_inconclusive_result_is_unresolved": True,
            "thresholds_changed_after_measurement": False,
        },
        "cross_gpu_duration": duration_cross_gpu,
        "cross_gpu_counter": counter_cross_gpu,
        "duration_capacity_breakpoint": duration_capacity_breakpoint,
        "rows": rows,
    }
    return {**payload, "report_digest": stable_json_digest(payload)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-index", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = analyze(
        manifest=_read(arguments.manifest),
        result_index_paths=arguments.results_index,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["gate"], sort_keys=True))
    return 0 if report["status"] == "accept_l2_completion" else 1


if __name__ == "__main__":
    raise SystemExit(main())
