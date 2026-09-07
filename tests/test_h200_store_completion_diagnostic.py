from __future__ import annotations

import copy
import csv
from pathlib import Path

import pytest

from tools.analyze_h200_store_completion_diagnostic import (
    evaluate_duration_capacity_breakpoint,
    evaluate_gpu_workset,
)
from tools.h200_store_completion_diagnostic_inventory import (
    COUNTER_METRICS,
    DRAIN_BYTES,
    GPU_ASSIGNMENTS,
    L2_CAPACITY_BYTES,
    MANIFEST_PATH,
    ROOT,
    WORKSET_BYTES,
    build_manifest,
    historical_stimulus_evidence,
    validate_manifest,
)
from tools.run_h200_store_completion_diagnostic import (
    DRAIN_SYMBOL,
    PRECONDITION_SYMBOL,
    STORE_SYMBOL,
    ZERO_SYMBOL,
    _parse_ncu_csv,
    _verify_source_and_sass,
    derive_duration_evidence,
)
from tools.tileops_cupti_validation import stable_json_digest


@pytest.fixture(scope="module")
def manifest() -> dict:
    return build_manifest()


def test_manifest_freezes_exact_discrimination_matrix(manifest: dict) -> None:
    validate_manifest(manifest)
    assert manifest["case_count"] == 16
    assert manifest["gpu_case_count"] == 32
    assert manifest["duration_observation_count"] == 640
    assert manifest["counter_observation_count"] == 32
    assert set(manifest["device_contract"]["gpu_assignments"].values()) == set(
        GPU_ASSIGNMENTS.values()
    )
    matrix = {
        (
            case["stimulus"]["logical_store_workset_bytes"],
            case["stimulus"]["control"],
        )
        for case in manifest["cases"]
    }
    assert matrix == {
        (workset, control)
        for workset in WORKSET_BYTES
        for control in (
            "default-store",
            "zero-store",
            "drain-only",
            "terminal-drain-proxy",
        )
    }


def test_preregistered_stimuli_are_unique_and_historically_disjoint(
    manifest: dict,
) -> None:
    new = {case["stimulus"]["stimulus_digest"] for case in manifest["cases"]}
    assert len(new) == manifest["case_count"]
    history = historical_stimulus_evidence()
    assert not new & history["digests"]
    recorded = manifest["historical_disjoint_evidence"]
    assert recorded["stimulus_digest_set_digest"] == history[
        "stimulus_digest_set_digest"
    ]


def test_committed_manifest_is_exact_builder_output(manifest: dict) -> None:
    path = ROOT / MANIFEST_PATH
    if not path.is_file():
        pytest.skip("manifest is generated after source freeze")
    assert __import__("json").loads(path.read_text(encoding="utf-8")) == manifest


def test_manifest_rejects_post_freeze_mutation(manifest: dict) -> None:
    changed = copy.deepcopy(manifest)
    changed["decision_contract"]["byte_residual_relative_limit"] = 0.5
    with pytest.raises(ValueError, match="manifest drifted"):
        validate_manifest(changed)


def test_source_and_sass_contract_recognizes_store_and_drain() -> None:
    source = """
    round * participating_threads + threadIdx.x;
    blockIdx.x) * total_access_count + logical;
    dependency_source[dependency_index];
    logical < vector_count;
    precondition_input;
    """
    sass = f"""
    Function : {ZERO_SYMBOL}
      S2R R2, SR_TID.X;
    Function : {STORE_SYMBOL}
      STG.E [R2], R3;
    Function : {DRAIN_SYMBOL}
      LDG.E R2, [R4];
      STG.E.128 [R6], R8;
      RED.E.ADD [R10], R2;
    Function : {PRECONDITION_SYMBOL}
      LDG.E.128 R2, [R4];
    """
    facts = _verify_source_and_sass(source, sass)
    assert facts["store_global_write_verified"]
    assert facts["drain_dependency_load_verified"]
    with pytest.raises(ValueError, match="global store|undeclared"):
        _verify_source_and_sass(source, sass.replace("STG.E [R2]", "LDG.E R2"))


def test_ncu_csv_parser_requires_each_frozen_metric(tmp_path: Path) -> None:
    path = tmp_path / "ncu.csv"
    fieldnames = ("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for symbol in (STORE_SYMBOL, DRAIN_SYMBOL):
            for metric in COUNTER_METRICS:
                writer.writerow(
                    {
                        "ID": "0",
                        "Kernel Name": symbol,
                        "Metric Name": metric,
                        "Metric Unit": "sector",
                        "Metric Value": "1,024",
                    }
                )
    parsed = _parse_ncu_csv(path, (STORE_SYMBOL, DRAIN_SYMBOL))
    assert parsed[STORE_SYMBOL][COUNTER_METRICS[0]] == 1024.0
    missing = tmp_path / "missing.csv"
    missing.write_text(
        path.read_text(encoding="utf-8").replace(COUNTER_METRICS[1], "other.metric"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing Nsight Compute metrics"):
        _parse_ncu_csv(missing, (STORE_SYMBOL, DRAIN_SYMBOL))
    wrong_unit = tmp_path / "wrong-unit.csv"
    wrong_unit.write_text(
        path.read_text(encoding="utf-8").replace('"sector"', '"byte"', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="metric unit"):
        _parse_ncu_csv(wrong_unit, (STORE_SYMBOL, DRAIN_SYMBOL))


def test_cupti_derivation_includes_store_to_drain_device_gap(tmp_path: Path) -> None:
    summary = tmp_path / "summary.csv"
    summary.write_text(
        "Time (%),Instances,Name\n"
        f"10,2,{PRECONDITION_SYMBOL}\n"
        f"10,2,{STORE_SYMBOL}\n"
        f"10,2,{DRAIN_SYMBOL}\n",
        encoding="utf-8",
    )
    trace = tmp_path / "trace.csv"
    fields = (
        "Start (ns)",
        "Duration (ns)",
        "GrdX",
        "GrdY",
        "GrdZ",
        "BlkX",
        "BlkY",
        "BlkZ",
        "Reg/Trd",
        "StcSMem (MB)",
        "DymSMem (MB)",
        "Name",
    )
    with trace.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for base in (0, 100):
            for start, duration, name in (
                (base, 10, PRECONDITION_SYMBOL),
                (base + 20, 5, STORE_SYMBOL),
                (base + 30, 7, DRAIN_SYMBOL),
            ):
                writer.writerow(
                    {
                        "Start (ns)": start,
                        "Duration (ns)": duration,
                        "GrdX": 1,
                        "GrdY": 1,
                        "GrdZ": 1,
                        "BlkX": 128,
                        "BlkY": 1,
                        "BlkZ": 1,
                        "Reg/Trd": 16,
                        "StcSMem (MB)": 0,
                        "DymSMem (MB)": 1,
                        "Name": name,
                    }
                )
    _, raw = derive_duration_evidence(
        summary=summary,
        trace=trace,
        symbols=(STORE_SYMBOL, DRAIN_SYMBOL),
        repetitions=2,
        stimulus_digest="a" * 64,
        gpu_uuid=GPU_ASSIGNMENTS["gpu_a"],
        run_identity_digest="b" * 64,
    )
    assert raw[0]["kernel_activity_sum_s"] == pytest.approx(12.0e-9)
    assert raw[0]["sequence_elapsed_s"] == pytest.approx(17.0e-9)
    expected_identity = {
        "stimulus_digest": "a" * 64,
        "gpu_uuid": GPU_ASSIGNMENTS["gpu_a"],
        "kind": "duration",
        "repetition": 0,
        "run_identity_digest": "b" * 64,
    }
    assert raw[0]["observation_identity_digest"] == stable_json_digest(
        expected_identity
    )


def _result(
    symbols: dict[str, tuple[int, int]], *, duration_s: float = 1.0e-6
) -> dict:
    sector_bytes = 32
    return {
        "compiled_symbols": list(symbols),
        "raw_duration_observations": [{"sequence_elapsed_s": duration_s}],
        "counter_observation": {
            "metrics": {
                symbol: {
                    COUNTER_METRICS[0]: l2_bytes / sector_bytes,
                    COUNTER_METRICS[1]: dram_bytes / sector_bytes,
                }
                for symbol, (l2_bytes, dram_bytes) in symbols.items()
            }
        },
    }


@pytest.mark.parametrize("workset", WORKSET_BYTES)
def test_preregistered_decision_accepts_capacity_and_drain_conservation(
    manifest: dict, workset: int
) -> None:
    default_dram = max(0, workset - L2_CAPACITY_BYTES)
    drain_only_dram = DRAIN_BYTES - L2_CAPACITY_BYTES
    default = _result({STORE_SYMBOL: (workset, default_dram)})
    zero = _result({ZERO_SYMBOL: (0, 0)})
    drain = _result({DRAIN_SYMBOL: (DRAIN_BYTES, drain_only_dram)})
    sequence = _result(
        {
            STORE_SYMBOL: (workset, default_dram),
            DRAIN_SYMBOL: (
                DRAIN_BYTES,
                drain_only_dram + workset - default_dram,
            ),
        }
    )
    row, checks = evaluate_gpu_workset(
        gpu_label="gpu_a",
        workset_bytes=workset,
        default=default,
        zero=zero,
        drain=drain,
        sequence=sequence,
        manifest=manifest,
    )
    assert all(checks)
    assert row["terminal_drain_increment_bytes"] == workset


def test_preregistered_decision_does_not_accept_write_through_under_l2(
    manifest: dict,
) -> None:
    workset = WORKSET_BYTES[0]
    default = _result({STORE_SYMBOL: (workset, workset)})
    zero = _result({ZERO_SYMBOL: (0, 0)})
    drain = _result(
        {DRAIN_SYMBOL: (DRAIN_BYTES, DRAIN_BYTES - L2_CAPACITY_BYTES)}
    )
    sequence = _result(
        {
            STORE_SYMBOL: (workset, workset),
            DRAIN_SYMBOL: (DRAIN_BYTES, DRAIN_BYTES - L2_CAPACITY_BYTES),
        }
    )
    _, checks = evaluate_gpu_workset(
        gpu_label="gpu_a",
        workset_bytes=workset,
        default=default,
        zero=zero,
        drain=drain,
        sequence=sequence,
        manifest=manifest,
    )
    assert checks == (True, False, True)
    assert not all(checks)


def test_duration_gate_requires_growth_then_capacity_plateau(manifest: dict) -> None:
    extras = {
        WORKSET_BYTES[0]: 1.0e-6,
        WORKSET_BYTES[1]: 2.0e-6,
        WORKSET_BYTES[2]: 2.4e-6,
        WORKSET_BYTES[3]: 2.8e-6,
    }
    rows = []
    for workset, extra in extras.items():
        for gpu_label in GPU_ASSIGNMENTS:
            rows.append(
                {
                    "gpu_label": gpu_label,
                    "workset_bytes": workset,
                    "duration_median_s": {
                        "default-store": 3.0e-6,
                        "zero-store": 1.0e-6,
                        "drain-only": 4.0e-6,
                        "terminal-drain-proxy": 6.0e-6 + extra,
                    },
                    "duration_observations_s": {
                        "default-store": [3.0e-6] * 20,
                        "zero-store": [1.0e-6] * 20,
                        "drain-only": [4.0e-6] * 20,
                        "terminal-drain-proxy": [6.0e-6 + extra] * 20,
                    },
                }
            )
    decision = evaluate_duration_capacity_breakpoint(
        rows, manifest["decision_contract"]
    )
    assert decision["passed"]
    broken = copy.deepcopy(rows)
    for row in broken:
        if row["workset_bytes"] == WORKSET_BYTES[-1]:
            row["duration_median_s"]["terminal-drain-proxy"] += 4.0e-6
            row["duration_observations_s"]["terminal-drain-proxy"] = [
                value + 4.0e-6
                for value in row["duration_observations_s"][
                    "terminal-drain-proxy"
                ]
            ]
    assert not evaluate_duration_capacity_breakpoint(
        broken, manifest["decision_contract"]
    )["passed"]

    collapsed = copy.deepcopy(rows)
    for row in collapsed:
        if row["workset_bytes"] == WORKSET_BYTES[-2]:
            row["duration_observations_s"]["terminal-drain-proxy"] = [
                4.0e-6 + 3.0e-6 - 1.0e-6 + 1.0e-9
            ] * 20
    assert not evaluate_duration_capacity_breakpoint(
        collapsed, manifest["decision_contract"]
    )["passed"]

    below_noise = copy.deepcopy(rows)
    noise_extras = {
        WORKSET_BYTES[0]: 1.0e-9,
        WORKSET_BYTES[1]: 2.0e-9,
        WORKSET_BYTES[2]: 2.4e-9,
        WORKSET_BYTES[3]: 2.8e-9,
    }
    for row in below_noise:
        extra = noise_extras[row["workset_bytes"]]
        row["duration_observations_s"]["terminal-drain-proxy"] = [
            6.0e-6 + extra
        ] * 20
    noise_decision = evaluate_duration_capacity_breakpoint(
        below_noise, manifest["decision_contract"]
    )
    assert not noise_decision["passed"]
    assert not noise_decision["all_effect_size_checks_passed"]
