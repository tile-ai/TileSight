from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))

from tileops_cupti_pytest_plugin import _capture_count, _tensor_bytes
from tileops_cupti_validation import (
    assign_input_size_terciles,
    compare_model_to_cupti,
    duration_band,
    full_native_model_time,
    read_cupti_kernel_statistics,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_cupti_kernel_statistics_uses_trace_samples(tmp_path: Path) -> None:
    summary = _write(
        tmp_path / "summary.csv",
        "notice before csv\n"
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "100,150,5,30,30,10,50,14.1,main_kernel\n",
    )
    trace = _write(
        tmp_path / "trace.csv",
        "Start (ns),Duration (ns),CorrId,Name\n"
        "0,10,1,main_kernel\n"
        "20,20,2,main_kernel\n"
        "50,30,3,main_kernel\n"
        "90,40,4,main_kernel\n"
        "140,50,5,main_kernel\n",
    )

    result = read_cupti_kernel_statistics(summary, trace, expected_instances=5)

    assert result.kernel_name == "main_kernel"
    assert result.instances == 5
    assert result.median_s == pytest.approx(30e-9)
    assert result.p10_s == pytest.approx(14e-9)
    assert result.p90_s == pytest.approx(46e-9)


@pytest.mark.parametrize(
    ("summary_rows", "trace_rows", "message"),
    [
        (2, 5, "exactly one kernel summary row"),
        (1, 4, "summary has 5 launches, expected 4"),
    ],
)
def test_read_cupti_kernel_statistics_rejects_non_single_kernel_contract(
    tmp_path: Path,
    summary_rows: int,
    trace_rows: int,
    message: str,
) -> None:
    summary_lines = [
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name"
    ]
    summary_lines.extend(
        f"50,50,5,10,10,10,10,0,kernel_{index}" for index in range(summary_rows)
    )
    trace_lines = ["Start (ns),Duration (ns),CorrId,Name"]
    trace_lines.extend(
        f"{index * 20},10,{index},kernel_0" for index in range(trace_rows)
    )
    summary = _write(tmp_path / "summary.csv", "\n".join(summary_lines) + "\n")
    trace = _write(tmp_path / "trace.csv", "\n".join(trace_lines) + "\n")

    with pytest.raises(ValueError, match=message):
        read_cupti_kernel_statistics(summary, trace, expected_instances=trace_rows)


def test_comparison_is_signed_and_uses_median(tmp_path: Path) -> None:
    summary = _write(
        tmp_path / "summary.csv",
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "100,30000,5,6000,6000,6000,6000,0,k\n",
    )
    trace = _write(
        tmp_path / "trace.csv",
        "Start (ns),Duration (ns),CorrId,Name\n"
        + "".join(f"{index},6000,{index},k\n" for index in range(5)),
    )
    statistics = read_cupti_kernel_statistics(summary, trace, expected_instances=5)

    comparison = compare_model_to_cupti(
        kernel_class="module.Kernel",
        test_id="tests/test_x.py::test_x",
        model_s=7.2e-6,
        statistics=statistics,
    )

    assert comparison.signed_relative_error == pytest.approx(0.2)
    assert comparison.absolute_relative_error == pytest.approx(0.2)
    assert comparison.within_25_percent is True


def test_input_size_terciles_are_deterministic_and_balanced() -> None:
    result = assign_input_size_terciles(
        [("case-5", 50), ("case-0", 0), ("case-2", 20), ("case-4", 40),
         ("case-1", 10), ("case-3", 30), ("case-6", 60)]
    )

    assert list(result.values()).count("small") == 3
    assert list(result.values()).count("medium") == 2
    assert list(result.values()).count("large") == 2
    assert result["case-0"] == "small"
    assert result["case-6"] == "large"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(9e-6, "under_10_us"), (10e-6, "10_to_100_us"), (100e-6, "at_least_100_us")],
)
def test_duration_band(seconds: float, expected: str) -> None:
    assert duration_band(seconds) == expected


def test_full_native_model_time_selects_only_used_complete_request() -> None:
    record = {
        "requests": [
            {
                "request_id": "native.full_kernel",
                "used_for_latency": True,
                "overall_status": "complete",
                "latency": {"kind": "full_native", "kernel_body_s": 3e-6},
            },
            {
                "request_id": "periodic.primary",
                "used_for_latency": False,
                "overall_status": "complete",
                "latency": {"kind": "periodic_dag", "selected_ii_s": [1e-6]},
            },
        ]
    }

    assert full_native_model_time(json.loads(json.dumps(record))) == 3e-6


class _FakeTensor:
    shape = (4,)

    def numel(self) -> int:
        return 4

    def element_size(self) -> int:
        return 2


def test_capture_budget_counts_aliased_tensor_only_once_per_call() -> None:
    tensor = _FakeTensor()

    assert _tensor_bytes(((tensor, tensor), {"also": tensor})) == 8
    assert _capture_count(requested=20, bytes_per_call=8, budget_bytes=80) == 10
    with pytest.raises(MemoryError, match="five disjoint calls"):
        _capture_count(requested=20, bytes_per_call=8, budget_bytes=39)
