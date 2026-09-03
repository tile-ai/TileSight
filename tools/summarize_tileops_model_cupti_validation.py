"""Summarize a completed TileOps model-versus-CUPTI validation run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import (
        assign_input_size_terciles,
        stable_json_digest,
        verify_result_payload,
    )
else:
    from tileops_cupti_validation import (
        assign_input_size_terciles,
        stable_json_digest,
        verify_result_payload,
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _family(kernel_class: str) -> str:
    parts = kernel_class.split(".")
    try:
        index = parts.index("kernels")
    except ValueError:
        return "unknown"
    return parts[index + 1] if index + 1 < len(parts) else "unknown"


def _aggregate(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    result = []
    for value, group in sorted(groups.items()):
        errors = [float(row["absolute_relative_error"]) for row in group]
        result.append(
            {
                key: value,
                "case_count": len(group),
                "within_25_percent_count": sum(
                    bool(row["within_25_percent"]) for row in group
                ),
                "within_25_percent_rate": sum(
                    bool(row["within_25_percent"]) for row in group
                )
                / len(group),
                "mean_absolute_relative_error": fmean(errors),
                "median_absolute_relative_error": median(errors),
                "maximum_absolute_relative_error": max(errors),
            }
        )
    return result


def _result_kernel_class(row: dict[str, Any]) -> str:
    comparison = row.get("comparison")
    if isinstance(comparison, dict) and isinstance(comparison.get("kernel_class"), str):
        return comparison["kernel_class"]
    kernel_class = row.get("kernel_class")
    if not isinstance(kernel_class, str):
        raise TypeError("CUPTI result has no kernel class identity")
    return kernel_class


def _run_compatibility_payload(environment: dict[str, Any]) -> dict[str, Any]:
    run_identity = environment.get("run_identity")
    if not isinstance(run_identity, dict) or not isinstance(
        run_identity.get("payload"), dict
    ):
        raise TypeError("run has no v2 immutable identity")
    payload = dict(run_identity["payload"])
    if run_identity.get("run_identity_digest") != stable_json_digest(payload):
        raise ValueError("run identity digest mismatch")
    payload.pop("ordered_case_identities", None)
    return payload


def _case_identity(row: dict[str, Any]) -> dict[str, Any]:
    identity = row.get("case_identity")
    if not isinstance(identity, dict) or not isinstance(
        identity.get("identity_digest"), str
    ):
        raise TypeError("CUPTI result has no composite case identity")
    return identity


def _validate_run_results(
    *,
    run_dir: Path,
    environment: dict[str, Any],
    index: dict[str, Any],
) -> list[dict[str, Any]]:
    if index.get("complete") is not True:
        raise ValueError("CUPTI run index is incomplete")
    results = index.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("CUPTI run has no results")
    if (
        index.get("expected_case_count") != len(results)
        or index.get("completed_case_count") != len(results)
    ):
        raise ValueError("CUPTI run counts do not match its result inventory")
    payload = environment.get("run_identity", {}).get("payload", {})
    identities = payload.get("ordered_case_identities")
    if not isinstance(identities, list) or len(identities) != len(results):
        raise ValueError("run identity does not cover every result")
    expected = {
        identity.get("identity_digest"): identity
        for identity in identities
        if isinstance(identity, dict)
    }
    if len(expected) != len(identities):
        raise ValueError("run identity contains duplicate/invalid case identities")
    seen: set[str] = set()
    validated = []
    for row in results:
        if not isinstance(row, dict):
            raise TypeError("CUPTI result must be an object")
        identity = _case_identity(row)
        digest = str(identity["identity_digest"])
        if digest in seen or digest not in expected:
            raise ValueError("result has duplicate or foreign case identity")
        seen.add(digest)
        case_artifact_dir = row.get("case_artifact_dir")
        if not isinstance(case_artifact_dir, str):
            raise TypeError("result has no case artifact directory")
        verify_result_payload(
            row,
            expected_case_identity=expected[digest],
            case_dir=run_dir / case_artifact_dir,
        )
        validated.append(row)
    if seen != set(expected):
        raise ValueError("run result inventory is incomplete")
    return validated


def _merge_override_run(
    results: list[dict[str, Any]],
    *,
    base_environment: dict[str, Any],
    override_run: Path,
) -> list[dict[str, Any]]:
    override_environment = json.loads(
        (override_run / "environment.json").read_text(encoding="utf-8")
    )
    if _run_compatibility_payload(override_environment) != _run_compatibility_payload(
        base_environment
    ):
        raise ValueError("override run has a different immutable experiment contract")
    override_index = json.loads(
        (override_run / "index.json").read_text(encoding="utf-8")
    )
    override_results = _validate_run_results(
        run_dir=override_run,
        environment=override_environment,
        index=override_index,
    )
    by_identity = {
        _case_identity(row)["identity_digest"]: row for row in results
    }
    for row in override_results:
        row = dict(row)
        row["_evidence_run_dir"] = str(override_run.resolve())
        digest = _case_identity(row)["identity_digest"]
        if digest not in by_identity:
            raise ValueError(f"override result is outside the base inventory: {digest}")
        by_identity[digest] = row
    return [by_identity[_case_identity(row)["identity_digest"]] for row in results]


def _markdown_cn(summary: dict[str, Any]) -> str:
    counts = summary["counts"]
    lines = [
        "# TileOps 模型时间与 CUPTI 实测对比",
        "",
        "> 该报告由冻结实验产物自动生成。扫描阶段只记录事实，不修改模型代码。",
        "",
        "## 结论摘要",
        "",
        f"- 计划测例：{counts['expected']} 个",
        f"- 已完成 CUPTI 可比测例：{counts['comparable']} 个",
        f"- 绝对相对误差不超过 25%：{counts['within_25_percent']} 个",
        f"- 误差超过 25%：{counts['over_25_percent']} 个",
        f"- 采集失败或不满足单 kernel 合同：{counts['not_comparable']} 个",
        "",
        (
            "比较口径为 `native.full_kernel.latency.kernel_body_s` 对 CUPTI Activity "
            "同一 kernel 多次执行的中位数。未使用 CUDA event，也未将 II 与完整 kernel "
            "时间比较。"
        ),
        "",
        "## 测试条件",
        "",
        "```json",
        json.dumps(summary["environment"], indent=2, ensure_ascii=False),
        "```",
        "",
        "## 可比结果",
        "",
        "| kernel | 规模 | CUPTI 时长档 | 模型 (us) | CUPTI 中位数 (us) | 误差 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in sorted(
        summary["comparable_rows"],
        key=lambda item: float(item["absolute_relative_error"]),
        reverse=True,
    ):
        lines.append(
            f"| `{row['kernel_class']}` | {row['input_size_tier']} | "
            f"{row['duration_band']} | {row['model_s'] * 1e6:.3f} | "
            f"{row['measured_s'] * 1e6:.3f} | "
            f"{row['signed_relative_error']:+.1%} |"
        )
    failures = summary["not_comparable_rows"]
    if failures:
        lines.extend(
            [
                "",
                "## 不可比或采集失败",
                "",
                "| kernel | 状态 | 原因 |",
                "|---|---|---|",
            ]
        )
        for row in failures:
            message = str(row.get("error_message", "")).replace("|", "\\|")
            lines.append(
                f"| `{row.get('kernel_class')}` | {row.get('status')} | {message} |"
            )
    lines.extend(
        [
            "",
            "## 后续处理",
            "",
            (
                "误差超过 25% 的测例须逐个分析，并按共同根因汇总修改方案。"
                "该报告本身不包含任何针对单个测例的模型修补。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--override-run", type=Path, action="append", default=[])
    parser.add_argument("--output-prefix", type=Path, required=True)
    arguments = parser.parse_args()
    index = json.loads((arguments.run_dir / "index.json").read_text(encoding="utf-8"))
    environment = json.loads(
        (arguments.run_dir / "environment.json").read_text(encoding="utf-8")
    )
    results = [
        dict(row)
        for row in _validate_run_results(
            run_dir=arguments.run_dir,
            environment=environment,
            index=index,
        )
    ]
    for row in results:
        row["_evidence_run_dir"] = str(arguments.run_dir.resolve())
    for override_run in arguments.override_run:
        results = _merge_override_run(
            results,
            base_environment=environment,
            override_run=override_run,
        )
    comparable_raw = [row for row in results if row.get("status") == "comparable"]
    tiers = assign_input_size_terciles(
        (
            str(row["comparison"]["kernel_class"]),
            int(row["logical_tensor_argument_bytes_per_launch"]),
        )
        for row in comparable_raw
    )
    comparable: list[dict[str, Any]] = []
    for row in comparable_raw:
        comparison = dict(row["comparison"])
        kernel_class = str(comparison["kernel_class"])
        values = {
            **comparison,
            "family": _family(kernel_class),
            "input_size_tier": tiers[kernel_class],
            "logical_tensor_argument_bytes_per_launch": int(
                row["logical_tensor_argument_bytes_per_launch"]
            ),
            "duration_band": row["duration_band"],
            "cupti_kernel_name": row["cupti"]["kernel_name"],
            "cupti_instances": row["cupti"]["instances"],
            "cupti_p10_s": row["cupti"]["p10_s"],
            "cupti_p90_s": row["cupti"]["p90_s"],
            "cupti_mean_s": row["cupti"]["mean_s"],
            "cupti_minimum_s": row["cupti"]["minimum_s"],
            "cupti_maximum_s": row["cupti"]["maximum_s"],
            "cupti_standard_deviation_s": row["cupti"]["standard_deviation_s"],
            "measurement_wall_time_s": row.get("wall_time_s"),
            "artifact_sha256": row.get("artifact_sha256", {}),
            "artifact_inventory": row.get("artifact_inventory", {}),
            "case_artifact_dir": row.get("case_artifact_dir"),
            "case_identity": row.get("case_identity"),
            "stable_workload_identity": row.get("stable_workload_identity"),
            "prediction_identity": row.get("prediction_identity"),
            "measurement_evidence_identity": row.get(
                "measurement_evidence_identity"
            ),
            "kernel_config": row.get("kernel_config"),
            "call_arguments": row.get("call_arguments"),
            "semantic_entry_identity": row.get("semantic_entry_identity"),
            "compiled_kernel_identity": row.get("compiled_kernel_identity"),
            "gpu_state_before": row.get("gpu_state_before"),
            "gpu_state_after": row.get("gpu_state_after"),
            "evidence_run_dir": row.get("_evidence_run_dir"),
        }
        if not all(
            math.isfinite(float(values[field]))
            for field in ("model_s", "measured_s", "signed_relative_error")
        ):
            raise ValueError(f"non-finite comparison for {kernel_class}")
        comparable.append(values)
    failures = [row for row in results if row.get("status") != "comparable"]
    summary = {
        "schema_version": "tileops-model-cupti-validation-summary/v2",
        "evidence_status": "formal",
        "formal_acceptance_eligible": True,
        "environment": environment,
        "override_runs": [str(path.resolve()) for path in arguments.override_run],
        "counts": {
            "expected": int(index["expected_case_count"]),
            "comparable": len(comparable),
            "within_25_percent": sum(row["within_25_percent"] for row in comparable),
            "over_25_percent": sum(not row["within_25_percent"] for row in comparable),
            "not_comparable": len(failures),
            "status": dict(sorted(Counter(row.get("status") for row in results).items())),
        },
        "by_input_size_tier": _aggregate(comparable, "input_size_tier"),
        "by_duration_band": _aggregate(comparable, "duration_band"),
        "by_family": _aggregate(comparable, "family"),
        "comparable_rows": comparable,
        "not_comparable_rows": failures,
    }
    summary["summary_digest"] = stable_json_digest(summary)
    arguments.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = arguments.output_prefix.with_suffix(".json")
    csv_path = arguments.output_prefix.with_suffix(".csv")
    markdown_path = arguments.output_prefix.with_suffix(".md")
    _write_json(json_path, summary)
    fields = list(comparable[0]) if comparable else ["kernel_class", "status"]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparable)
    markdown_path.write_text(_markdown_cn(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
