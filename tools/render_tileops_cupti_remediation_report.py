"""Render a readable, case-complete TileOps model/CUPTI remediation report."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from analyze_tileops_model_cupti_baseline import (
    _flat_rows,
    verify_analysis_artifact_contract,
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("analysis must be a JSON object")
    return value


def _kernel_name(row: dict[str, Any]) -> str:
    return str(row["kernel_class"]).rsplit(".", 1)[-1]


def _initial_analysis(row: dict[str, Any]) -> str:
    """Return an evidence-scoped hypothesis, never a fitted correction."""

    name = _kernel_name(row)
    family = str(row["family"])
    model_us = float(row["model_s"]) * 1e6
    measured_us = float(row["measured_s"]) * 1e6
    waves = int(row.get("native", {}).get("waves") or 0)
    error = float(row["signed_relative_error"])

    if error > 0.25:
        if name == "GroupedGemmKernel":
            return (
                "重复投影已消除，但仍高估约两倍；优先核查跨 CTA 的 A/B 数据复用、"
                "实际内存层级和单 CTA 周期成本，不能再改重复次数。"
            )
        if name == "SinusoidalFwdKernel":
            return (
                "模型按完整并行域计费，而写入谓词只激活其中一部分；需核对谓词后的"
                "有效元素数是否同时约束计算量和访存量。"
            )
        if name == "GeluTanhAndMulFwdKernel":
            return (
                "多 wave 的 tanh 复合计算高估；需用独立 SFU 链测量核对有效操作数、"
                "依赖链长度和每 wave 组合，不能从该 kernel 反推单价。"
            )
        return "模型高估；逐 phase 核对有效工作量、重复次数和所选定标项。"

    if family == "engram":
        return (
            "索引 gather 被按理想合并访存处理；需从地址表达式估算实际内存事务放大，"
            "并在无法证明时给出范围。"
        )
    if family in {"reduction", "pool"} and measured_us >= 3.0:
        return (
            "吞吐斜率不能覆盖短 reduction/pool 的同步与完成延迟；需独立测量 phase "
            "启动、barrier/reduction 链和少量 CTA 的执行边界。"
        )
    if "recurrence" in family or family == "mamba":
        return (
            "短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数"
            "和 active CTA 独立定标。"
        )
    if family in {"gemm", "convolution", "gemm_w4a16", "gemm_w4a16_decode"}:
        return (
            "主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例"
            "分离的矩阵乘/卷积工作负载测量这些边界。"
        )
    if waves > 1:
        return (
            "多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和"
            "最后一波，不应用统一常数修补。"
        )
    if model_us < 2.0 and measured_us < 3.0:
        return (
            "模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/"
            "最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。"
        )
    if family == "elementwise":
        return (
            "逐元素 phase 的启动或 SFU/转换依赖链完成延迟不足；需按操作组合和工作量"
            "检查独立 microbenchmark。"
        )
    return "模型低估；需逐 phase 核对完成延迟、资源服务量和有限循环边界。"


def render(
    analysis: dict[str, Any],
    *,
    model_revision: str,
    model_scan_path: str,
    cupti_summary_path: str,
) -> str:
    rows = list(analysis["comparable_cases"])
    failing = [row for row in rows if not row["within_25_percent"]]
    passing = [row for row in rows if row["within_25_percent"]]
    counts = analysis["counts"]
    environment = analysis.get("environment", {})
    identity = environment.get("run_identity", {}).get("payload", {})
    gpu = identity.get("gpu_contract", {})
    measurement = identity.get("measurement_contract", {})
    family_counts = Counter(str(row["family"]) for row in failing)
    direction_counts = Counter(
        "高估" if float(row["signed_relative_error"]) > 0 else "低估"
        for row in failing
    )
    issue_labels = {
        "SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION": "单波执行低估",
        "MULTI_WAVE_COMPOSITION_UNDERPREDICTION": "多波组合低估",
        "PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE": "phase 工作量或成本高估",
        "ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE": "访存或重复次数高估",
        "PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE": (
            "周期图与完整 kernel 成本不一致"
        ),
    }

    lines = [
        "# TileOps 全仓模型与 CUPTI 暂定诊断分析",
        "",
        (
            "> CUPTI 测量证据本身满足正式捕获合同；但旧测量与新预测尚未通过独立于"
            "预测版本的 StableWorkloadIdentity 连接。因此误差表只用于形成待验证假设，"
            "不属于正式跨版本比较或最终验收。"
        ),
        "",
        f"- `analysis_digest={analysis['analysis_digest']}`",
        f"- `comparison_status={analysis['comparison_status']}`",
        f"- `measurement_evidence_formal={analysis['measurement_evidence_formal']}`",
        f"- `cross_version_identity_verified={analysis['cross_version_identity_verified']}`",
        f"- `prediction_identity_verified={analysis['prediction_identity_verified']}`",
        f"- `measurement_identity_verified={analysis['measurement_identity_verified']}`",
        f"- `formal_comparison_eligible={analysis['formal_comparison_eligible']}`",
        f"- `formal_acceptance_eligible={analysis['formal_acceptance_eligible']}`",
        "",
        "## 结果",
        "",
        f"- 可比较 kernel：{counts['comparable']}/{counts['expected']}。",
        f"- 误差不超过 25%：{counts['within_25_percent']} 个。",
        (
            f"- 误差超过 25%：{counts['over_25_percent']} 个；其中"
            f"{direction_counts['低估']} 个低估、{direction_counts['高估']} 个高估。"
        ),
        (
            f"- CUPTI 测量证据满足正式合同：`{analysis['measurement_evidence_formal']}`；"
            f"稳定 workload 身份连接：`{analysis['cross_version_identity_verified']}`；"
            f"prediction 身份绑定：`{analysis['prediction_identity_verified']}`；"
            f"measurement 身份绑定：`{analysis['measurement_identity_verified']}`；"
            f"正式跨版本比较可用：`{analysis['formal_comparison_eligible']}`。"
        ),
        (
            "- 本轮在全仓总体上包含小、中、大输入，但每个 kernel class 只有一个官方测例；"
            "最终逐 workload 的 3×3 尺度验收清单尚未冻结。"
        ),
        "",
        (
            "暂定连接显示 GQA 的完整 kernel 预测进入误差范围，也显示 GroupedGemm 原先的 "
            "64 倍访存重复投影已经消失；这些跨版本数值仍需稳定 workload 身份重测确认。"
            "短 kernel 的完整执行边界尚未定标，因此当前通过率主要用于定位定标缺口。"
        ),
        "",
        "## 测试条件",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 当前模型 revision | `{model_revision}` |",
        f"| TileOps revision | `{identity.get('sources', {}).get('tileops', {}).get('revision')}` |",
        f"| TileSight source SHA-256 | `{identity.get('sources', {}).get('tilesight', {}).get('source_sha256')}` |",
        f"| GPU | {gpu.get('name')}，物理 GPU {gpu.get('physical_gpu_index')}，`{gpu.get('uuid')}` |",
        f"| 锁频 | SM {gpu.get('expected_sm_clock_mhz')} MHz；显存 {gpu.get('expected_memory_clock_mhz')} MHz |",
        f"| 计时 | {measurement.get('timing_source')}；不用 CUDA event |",
        f"| 预热/采样 | {measurement.get('warmup_launches')} / {measurement.get('requested_captured_launches')} 次；比较中位数 |",
        f"| 输入地址 | 每次采样互不重叠：`{measurement.get('disjoint_input_addresses')}` |",
        f"| 捕获校验 | 精确匹配编译产物函数名：`{measurement.get('compiled_artifact_exact_symbol_required')}`；GPU 干扰采样间隔 {measurement.get('gpu_monitor_interval_seconds')} s |",
        f"| CUPTI 汇总 | `{cupti_summary_path}` |",
        f"| 当前模型扫描 | `{model_scan_path}` |",
        f"| CUPTI 汇总摘要 | `{analysis.get('source_summary_digest')}` |",
        "",
        "总体输入规模覆盖：",
        "",
        "| 输入规模 | 案例数 |",
        "|---|---:|",
    ]
    for group in analysis.get("source_size_groups", []):
        lines.append(f"| {group.get('input_size_tier')} | {group.get('case_count')} |")
    lines.extend(
        [
            "",
            "总体实测时长覆盖：",
            "",
            "| CUPTI 时长 | 案例数 |",
            "|---|---:|",
        ]
    )
    for group in analysis.get("source_duration_groups", []):
        lines.append(f"| {group.get('duration_band')} | {group.get('case_count')} |")
    lines.extend(
        [
        "",
        "## 超限问题汇总",
        "",
        "| 初步类别 | 数量 |",
            "|---|---:|",
        ]
    )
    for code, count in sorted(Counter(row["issue_code"] for row in failing).items()):
        lines.append(f"| {issue_labels.get(code, code)} | {count} |")
    lines.extend(["", "按现有 TileOps 目录归组的数量：", ""])
    lines.extend(f"- {family}：{count}。" for family, count in family_counts.most_common())
    lines.extend(
        [
            "",
            (
                "上述归组只用于安排验证，不把目录名作为模型分派条件。真正的修正只能依赖 "
                "phase、工作量、地址、循环、依赖和物理资源等事实。"
            ),
            "",
            "## 每个超限案例",
            "",
            "| kernel | 测例 | 模型 (µs) | CUPTI P10/中位/P90 (µs) | 误差 | 执行波数 | 驻留上限/本波有效值 | 初步分析 |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in sorted(failing, key=lambda item: float(item["absolute_relative_error"]), reverse=True):
        native = row.get("native", {})
        note = _initial_analysis(row).replace("|", "\\|")
        test_id = str(row["test_id"]).replace("|", "\\|")
        lines.append(
            f"| `{row['kernel_class']}` | `{test_id}` | {float(row['model_s']) * 1e6:.3f} | "
            f"{float(row['cupti_p10_s']) * 1e6:.3f} / {float(row['measured_s']) * 1e6:.3f} / "
            f"{float(row['cupti_p90_s']) * 1e6:.3f} | {float(row['signed_relative_error']):+.1%} | "
            f"{native.get('waves')} | {native.get('resident_ctas_per_sm')}/"
            f"{native.get('effective_resident_ctas_per_sm')} | {note} |"
        )
    lines.extend(
        [
            "",
            "## 已在误差范围内的案例",
            "",
            "| kernel | 模型 (µs) | CUPTI 中位数 (µs) | 误差 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in sorted(passing, key=lambda item: str(item["kernel_class"])):
        lines.append(
            f"| `{row['kernel_class']}` | {float(row['model_s']) * 1e6:.3f} | "
            f"{float(row['measured_s']) * 1e6:.3f} | "
            f"{float(row['signed_relative_error']):+.1%} |"
        )
    lines.extend(
        [
            "",
            "## 本轮不能得出的结论",
            "",
            "- 不能用这 134 个验收测例拟合成本后，再用同一批测例证明准确。",
            "- 不能给所有 kernel 统一加一个常数；reduction、SFU、GEMM 边界和不规则访存不是同一问题。",
            "- 不能按 kernel 类名写修补规则；类名只用于报告定位。",
            "- 当前一类一个官方测例不能代替最终的小/中/大矩阵；最终清单必须在拟合前冻结。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-scan-path", required=True)
    parser.add_argument("--cupti-summary-path", required=True)
    arguments = parser.parse_args()
    analysis = _read(arguments.analysis)
    text = render(
        analysis,
        model_revision=arguments.model_revision,
        model_scan_path=arguments.model_scan_path,
        cupti_summary_path=arguments.cupti_summary_path,
    )
    verify_analysis_artifact_contract(analysis, _flat_rows(analysis), text)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
