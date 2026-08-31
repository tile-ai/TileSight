"""Validate Stage-4 Work interpretation and official static assembly."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _resolve_symbol(name: str) -> Any:
    import importlib

    module_name, symbol_name = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _primfunc(value: Any) -> Any:
    import tvm
    import tvm.tirx

    if isinstance(value, tvm.tirx.PrimFunc):
        return value
    if isinstance(value, tvm.ir.IRModule):
        functions = tuple(
            function
            for function in value.functions.values()
            if isinstance(function, tvm.tirx.PrimFunc)
        )
        if len(functions) == 1:
            return functions[0]
    raise TypeError("Stage-4 anchor must resolve to exactly one PrimFunc")


def _work_summary(analysis: Any) -> dict[str, Any]:
    complete = tuple(
        item.work for item in analysis.interpreted_work if item.work is not None
    )
    return {
        "operation_work_count": len(analysis.interpreted_work),
        "complete_work_count": len(complete),
        "work_family_counts": dict(
            sorted(Counter(item.kind for item in complete).items())
        ),
        "total_flops_by_family": {
            kind: sum(item.flops for item in complete if item.kind == kind)
            for kind in sorted({item.kind for item in complete})
        },
        "total_bytes_by_family": {
            kind: sum(item.bytes for item in complete if item.kind == kind)
            for kind in sorted({item.kind for item in complete})
        },
    }


def _request_summary(report: Any) -> dict[str, Any]:
    return {
        "request_id": report.request_id,
        "scope": report.requested_scope,
        "readiness": report.readiness,
        "static_assembly": report.static_assembly_status,
        "official_probe": report.official_probe_status,
        "selected_region_count": len(report.selected_region_ids),
        "phase_count": (
            None
            if report.non_executable_summary is None
            else report.non_executable_summary.phase_count
        ),
        "actor_count": (
            None
            if report.non_executable_summary is None
            else report.non_executable_summary.actor_count
        ),
        "pipeline_buffer_count": (
            None
            if report.non_executable_summary is None
            else report.non_executable_summary.pipeline_buffer_count
        ),
        "blocker_codes": [item.code for item in report.blockers],
        "calibration_requirement_count": len(report.calibration_requirements),
        "structure_fingerprint": (
            None
            if report.static_closure_receipt is None
            else report.static_closure_receipt.structure_fingerprint
        ),
    }


def _normalized_non_pointwise(analysis: Any) -> list[Any]:
    return sorted(
        (
            item.work.kind,
            item.work.flops,
            item.work.bytes,
            tuple(
                value
                for value in item.work.attrs
                if value[0] != "tl.work.source_operation_ids"
            ),
        )
        for item in analysis.interpreted_work
        if item.work is not None and item.work.kind != "pointwise"
    )


def _ssa_summary(prepared: Any, request: Any) -> dict[str, Any]:
    from tilesight_for_tilelang.lowering.assembler import _assemble_periodic

    assembled = _assemble_periodic(prepared, request)
    buffer_count = 0
    writer_count = 0
    max_writers = 0
    pipeline_slots: list[int] = []
    phases_with_reads = 0
    phases_with_writes = 0
    for _region_id, item in assembled:
        loop = item.kernel_ir.launches[0].periodic_loops[0]
        buffer_count += len(loop.buffers)
        writers: dict[str, int] = {}
        for phase in loop.phases:
            phases_with_reads += bool(phase.reads)
            phases_with_writes += bool(phase.writes)
            for buffer in phase.writes:
                writers[buffer.qualified_name] = (
                    writers.get(buffer.qualified_name, 0) + 1
                )
        writer_count += len(writers)
        max_writers = max(max_writers, *writers.values(), 0)
        pipeline_slots.extend(item.capacity for item in loop.pipeline_buffers)
        if any(buffer.alias_group is None for buffer in loop.buffers):
            raise ValueError("SSA buffer lacks semantic alias_group")
    return {
        "buffer_count": buffer_count,
        "writer_buffer_count": writer_count,
        "maximum_writers_per_buffer": max_writers,
        "phases_with_reads": phases_with_reads,
        "phases_with_writes": phases_with_writes,
        "pipeline_capacities": sorted(pipeline_slots),
    }


def main() -> int:
    arguments = _arguments()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))

    from tilesight.arch import H200_SXM
    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.lowering import build_stage4_reports
    from tilesight_for_tilelang.lowering.assembler import _prepare, _request_templates
    from tilesight_for_tilelang.lowering.components import (
        builtin_work_component_registry,
    )

    arch = H200_SXM().set_to_microbench()
    errors: list[str] = []
    observations: list[dict[str, Any]] = []
    analyses: dict[str, Any] = {}
    for case in manifest["cases"]:
        case_id = case["case_id"]
        try:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case_id,
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            analysis, suite = build_stage4_reports(
                bundle.semantic,
                case_id=case_id,
                arch=arch,
                tilesight_revision=manifest["environment"]["tilesight_revision"],
            )
            analyses[case_id] = analysis
            expected = case["analysis_expected"]
            observed = (
                analysis.semantic_status,
                analysis.work_status,
                analysis.topology_status,
            )
            wanted = (expected["semantic"], expected["work"], expected["topology"])
            if observed != wanted:
                errors.append(f"{case_id}: analysis {observed!r} != {wanted!r}")
            expected_requests = {
                item["request_id"]: item
                for item in case["tilesight_readiness_expected"]["requests"]
            }
            if set(suite.reports) != set(expected_requests):
                errors.append(f"{case_id}: request inventory differs")
            for request_id, expected_request in expected_requests.items():
                report = suite.report(request_id)
                wanted_readiness = expected_request["readiness"]
                if report.readiness != wanted_readiness:
                    errors.append(
                        f"{case_id}/{request_id}: readiness differs from manifest"
                    )
                if wanted_readiness == "complete_except_cost" and (
                    report.static_assembly_status != "passed"
                    or report.official_probe_status
                    != expected_request["official_probe"]
                    or report.blockers
                ):
                    errors.append(f"{case_id}/{request_id}: static closure failed")
                if wanted_readiness == "not_ready" and (
                    report.static_assembly_status != "not_run"
                    or report.official_probe_status != "not_run"
                    or not report.blockers
                ):
                    errors.append(f"{case_id}/{request_id}: fail-closed policy failed")

            ssa = None
            if analysis.topology_status == "complete":
                prepared = _prepare(
                    bundle.semantic,
                    parameter_bindings=(),
                    registry=builtin_work_component_registry(),
                )
                periodic = tuple(
                    item
                    for item in _request_templates(prepared)
                    if item.scope == "periodic_dag"
                )
                if periodic:
                    ssa = _ssa_summary(prepared, periodic[0])
                    if ssa["maximum_writers_per_buffer"] > 1:
                        errors.append(f"{case_id}: SSA buffer has multiple writers")
            observations.append(
                {
                    "case_id": case_id,
                    "analysis": {
                        "semantic": analysis.semantic_status,
                        "work": analysis.work_status,
                        "topology": analysis.topology_status,
                    },
                    "work": _work_summary(analysis),
                    "requests": [
                        _request_summary(report) for report in suite.reports.values()
                    ],
                    "periodic_ssa": ssa,
                }
            )
        except Exception as error:  # noqa: BLE001 - executable gate boundary
            errors.append(f"{case_id}: {type(error).__name__}: {error}")

    try:
        from tileops.kernels.attention.gqa_fwd_ws import (
            _gqa_fwd_ws_persistent_causal_kernel,
        )

        builder = _gqa_fwd_ws_persistent_causal_kernel(
            1, 32, 32, 2048, 128, None, 50.0, "float16"
        )
        prim_func = _primfunc(builder.get_tir(block_m=128, block_n=128))
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="attention-persistent-softcap-50",
            target_arch=manifest["environment"]["target_arch"],
            specialization={"block_m": 128, "block_n": 128},
        )
        softcap_analysis, softcap_suite = build_stage4_reports(
            bundle.semantic,
            case_id="attention-persistent-softcap-50",
            arch=arch,
            tilesight_revision=manifest["environment"]["tilesight_revision"],
        )
        baseline = analyses["attention_persistent_b1_h32_s2048_d128_fp16"]
        if _normalized_non_pointwise(softcap_analysis) != _normalized_non_pointwise(
            baseline
        ):
            errors.append("softcap mutation changed non-pointwise Work")
        if (
            softcap_analysis.semantic_status,
            softcap_analysis.work_status,
            softcap_analysis.topology_status,
        ) != ("complete", "complete", "complete"):
            errors.append("softcap mutation is not analysis-complete")
        softcap_report = softcap_suite.report("attention.steady_middle.periodic")
        if softcap_report.readiness != "complete_except_cost":
            errors.append("softcap mutation is not statically ready")
        has_tanh = any(
            item.work is not None
            and item.work.kind == "pointwise"
            and "sfu.tanh.approx.f32" in str(item.work.attrs)
            for item in softcap_analysis.interpreted_work
        )
        if not has_tanh:
            errors.append("softcap mutation lacks typed tanh Work")
        observations.append(
            {
                "case_id": "attention-persistent-softcap-50",
                "analysis": {
                    "semantic": softcap_analysis.semantic_status,
                    "work": softcap_analysis.work_status,
                    "topology": softcap_analysis.topology_status,
                },
                "non_pointwise_work_equal_to_baseline": not any(
                    item == "softcap mutation changed non-pointwise Work"
                    for item in errors
                ),
                "typed_tanh_work": has_tanh,
                "request": _request_summary(softcap_report),
            }
        )
    except Exception as error:  # noqa: BLE001 - executable gate boundary
        errors.append(f"attention-softcap: {type(error).__name__}: {error}")

    result = {
        "schema_version": "dag-lowering-stage4-readiness-gate/v1",
        "status": "pass" if not errors else "fail",
        "tilesight_revision": manifest["environment"]["tilesight_revision"],
        "observations": observations,
        "errors": errors,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
