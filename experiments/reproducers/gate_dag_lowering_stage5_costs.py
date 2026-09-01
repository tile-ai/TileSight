"""Validate Stage-5 workload-native cost coverage on the frozen anchors."""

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
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--observed-sm-clock-mhz", type=int, required=True)
    parser.add_argument(
        "--clock-lock-state", choices=("locked", "unlocked"), required=True
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _resolution_summary(item: Any) -> dict[str, Any]:
    evidence = item.evidence
    return {
        "phase_id": item.phase_id,
        "status": item.status,
        "diagnostics": [
            {"code": diagnostic.code, "message": diagnostic.message}
            for diagnostic in item.diagnostics
        ],
        "calibration_id": None if evidence is None else evidence.calibration_id,
        "source_id": None if evidence is None else evidence.source_id,
        "latency_s": None if evidence is None else evidence.latency_s,
        "resources": (
            []
            if evidence is None
            else [
                {
                    "resource": resource.resource,
                    "service_time_s": resource.service_time_s,
                    "offset_s": resource.offset_s,
                }
                for resource in evidence.resources
            ]
        ),
        "key_digest": None if evidence is None else evidence.key_digest,
        "context_digest": None if evidence is None else evidence.context_digest,
    }


def main() -> int:
    arguments = _arguments()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))

    import tilelang
    import torch
    from tilesight.arch import H200_SXM

    from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
        _primfunc,
        _resolve_symbol,
    )
    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.lowering.assembler import _build_costed_programs
    from tilesight_for_tilelang.lowering.costs import (
        WorkCostEnvironment,
        load_work_cost_profile,
    )

    profile = load_work_cost_profile(arguments.profile)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    environment = WorkCostEnvironment(
        target_arch=manifest["environment"]["target_arch"],
        gpu_name=device.name,
        sm_clock_mhz=arguments.observed_sm_clock_mhz,
        clock_lock_state=arguments.clock_lock_state,
        physical_sm_count=device.multi_processor_count,
        tilelang_version=tilelang.__version__,
    )
    profile.validate_environment(environment)
    arch = H200_SXM().set_to_microbench()
    errors: list[str] = []
    observations: list[dict[str, Any]] = []
    expected_complete = {
        "gemm_1024_fp16": {"gemm.periodic", "gemm.full_native"},
        "attention_persistent_b1_h32_s2048_d128_fp16": {
            "attention.steady_middle.periodic"
        },
        "reduce_sum_4096x1024_fp16": {"reduce.full_native"},
        "conv2d_1x1_n1_c128_h64_w64_o256_fp16": {"conv1x1.full_native"},
        "fft_c2c_batch1024_n1024_complex64": set(),
    }
    models_by_id = {item.calibration_id: item for item in profile.models}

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
            analysis, readiness, programs = _build_costed_programs(
                bundle.semantic,
                case_id=case_id,
                profile=profile,
                environment=environment,
                arch=arch,
                tilesight_revision=manifest["environment"]["tilesight_revision"],
            )
            by_request = {item.coverage.request_id: item for item in programs}
            if set(by_request) != expected_complete[case_id]:
                errors.append(
                    f"{case_id}: cost request inventory {sorted(by_request)} differs "
                    f"from {sorted(expected_complete[case_id])}"
                )
            case_reports: list[dict[str, Any]] = []
            for request_id, item in by_request.items():
                coverage = item.coverage
                if coverage.cost_status != "complete":
                    errors.append(
                        f"{case_id}/{request_id}: cost status is {coverage.cost_status}"
                    )
                if any(phase.timing is not None for phase in item.assembled.phases):
                    errors.append(
                        f"{case_id}/{request_id}: production phase contains static timing"
                    )
                if len(coverage.resolutions) != len(item.assembled.phases):
                    errors.append(
                        f"{case_id}/{request_id}: cost evidence does not cover every phase"
                    )
                evidence = tuple(
                    resolution.evidence
                    for resolution in coverage.resolutions
                    if resolution.evidence is not None
                )
                if len({record.phase_id for record in evidence}) != len(evidence):
                    errors.append(f"{case_id}/{request_id}: duplicate phase evidence")
                if any(record.profile_digest != profile.profile_digest for record in evidence):
                    errors.append(f"{case_id}/{request_id}: profile digest drift")
                declared = {
                    requirement.phase_id: set(requirement.logical_resources)
                    for requirement in readiness.report(request_id).calibration_requirements
                }
                for record in evidence:
                    observed_resources = {resource.resource for resource in record.resources}
                    if observed_resources != declared[record.phase_id]:
                        errors.append(
                            f"{case_id}/{request_id}/{record.phase_id}: resource mismatch"
                        )
                    if record.calibration_id.startswith("transfer."):
                        floor = dict(
                            models_by_id[record.calibration_id].parameters
                        )["clock_period_s"]
                        if record.latency_s < floor:
                            errors.append(
                                f"{case_id}/{request_id}/{record.phase_id}: transfer "
                                f"completion {record.latency_s} is below floor {floor}"
                            )
                case_reports.append(
                    {
                        "request_id": request_id,
                        "cost_status": coverage.cost_status,
                        "estimate_scope": coverage.estimate_scope,
                        "phase_count": len(coverage.resolutions),
                        "calibration_counts": dict(
                            sorted(
                                Counter(
                                    record.calibration_id for record in evidence
                                ).items()
                            )
                        ),
                        "resource_counts": dict(
                            sorted(
                                Counter(
                                    resource.resource
                                    for record in evidence
                                    for resource in record.resources
                                ).items()
                            )
                        ),
                        "calibration_keys": [
                            {
                                "phase_id": requirement.phase_id,
                                "fields": dict(requirement.calibration_key_fields),
                            }
                            for requirement in readiness.report(
                                request_id
                            ).calibration_requirements
                        ],
                        "resolutions": [
                            _resolution_summary(resolution)
                            for resolution in coverage.resolutions
                        ],
                    }
                )
            if case_id.startswith("fft_"):
                unresolved = readiness.report("fft.unresolved")
                if unresolved.readiness != "not_ready" or by_request:
                    errors.append("FFT must remain not-requested and cost-free")
            observations.append(
                {
                    "case_id": case_id,
                    "analysis_status": {
                        "semantic": analysis.semantic_status,
                        "work": analysis.work_status,
                        "topology": analysis.topology_status,
                    },
                    "requests": case_reports,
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
        analysis, readiness, programs = _build_costed_programs(
            bundle.semantic,
            case_id="attention-persistent-softcap-50",
            profile=profile,
            environment=environment,
            arch=arch,
            tilesight_revision=manifest["environment"]["tilesight_revision"],
        )
        request_id = "attention.steady_middle.periodic"
        program = next(
            (item for item in programs if item.coverage.request_id == request_id),
            None,
        )
        if program is None or program.coverage.cost_status != "complete":
            errors.append("softcap attention does not have complete periodic cost")
        requirement = readiness.report(request_id).calibration_requirements
        has_tanh = any(
            any(
                type(value) is str and "tanh" in value
                for expression in dict(item.calibration_key_fields).get(
                    "tl.work.expression_signature", ()
                )
                for value in expression
            )
            for item in requirement
        )
        if not has_tanh:
            errors.append("softcap attention calibration keys do not preserve tanh")
        observations.append(
            {
                "case_id": "attention-persistent-softcap-50",
                "analysis_status": {
                    "semantic": analysis.semantic_status,
                    "work": analysis.work_status,
                    "topology": analysis.topology_status,
                },
                "requests": (
                    []
                    if program is None
                    else [
                        {
                            "request_id": request_id,
                            "cost_status": program.coverage.cost_status,
                            "estimate_scope": program.coverage.estimate_scope,
                            "phase_count": len(program.coverage.resolutions),
                            "contains_tanh_key": has_tanh,
                            "expression_signatures": [
                                dict(item.calibration_key_fields).get(
                                    "tl.work.expression_signature", ()
                                )
                                for item in requirement
                                if "tl.work.expression_signature"
                                in dict(item.calibration_key_fields)
                            ],
                            "resolutions": [
                                _resolution_summary(resolution)
                                for resolution in program.coverage.resolutions
                            ],
                        }
                    ]
                ),
            }
        )
    except Exception as error:  # noqa: BLE001 - executable gate boundary
        errors.append(f"attention-persistent-softcap-50: {type(error).__name__}: {error}")

    report = {
        "schema_version": "dag-lowering-stage5-cost-gate/v1",
        "status": "passed" if not errors else "failed",
        "observed_environment": {
            "target_arch": environment.target_arch,
            "gpu_name": environment.gpu_name,
            "sm_clock_mhz": environment.sm_clock_mhz,
            "clock_lock_state": environment.clock_lock_state,
            "physical_sm_count": environment.physical_sm_count,
            "tilelang_version": environment.tilelang_version,
        },
        "profile": {
            "profile_id": profile.profile_id,
            "profile_digest": profile.profile_digest,
            "target_arch": profile.target_arch,
            "gpu_name": profile.gpu_name,
            "sm_clock_mhz": profile.sm_clock_mhz,
            "clock_lock_state": profile.clock_lock_state,
            "physical_sm_count": profile.physical_sm_count,
        },
        "observations": observations,
        "errors": errors,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
