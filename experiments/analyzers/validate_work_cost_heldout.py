"""Validate Work-cost completion latency against excluded CUPTI workloads."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tilesight_for_tilelang.lowering.contracts import CalibrationRequirement
from tilesight_for_tilelang.lowering.costs import (
    TileLangWorkloadCostOracle,
    WorkCostEnvironment,
    load_work_cost_profile,
)


@dataclass(frozen=True)
class _Work:
    kind: str
    flops: float
    bytes: float
    attrs: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class _Phase:
    name: str
    work: _Work


POINTWISE_CASES = (
    (
        "pointwise-arithmetic-32x128-heldout-20260901",
        "pointwise.cuda.operation-mix.v1",
        (
            ("arithmetic", "tirx.multiply", "float32", 1),
            ("arithmetic", "tirx.add", "float32", 1),
        ),
    ),
    (
        "pointwise-compare-conversion-32x128-heldout-20260901",
        "pointwise.cuda.operation-mix.v1",
        (
            ("conversion", "tirx.cast", "float32", 2),
            ("compare", "tirx.less", "float32", 1),
            ("select_predicate", "tirx.select", "float32", 1),
            ("arithmetic", "tirx.negate", "float32", 1),
        ),
    ),
    (
        "pointwise-exp2-32x128-heldout-20260901",
        "pointwise.cuda-sfu.operation-mix.v1",
        (
            ("arithmetic", "tirx.multiply", "float32", 1),
            ("arithmetic", "tirx.subtract", "float32", 1),
            ("sfu", "tirx.exp2", "float32", 1),
        ),
    ),
    (
        "pointwise-tanh-32x128-heldout-20260901",
        "pointwise.cuda-sfu.operation-mix.v1",
        (
            ("arithmetic", "tirx.divide", "float32", 1),
            ("sfu", "sfu.tanh.approx.f32", "float32", 1),
            ("arithmetic", "tirx.multiply", "float32", 1),
        ),
    ),
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _resolve(
    profile: Any,
    environment: WorkCostEnvironment,
    calibration_id: str,
    overrides: dict[str, Any],
) -> float:
    model = next(
        item for item in profile.models if item.calibration_id == calibration_id
    )
    key = dict(model.selector_fields)
    defaults = {
        "tl.work.dtype": "float32",
        "tl.work.logical_elements": 4096,
        "tl.work.expression_signature": (
            ("arithmetic", "tirx.add", "float32", 1),
        ),
        "tl.work.domain_shape": (32, 128),
        "tl.work.reduction_axis": 1,
        "tl.work.combine_count": 4064,
        "tl.work.finalize_count": 32,
        "tl.work.flops": 0,
        "tl.work.bytes": 0,
        "tl.topology.semantic_threads": 128,
        "tl.topology.pipeline_stages": 1,
        "tl.topology.dependency_pattern": "held_out_validation",
    }
    for name in (*model.variable_fields, *model.invariant_fields):
        key[name] = defaults[name]
    key.update(overrides)
    if model.model_kind == "pointwise_operation_mix":
        key["tl.work.flops"] = key["tl.work.logical_elements"] * sum(
            item[3] for item in key["tl.work.expression_signature"]
        )
    elif model.model_kind == "reduction_workload":
        shape = key["tl.work.domain_shape"]
        axis = key["tl.work.reduction_axis"]
        finalize = prod(item for index, item in enumerate(shape) if index != axis)
        key["tl.work.finalize_count"] = finalize
        key["tl.work.combine_count"] = finalize * (shape[axis] - 1)
        key["tl.work.flops"] = key["tl.work.combine_count"]
    contract = profile.context_contract(model.context_contract_id)
    requirement = CalibrationRequirement(
        phase_id="phase.held_out",
        component_id=model.component_id,
        calibration_key_fields=tuple(sorted(key.items())),
        logical_resources=model.logical_resources,
        context_fields=(*contract.variable_fields, *contract.invariant_fields),
    )
    attrs = tuple(
        (name, value)
        for name, value in key.items()
        if name.startswith("tl.work.")
        and name not in {"tl.work.kind", "tl.work.flops", "tl.work.bytes"}
    )
    phase = _Phase(
        "phase.held_out",
        _Work(key["tl.work.kind"], key["tl.work.flops"], key["tl.work.bytes"], attrs),
    )
    resolution = TileLangWorkloadCostOracle(
        (requirement,), profile, environment
    ).try_resolve_evidence(phase)
    if resolution.evidence is None:
        raise ValueError(resolution.diagnostics[0].message)
    return resolution.evidence.latency_s


def main() -> int:
    arguments = _arguments()
    profile_path = arguments.profile.resolve()
    profile = load_work_cost_profile(profile_path)
    environment = WorkCostEnvironment(
        target_arch=profile.target_arch,
        gpu_name=profile.gpu_name,
        sm_clock_mhz=profile.sm_clock_mhz,
        clock_lock_state=profile.clock_lock_state,
        physical_sm_count=profile.physical_sm_count,
        tilelang_version=profile.tilelang_versions[0],
    )
    cases = [
        (source_id, calibration_id, {"tl.work.expression_signature": signature})
        for source_id, calibration_id, signature in POINTWISE_CASES
    ]
    cases.extend(
        (
            f"reduction-{kind}-32x128-heldout-20260901",
            f"reduction.{kind}.fp32.v2",
            {"tl.work.domain_shape": (32, 128)},
        )
        for kind in ("sum", "max")
    )
    observations: list[dict[str, Any]] = []
    errors: list[str] = []
    for source_id, calibration_id, overrides in cases:
        source = profile.source(source_id)
        provenance = dict(source.provenance)
        measured = json.loads(
            (profile_path.parent / source.path).read_text(encoding="utf-8")
        )["dependent_latency_s_per_iteration"]
        predicted = _resolve(profile, environment, calibration_id, overrides)
        relative_error = abs(predicted / measured - 1)
        limit = provenance["relative_error_limit"]
        passed = (
            provenance.get("calibration_parameters_consumed") is False
            and relative_error <= limit
        )
        if not passed:
            errors.append(
                f"{source_id}: relative error {relative_error:.6f} exceeds {limit}"
            )
        observations.append(
            {
                "source_id": source_id,
                "calibration_id": calibration_id,
                "measured_s": measured,
                "predicted_s": predicted,
                "relative_error": relative_error,
                "relative_error_limit": limit,
                "excluded_from_fitting": provenance.get(
                    "calibration_parameters_consumed"
                )
                is False,
                "status": "passed" if passed else "failed",
            }
        )
    report = {
        "schema_version": "tl.work-cost-held-out-validation/v1",
        "status": "passed" if not errors else "failed",
        "profile_id": profile.profile_id,
        "profile_digest": profile.profile_digest,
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
