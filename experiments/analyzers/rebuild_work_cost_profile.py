"""Rebuild the Work-cost manifest from its digest-bound source payloads.

The generated manifest deliberately duplicates parameter values only together
with an exact JSON-pointer projection.  The runtime loader rejects any drift
between the two, so the source payload remains authoritative.
"""

from __future__ import annotations

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _pointwise_payload(pack: Path) -> dict[str, Any]:
    path = pack / "payloads" / "pointwise-operation-model.json"
    payload = _load(path)
    if "cta_latency_s_per_lane_op" not in payload:
        logical = payload.pop("cta_latency_s_per_logical_op")
        threads = 128
        payload["cta_latency_s_per_lane_op"] = {
            name: value * threads for name, value in logical.items()
        }
    payload["startup_s"] = 1e-15
    payload["clock_period_s"] = 1.0 / float(payload["target"]["sm_clock_mhz"] * 1e6)
    payload["latency_domain"] = {
        "calibration_semantic_threads": 128,
        "formula": "ceil(logical_elements / semantic_threads) * operation_count * lane_op_coefficient",
    }
    arithmetic_profile = _load(pack / "payloads" / "arithmetic-64x128.profile.json")
    arithmetic_operations = 2 * arithmetic_profile["key"]["logical_elements"]
    payload["device_rates_per_s"]["scalar_cuda"] = (
        arithmetic_operations
        * arithmetic_profile["key"]["sm_count"]
        / arithmetic_profile["dependent_latency_s_per_iteration"]
    )
    payload["resource_rate_derivation"] = {
        "scalar_cuda": (
            "132-CTA effective logical-operation throughput from the digest-bound "
            "64x128 arithmetic workload slope"
        ),
        "sfu": "pinned TileSight H200 capacity; operation latency remains workload-calibrated",
    }
    payload["validity"] = {
        "supported_dtypes": ["bool", "float16", "float32", "int32"],
        "supported_sfu_by_component": {
            "cuda": [],
            "cuda_sfu": ["tirx.exp2", "sfu.tanh.approx.f32"],
        },
        "held_out_relative_error_limit": 0.25,
        "dtype_migration_assumption": (
            "latency coefficients are measured on float32; bool, float16 and int32 "
            "reuse the same semantic operation-category coefficients and remain an "
            "explicit, unmeasured migration assumption"
        ),
    }
    source_ids = {
        "arithmetic_64x128": "pointwise-arithmetic-64x128-20260901",
        "compare_conversion_64x128": "pointwise-compare-conversion-64x128-20260901",
        "exp2_chain_64x128": "pointwise-exp2-64x128-20260901",
        "tanh_chain_64x128": "pointwise-tanh-64x128-20260901",
        "tilesight_h200_capacity_snapshot": "tilesight-h200-capacities-c8be8db",
    }
    previous = payload.pop("input_payload_digests", None)
    if previous is not None:
        payload["input_sources"] = {
            source_ids[name]: digest for name, digest in previous.items()
        }
    _write(path, payload)
    return payload


def _transfer_payload(pack: Path) -> dict[str, Any]:
    path = pack / "payloads" / "transfer-workload-model.json"
    payload = _load(path)
    payload["startup_s_by_path"] = {
        name: 0.0 for name in payload["device_bandwidth_bytes_per_s"]
    }
    payload["clock_period_s"] = 1.0 / float(payload["target"]["sm_clock_mhz"] * 1e6)
    _write(path, payload)
    return payload


def _tensor_payload(pack: Path) -> dict[str, Any]:
    path = pack / "payloads" / "tensor-workload-model.json"
    payload = _load(path)
    payload["validity"] = {
        "bound": "achievable",
        "shape_scaling": "linear_flops",
        "operand_orientation_assumption": "migrated_capacity_assumption",
    }
    _write(path, payload)
    return payload


def _reduction_payload(
    pack: Path, pointwise: dict[str, Any]
) -> dict[str, Any]:
    specs = {
        "sum_64x128": "reduce_sum-64x128.profile.json",
        "max_64x128": "reduce_max-64x128.profile.json",
        "sum_8x1024": "reduce_sum-8x1024.profile.json",
    }
    axis_models: dict[str, dict[str, Any]] = {"sum": {}, "max": {}}
    inputs: dict[str, str] = {}
    for name, filename in specs.items():
        raw = _load(pack / "payloads" / filename)
        inputs[name] = _digest(raw)
        combine = float(raw["key"]["combine_count"])
        finalize = float(raw["key"]["finalize_count"])
        coefficient = raw["dependent_latency_s_per_iteration"] / (
            combine + finalize
        )
        kind = "max" if name.startswith("max_") else "sum"
        axis_extent = str(raw["key"]["domain_shape"][1])
        axis_models[kind][axis_extent] = {
            "startup_s": 1e-15,
            "cta_s_per_work_item": coefficient,
            "device_combines_per_s": (
                raw["key"]["sm_count"]
                * (combine + finalize)
                / raw["dependent_latency_s_per_iteration"]
            ),
            "reference_threads": raw["key"]["semantic_threads"],
            "reference_domain_shape": raw["key"]["domain_shape"],
            "reference_latency_s": raw["dependent_latency_s_per_iteration"],
        }
    models = {
        kind: {
            "axis_models": values,
            "reference_threads": 128,
            "clear_cta_s_per_output": pointwise[
                "cta_latency_s_per_lane_op"
            ]["assignment"],
            "clear_device_ops_per_s": pointwise["device_rates_per_s"][
                "scalar_cuda"
            ],
        }
        for kind, values in axis_models.items()
    }
    payload = {
        "schema_version": "tl.reduction-workload-model/v1",
        "target": pointwise["target"],
        "models": models,
        "input_sources": {
            "reduction-sum-64x128-20260901": inputs["sum_64x128"],
            "reduction-max-64x128-20260901": inputs["max_64x128"],
            "reduction-sum-8x1024-20260901": inputs["sum_8x1024"],
            "pointwise-operation-model-20260901": _digest(pointwise),
        },
        "timing_source": "CUPTI activity; clear composition from the digest-bound pointwise model",
        "validity": {
            "held_out_relative_error_limit": 0.21,
            "row_scaling": "linear_work_items",
            "supported_reduction_axis_extents": {
                kind: sorted(int(item) for item in values)
                for kind, values in axis_models.items()
            },
        },
    }
    _write(pack / "payloads" / "reduction-workload-model.json", payload)
    return payload


def _parameter_spec(
    calibration_id: str,
    *,
    tensor: dict[str, Any],
    transfer: dict[str, Any],
    pointwise: dict[str, Any],
    reduction: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, str]]:
    if calibration_id.startswith("tensor."):
        reference = {
            "tensor.generic.fp16-accfp32.v1": "generic_m128_n128_k32",
            "tensor.generic-transpose-b-false.fp16-accfp32.v1": "generic_m128_n128_k32",
            "tensor.attention-qk.fp16-accfp32.v1": "wgmma_qk_m64_n128_k128",
            "tensor.attention-pv.fp16-accfp32.v1": "wgmma_pv_m64_n128_k128",
        }[calibration_id]
        values = {
            "device_tensor_flops_per_s": tensor["device_tensor_flops_per_s"],
            "reference_flops": tensor["reference_workloads"][reference][
                "reference_flops"
            ],
            "reference_latency_s": tensor["reference_workloads"][reference][
                "dependent_latency_s"
            ],
        }
        projection = {
            "device_tensor_flops_per_s": "/device_tensor_flops_per_s",
            "reference_flops": f"/reference_workloads/{reference}/reference_flops",
            "reference_latency_s": f"/reference_workloads/{reference}/dependent_latency_s",
        }
        return "tensor-workload-model-20260901", values, projection

    if calibration_id.startswith("transfer."):
        if calibration_id == "transfer.copy.global-fragment.v1":
            values = {
                "device_bandwidth_bytes_per_s": transfer[
                    "global_fragment_profile"
                ]["effective_device_bandwidth_bytes_per_s"],
                "startup_s": transfer["global_fragment_profile"]["startup_s"],
                "clock_period_s": transfer["global_fragment_profile"][
                    "clock_period_s"
                ],
            }
            projection = {
                "device_bandwidth_bytes_per_s": (
                    "/effective_device_bandwidth_bytes_per_s"
                ),
                "startup_s": "/startup_s",
                "clock_period_s": "/clock_period_s",
            }
            return "global-fragment-stream-64x128-20260901", values, projection
        path_name = {
            "transfer.copy.global-shared.v1": "global_to_dynamic_shared",
            "transfer.tma.global-shared.v1": "global_to_dynamic_shared",
            "transfer.copy.fragment-shared.v1": "fragment_to_dynamic_shared",
            "transfer.copy.shared-global.v1": "dynamic_shared_to_global",
            "transfer.copy.fragment-global.v1": "fragment_to_global",
            "transfer.copy.fragment-fragment.v1": "fragment_to_fragment",
        }[calibration_id]
        values = {
            "device_bandwidth_bytes_per_s": transfer[
                "device_bandwidth_bytes_per_s"
            ][path_name],
            "startup_s": transfer["startup_s_by_path"][path_name],
            "clock_period_s": transfer["clock_period_s"],
        }
        projection = {
            "device_bandwidth_bytes_per_s": f"/device_bandwidth_bytes_per_s/{path_name}",
            "startup_s": f"/startup_s_by_path/{path_name}",
            "clock_period_s": "/clock_period_s",
        }
        return "transfer-workload-model-20260901", values, projection

    if calibration_id.startswith("pointwise."):
        values = {
            "startup_s": pointwise["startup_s"],
            "device_rates_per_s": pointwise["device_rates_per_s"],
            "cta_latency_s_per_lane_op": pointwise[
                "cta_latency_s_per_lane_op"
            ],
            "clock_period_s": pointwise["clock_period_s"],
        }
        projection = {
            name: f"/{name}" for name in values
        }
        return "pointwise-operation-model-20260901", values, projection

    reduction_name = "max" if ".max" in calibration_id else "sum"
    values = reduction["models"][reduction_name]
    projection = {
        name: f"/models/{reduction_name}/{name}" for name in values
    }
    return "reduction-workload-model-20260901", values, projection


def _rewrite_model(
    model: dict[str, Any],
    *,
    tensor: dict[str, Any],
    transfer: dict[str, Any],
    pointwise: dict[str, Any],
    reduction: dict[str, Any],
) -> dict[str, Any]:
    result = dict(model)
    selectors = dict(result["selector_fields"])
    variables = set(result["variable_fields"])
    invariants = set(result["invariant_fields"])
    for name in (
        "tl.work.kind",
        "tl.work.flops",
        "tl.work.bytes",
        "tl.topology.semantic_threads",
    ):
        selectors.pop(name, None)
        variables.discard(name)
        invariants.discard(name)
    component = result["component_id"]
    if ".contraction." in component:
        selectors.update({"tl.work.kind": "contraction", "tl.work.bytes": 0})
        variables.add("tl.work.flops")
        invariants.add("tl.topology.semantic_threads")
    elif ".transfer." in component:
        selectors.update({"tl.work.kind": "transfer", "tl.work.flops": 0})
        variables.update({"tl.work.bytes"})
        if "tl.work.dtype" in variables:
            variables.remove("tl.work.dtype")
            invariants.add("tl.work.dtype")
        invariants.add("tl.topology.semantic_threads")
    elif ".pointwise." in component:
        selectors.update({"tl.work.kind": "pointwise"})
        variables.update(
            {"tl.work.flops", "tl.work.dtype", "tl.topology.semantic_threads"}
        )
        invariants.add("tl.work.bytes")
    else:
        selectors.update({"tl.work.kind": "reduction", "tl.work.bytes": 0})
        selectors.pop("tl.work.domain_shape", None)
        variables.update(
            {
                "tl.work.domain_shape",
                "tl.work.flops",
                "tl.topology.semantic_threads",
            }
        )

    source_id, parameters, projection = _parameter_spec(
        result["calibration_id"],
        tensor=tensor,
        transfer=transfer,
        pointwise=pointwise,
        reduction=reduction,
    )
    result.update(
        {
            "selector_fields": selectors,
            "variable_fields": sorted(variables),
            "invariant_fields": sorted(invariants),
            "invariant_claim": (
                "fields classified as invariants are validated for identity but do "
                "not change this phase-local workload cost; DAG topology and separate "
                "memory resources own their effects"
            ),
            "parameters": parameters,
            "parameter_projection": projection,
            "source_id": source_id,
            "context_contract_id": "tilesight.wave.physical-sm-capacity.v1",
            "validity_projection": {},
        }
    )
    if ".contraction." in component:
        validity = {
            "bound": tensor["validity"]["bound"],
            "shape_scaling": tensor["validity"]["shape_scaling"],
        }
        validity_projection = {
            "bound": "/validity/bound",
            "shape_scaling": "/validity/shape_scaling",
        }
        if selectors["tl.work.transpose_b"] is False:
            validity["operand_orientation"] = tensor["validity"][
                "operand_orientation_assumption"
            ]
            validity_projection["operand_orientation"] = (
                "/validity/operand_orientation_assumption"
            )
        result["validity"] = validity
        result["validity_projection"] = validity_projection
    elif result["calibration_id"] == "transfer.copy.global-fragment.v1":
        result["validity"] = transfer["global_fragment_profile"]["validity"]
        result["validity_projection"] = {
            name: f"/validity/{name}" for name in result["validity"]
        }
    elif ".pointwise." in component:
        supported_sfu = (
            pointwise["validity"]["supported_sfu_by_component"]["cuda_sfu"]
            if result["logical_resources"] == ["scalar_cuda", "sfu"]
            else pointwise["validity"]["supported_sfu_by_component"]["cuda"]
        )
        result["validity"] = {
            "supported_dtypes": pointwise["validity"]["supported_dtypes"],
            "supported_sfu": supported_sfu,
            "held_out_relative_error_limit": pointwise["validity"][
                "held_out_relative_error_limit"
            ],
            "dtype_migration_assumption": pointwise["validity"][
                "dtype_migration_assumption"
            ],
        }
        component_key = (
            "cuda_sfu"
            if result["logical_resources"] == ["scalar_cuda", "sfu"]
            else "cuda"
        )
        result["validity_projection"] = {
            "supported_dtypes": "/validity/supported_dtypes",
            "supported_sfu": f"/validity/supported_sfu_by_component/{component_key}",
            "held_out_relative_error_limit": "/validity/held_out_relative_error_limit",
            "dtype_migration_assumption": "/validity/dtype_migration_assumption",
        }
    elif ".reduction." in component:
        reduction_kind = selectors["tl.work.reduction_kind"]
        clear = selectors["tl.work.clear"]
        result["calibration_id"] = (
            f"reduction.{reduction_kind}{'-clear' if clear else ''}.fp32.v2"
        )
        result["validity"] = {
            "supported_reduction_axis_extents": reduction["validity"][
                "supported_reduction_axis_extents"
            ][reduction_kind],
            "row_scaling": reduction["validity"]["row_scaling"],
            "held_out_relative_error_limit": reduction["validity"][
                "held_out_relative_error_limit"
            ],
        }
        result["validity_projection"] = {
            "supported_reduction_axis_extents": (
                f"/validity/supported_reduction_axis_extents/{reduction_kind}"
            ),
            "row_scaling": "/validity/row_scaling",
            "held_out_relative_error_limit": (
                "/validity/held_out_relative_error_limit"
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack", type=Path)
    parser.add_argument("--artifact-output", type=Path)
    arguments = parser.parse_args()
    pack = arguments.pack.resolve()
    manifest_path = pack / "manifest.json"
    old = _load(manifest_path)
    pointwise = _pointwise_payload(pack)
    transfer = _transfer_payload(pack)
    transfer["global_fragment_profile"] = _load(
        pack / "payloads" / "global_fragment_stream-64x128.profile.json"
    )
    tensor = _tensor_payload(pack)
    reduction = _reduction_payload(pack, pointwise)

    sources = list(old["sources"])
    global_fragment_source_id = "global-fragment-stream-64x128-20260901"
    if not any(item["source_id"] == global_fragment_source_id for item in sources):
        sources.append(
            {
                "source_id": global_fragment_source_id,
                "path": "payloads/global_fragment_stream-64x128.profile.json",
                "payload_digest": "",
                "timing_source": "CUPTI activity",
                "provenance": {
                    "kind": "local_workload_microbenchmark",
                    "calibration_parameters_consumed": True,
                },
            }
        )
    if not any(item["source_id"] == "reduction-workload-model-20260901" for item in sources):
        sources.append(
            {
                "source_id": "reduction-workload-model-20260901",
                "path": "payloads/reduction-workload-model.json",
                "payload_digest": "",
                "timing_source": "CUPTI activity and digest-bound pointwise clear composition",
                "provenance": {"kind": "local_workload_composition"},
            }
        )
    held_out = {
        "pointwise-arithmetic-32x128-heldout-20260901": (
            "arithmetic-32x128.heldout.json",
            0.03,
        ),
        "pointwise-compare-conversion-32x128-heldout-20260901": (
            "compare_conversion-32x128.heldout.json",
            0.12,
        ),
        "pointwise-exp2-32x128-heldout-20260901": (
            "exp2_chain-32x128.heldout.json",
            0.25,
        ),
        "pointwise-tanh-32x128-heldout-20260901": (
            "tanh_chain-32x128.heldout.json",
            0.03,
        ),
        "reduction-sum-32x128-heldout-20260901": (
            "reduce_sum-32x128.heldout.json",
            0.21,
        ),
        "reduction-max-32x128-heldout-20260901": (
            "reduce_max-32x128.heldout.json",
            0.21,
        ),
    }
    known_source_ids = {item["source_id"] for item in sources}
    for source_id, (filename, tolerance) in held_out.items():
        if source_id in known_source_ids:
            continue
        sources.append(
            {
                "source_id": source_id,
                "path": f"payloads/{filename}",
                "payload_digest": "",
                "timing_source": "held-out CUPTI activity; excluded from model fitting",
                "provenance": {
                    "kind": "held_out_validation",
                    "calibration_parameters_consumed": False,
                    "relative_error_limit": tolerance,
                },
            }
        )
    for source in sources:
        source["payload_digest"] = _digest(_load(pack / source["path"]))

    rebuilt = {
        key: value for key, value in old.items() if key not in {"profile_digest", "models", "sources", "context_contracts"}
    }
    rebuilt["sources"] = sources
    rebuilt["context_contracts"] = [
        {
            "contract_id": "tilesight.wave.physical-sm-capacity.v1",
            "variable_fields": ["physical_sm_count", "active_physical_sms"],
            "invariant_fields": [
                "wave_kind",
                "logical_slot_count",
                "active_logical_slots",
                "resident_work_units_per_slot",
                "work_units",
                "topology",
            ],
            "invariant_claim": "TileSight owns wave shape, logical slots, residency and topology; workload service consumes physical SM capacity only",
        }
    ]
    model_specs = list(old["models"])
    if not any(
        item["calibration_id"] == "transfer.copy.global-fragment.v1"
        for item in model_specs
    ):
        template = next(
            item
            for item in model_specs
            if item["calibration_id"] == "transfer.copy.fragment-global.v1"
        )
        global_fragment = json.loads(json.dumps(template))
        global_fragment["calibration_id"] = "transfer.copy.global-fragment.v1"
        global_fragment["selector_fields"].update(
            {
                "tl.work.source_scope": "global",
                "tl.work.target_scope": "fragment",
            }
        )
        model_specs.append(global_fragment)
    rewritten = [
        _rewrite_model(
            model,
            tensor=tensor,
            transfer=transfer,
            pointwise=pointwise,
            reduction=reduction,
        )
        for model in model_specs
    ]
    rebuilt["models"] = list(
        {model["calibration_id"]: model for model in rewritten}.values()
    )
    rebuilt["profile_digest"] = _digest(rebuilt)
    _write(manifest_path, rebuilt)

    if arguments.artifact_output is not None:
        arguments.artifact_output.mkdir(parents=True, exist_ok=True)
        for name in (
            "pointwise-operation-model.json",
            "transfer-workload-model.json",
            "reduction-workload-model.json",
            "tensor-workload-model.json",
        ):
            shutil.copyfile(
                pack / "payloads" / name, arguments.artifact_output / name
            )
    print(rebuilt["profile_digest"])


if __name__ == "__main__":
    main()
