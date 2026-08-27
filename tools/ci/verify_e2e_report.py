"""Validate the fresh-compile GEMM report produced by the public CLI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


REQUIRED_COMPLETE_STAGES = {
    "entry",
    "semantic",
    "compilation",
    "physical",
    "calibration",
    "lowering",
    "model",
}


def _positive_finite(value: Any, label: str) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise AssertionError(f"{label} must be positive and finite, got {value!r}")
    return resolved


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected-pack", required=True)
    parser.add_argument("--expected-cuda", required=True)
    parser.add_argument("--min-body-us", type=float, required=True)
    parser.add_argument("--max-body-us", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))

    if report.get("overall_status") != "complete":
        raise AssertionError(f"adapter report is not complete: {report.get('overall_status')}")
    stages = {item["stage"]: item for item in report.get("stages", ())}
    missing = REQUIRED_COMPLETE_STAGES - set(stages)
    if missing:
        raise AssertionError(f"missing stages: {sorted(missing)}")
    incomplete = {
        name: stages[name].get("status")
        for name in REQUIRED_COMPLETE_STAGES
        if stages[name].get("status") != "complete"
    }
    if incomplete:
        raise AssertionError(f"incomplete stages: {incomplete}")

    compilation = report.get("compilation") or {}
    if compilation.get("cache_hit") is not False:
        raise AssertionError("end-to-end gate must use a fresh TileLang compilation")
    if compilation.get("target_arch") != "sm_90a":
        raise AssertionError(f"unexpected compile target: {compilation.get('target_arch')}")
    if compilation.get("cuda_toolkit_version") != args.expected_cuda:
        raise AssertionError(
            f"unexpected CUDA compiler version: {compilation.get('cuda_toolkit_version')}"
        )
    if compilation.get("binary_format") != "cubin":
        raise AssertionError(f"ptxas did not produce cubin: {compilation.get('binary_format')}")
    if compilation.get("binary_provenance") != "ptxas_from_exported_ptx":
        raise AssertionError(
            f"unexpected binary provenance: {compilation.get('binary_provenance')}"
        )
    if not compilation.get("source_hash") or not compilation.get("binary_hash"):
        raise AssertionError("compiled source/binary hashes are missing")
    source = compilation.get("generated_device_source") or ""
    if "wgmma" not in source.lower():
        raise AssertionError("generated CUDA does not contain a WGMMA fingerprint")

    if report.get("device") is not None:
        raise AssertionError("hosted compile/model gate must not depend on a CUDA device")
    calibration = report.get("calibration") or {}
    if calibration.get("pack_id") != args.expected_pack:
        raise AssertionError(f"unexpected calibration pack: {calibration.get('pack_id')}")

    plan = report.get("plan") or {}
    physical = plan.get("physical") or {}
    if physical.get("physical_block") != [256, 1, 1]:
        raise AssertionError(f"unexpected physical block: {physical.get('physical_block')}")
    roles = {item.get("role") for item in physical.get("thread_groups", ())}
    if roles != {"producer", "consumer"}:
        raise AssertionError(f"warp-specialized roles were not recovered: {roles}")
    instructions = physical.get("instruction_groups", ())
    if not any(item.get("operation") == "wgmma" for item in instructions):
        raise AssertionError("physical plan has no WGMMA instruction group")
    occupancy = plan.get("occupancy") or {}
    if occupancy.get("resident_ctas_per_sm") != 1:
        raise AssertionError(f"unexpected modeled occupancy: {occupancy}")

    outcome = report.get("outcome") or {}
    if outcome.get("status") != "complete":
        raise AssertionError(f"TileSight outcome is not complete: {outcome.get('status')}")
    if outcome.get("model_semantics") != "model_feasible_order_envelope":
        raise AssertionError(f"unexpected model semantics: {outcome.get('model_semantics')}")
    envelopes = outcome.get("order_envelopes", ())
    if not envelopes or not all(item.get("search_complete") is True for item in envelopes):
        raise AssertionError("TileSight did not complete resource-order search")
    for index, envelope in enumerate(envelopes):
        _positive_finite(envelope.get("optimistic", {}).get("ii_s"), f"envelope[{index}].ii")

    estimates = {
        (item["scope"], item["order_policy"]): _positive_finite(
            item["value_s"], f"estimate[{item['scope']},{item['order_policy']}]"
        )
        for item in outcome.get("estimates", ())
    }
    for policy in ("model_best", "model_worst"):
        if ("kernel_body", policy) not in estimates or ("kernel_total", policy) not in estimates:
            raise AssertionError(f"missing {policy} body/total estimates")
        if estimates[("kernel_total", policy)] <= estimates[("kernel_body", policy)]:
            raise AssertionError(f"{policy} total must exceed body latency")
    body_us = estimates[("kernel_body", "model_best")] * 1.0e6
    if not args.min_body_us <= body_us <= args.max_body_us:
        raise AssertionError(
            f"kernel-body estimate {body_us:.6f} us is outside "
            f"[{args.min_body_us}, {args.max_body_us}] us"
        )
    if estimates[("kernel_body", "model_best")] > estimates[("kernel_body", "model_worst")]:
        raise AssertionError("model-best latency exceeds model-worst latency")

    cost = (outcome.get("coverage") or {}).get("cost") or {}
    if cost.get("status") != "resolved":
        raise AssertionError(f"cost composition is not resolved: {cost.get('status')}")
    if cost.get("unresolved_count") != 0 or cost.get("conflict_count") != 0:
        raise AssertionError(f"cost coverage contains unresolved/conflicting evidence: {cost}")

    print(
        json.dumps(
            {
                "status": report["overall_status"],
                "cache_hit": compilation["cache_hit"],
                "cuda_toolkit_version": compilation["cuda_toolkit_version"],
                "calibration_pack": calibration["pack_id"],
                "kernel_body_us": body_us,
                "kernel_total_us": estimates[("kernel_total", "model_best")] * 1.0e6,
                "order_envelopes": len(envelopes),
                "physical_block": physical["physical_block"],
                "resident_ctas_per_sm": occupancy["resident_ctas_per_sm"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
