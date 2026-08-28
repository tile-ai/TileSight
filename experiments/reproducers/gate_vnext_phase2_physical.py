"""Compile and gate one real vNext Phase-2 physical overlay on H200."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

CASES = ("gemm", "sum", "fft_c2c", "persistent_attention")

EXPECTED_COUNTS = {
    "gemm": (2, 1, 1, 5, 9, 3, 1, 0, 2, 2, 2, 2),
    "sum": (2, 1, 1, 3, 3, 1, 0, 1, 1, 0, 1, 2),
    "fft_c2c": (2, 1, 1, 3, 3, 1, 0, 0, 0, 0, 0, 1),
    "persistent_attention": (2, 1, 1, 10, 9, 4, 0, 0, 2, 3, 3, 2),
}

EXPECTED_DIAGNOSTICS = {
    "gemm": (
        "VNEXT_LAUNCH_BOUNDS_MIN_BLOCKS_IS_HINT",
        "VNEXT_PHYSICAL_TRANSPORT_BINDING_PARTIAL",
        "VNEXT_PHYSICAL_ACTION_BINDING_PARTIAL",
        "VNEXT_BINARY_REGISTER_POLICY_UNBOUND",
    ),
    "sum": (
        "VNEXT_LAUNCH_BOUNDS_MIN_BLOCKS_IS_HINT",
        "VNEXT_PHYSICAL_TRANSPORT_BINDING_PARTIAL",
        "VNEXT_PHYSICAL_ACTION_BINDING_PARTIAL",
        "VNEXT_BINARY_REGISTER_POLICY_UNBOUND",
    ),
    "fft_c2c": (
        "VNEXT_LAUNCH_BOUNDS_MIN_BLOCKS_IS_HINT",
        "VNEXT_PHYSICAL_ACTION_BINDING_PARTIAL",
        "VNEXT_BINARY_REGISTER_POLICY_UNBOUND",
    ),
    "persistent_attention": (
        "VNEXT_LAUNCH_BOUNDS_MIN_BLOCKS_IS_HINT",
        "VNEXT_PHYSICAL_CONTRACTION_BINDING_PARTIAL",
        "VNEXT_PHYSICAL_TRANSPORT_BINDING_PARTIAL",
        "VNEXT_PHYSICAL_REDUCTION_BINDING_PARTIAL",
        "VNEXT_PHYSICAL_ACTION_BINDING_PARTIAL",
        "VNEXT_BINARY_REGISTER_POLICY_UNBOUND",
    ),
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _case(case: str, torch: Any, device: int) -> tuple[Any, dict[str, Any], str]:
    from experiments.reproducers.gate_vnext_phase1_semantics import (
        _attention_case,
        _gemm_case,
        _second_batch_case,
        _single_kernel_case,
    )

    if case == "gemm":
        return _gemm_case()
    if case == "sum":
        return _single_kernel_case(case, torch)
    if case == "persistent_attention":
        return _attention_case(torch, device)
    return _second_batch_case(case, torch, device)


def _counts(overlay: Any) -> tuple[int, ...]:
    return (
        len(overlay.checkpoints),
        len(overlay.compiled_kernels),
        len(overlay.launches),
        len(overlay.instruction_groups),
        len(overlay.control_groups),
        len(overlay.thread_groups),
        len(overlay.transports),
        len(overlay.reductions),
        len(overlay.memory_allocations),
        len(overlay.register_policies),
        len(overlay.binding_candidates),
        len(overlay.unknown_groups),
    )


def _compiled_kernel_name(source: str | None) -> str:
    if source is None:
        raise RuntimeError("fresh compilation did not return generated CUDA")
    matches = tuple(
        re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+'
            r"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
            r"(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{",
            source,
        )
    )
    if len(matches) != 1:
        raise RuntimeError(
            "fresh artifact must expose exactly one compiled kernel definition; "
            f"found {[item.group('name') for item in matches]}"
        )
    return matches[0].group("name")


def _case_assertions(case: str, bundle: Any) -> dict[str, Any]:
    overlay = bundle.physical_overlay
    assert overlay is not None
    assert overlay.coverage_state == "partial"
    actual_counts = _counts(overlay)
    mma_policies = tuple(
        (
            item.payload.operation_id,
            item.payload.instruction_identity,
            item.payload.warp_tile,
            item.payload.thread_count,
            item.payload.thread_axis_ids,
        )
        for item in bundle.derived_evidence
        if item.kind == "mma_lowering_policy"
    )
    assert actual_counts == EXPECTED_COUNTS[case], (
        f"{case} physical counts changed: actual={actual_counts}, "
        f"expected={EXPECTED_COUNTS[case]}, mma_policies={mma_policies}, "
        f"thread_axes={[(item.id, item.extent, item.binding_tag) for item in bundle.semantic.axes if item.kind == 'thread_binding']}, "
        f"bindings={[(item.scope, item.semantic_fact_ids, item.physical_group_ids) for item in overlay.binding_candidates]}"
    )
    actual_diagnostics = tuple(item.code for item in overlay.diagnostics)
    assert actual_diagnostics == EXPECTED_DIAGNOSTICS[case], (
        f"{case} diagnostic codes changed: actual={actual_diagnostics}, "
        f"expected={EXPECTED_DIAGNOSTICS[case]}"
    )
    assert not overlay.occupancy
    assert overlay.unknown_groups
    assert all(item.kind in {"candidate", "unknown"} for item in overlay.binding_candidates)
    assert bundle.resolved_schedule is None
    assert bundle.realized_trace is None
    constraints = bundle.compiled_constraints
    assert constraints is not None
    assert constraints.order_policy == "best_effort"
    assert constraints.ordered_input_ids == ()
    assert constraints.action_thread_group_assignments == ()
    fingerprints = tuple(
        item.instruction_fingerprints[0] for item in overlay.instruction_groups
    )
    checks: dict[str, Any] = {
        "counts": _counts(overlay),
        "fingerprints": fingerprints,
        "diagnostic_codes": EXPECTED_DIAGNOSTICS[case],
        "compiled_assignment_count": len(
            constraints.action_thread_group_assignments
        ),
    }
    if case == "gemm":
        assert fingerprints == (
            "wgmma.ss.float16.float16.float32.m64n128k16",
            "tma.load",
            "tma.store",
            "vector_ldst:float4",
            "scalar_ldst",
        )
        actual_transports = [item.transport for item in overlay.transports]
        assert actual_transports == ["vector_ldst"], actual_transports
        assert [item.registers_per_thread for item in overlay.register_policies] == [
            24,
            240,
        ]
    elif case == "sum":
        assert fingerprints == (
            "allreduce.sum.width128.offset0.participants128",
            "vector_ldst:float4,uint2,uint4",
            "scalar_ldst",
        )
        assert len(overlay.reductions) == 1
        assert overlay.reductions[0].topology == "cta_allreduce"
        assert overlay.transports == ()
        assert not any(item.kind == "tma" for item in overlay.instruction_groups)
    elif case == "fft_c2c":
        assert fingerprints == (
            "vector_ldst:float2",
            "scalar_ldst",
            "sfu:cosf,sinf",
        )
        sync = next(item for item in overlay.control_groups if item.kind == "sync")
        assert sync.source.details["source_occurrences"] == 3
    else:
        assert overlay.launches[0].grid == (132, 1, 1)
        assert overlay.launches[0].block == (384, 1, 1)
        specialized = tuple(
            item for item in overlay.thread_groups if item.kind.endswith("warpgroup")
        )
        assert [(item.kind, item.thread_ranges) for item in specialized] == [
            ("producer_warpgroup", ((0, 127),)),
            ("consumer_warpgroup", ((128, 255),)),
            ("consumer_warpgroup", ((256, 383),)),
        ]
        assert sum(item.startswith("wgmma.ss.") for item in fingerprints) == 1
        assert sum(item.startswith("wgmma.rs.") for item in fingerprints) == 1
        assert overlay.reductions == ()
        actor_bindings = tuple(
            item for item in overlay.binding_candidates if item.scope == "actor"
        )
        assert len(actor_bindings) == 3
        assert len({item.physical_group_ids[0] for item in actor_bindings}) == 3
        contraction_bindings = tuple(
            item
            for item in overlay.binding_candidates
            if item.scope == "action"
            and any(
                fingerprint.startswith("wgmma.")
                for physical_id in item.physical_group_ids
                for group in overlay.instruction_groups
                if group.id == physical_id
                for fingerprint in group.instruction_fingerprints
            )
        )
        assert contraction_bindings == ()
        assert constraints.action_thread_group_assignments == ()
    return checks


def main() -> int:
    arguments = _arguments()
    import torch

    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.compiler import TileLangCompiler
    from tilesight_for_tilelang.physical_overlay import (
        PhysicalArtifactInputs,
        build_physical_overlay,
    )
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )
    from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

    torch.cuda.set_device(arguments.device)
    prim_func, specialization, kernel_id = _case(
        arguments.case, torch, arguments.device
    )
    _snapshot, _census, semantic = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id=kernel_id,
        target_arch="sm_90a",
        specialization=specialization,
    )
    # cache_dir=None is a gate invariant: each run must compile a fresh artifact.
    compilation = TileLangCompiler(cache_dir=None).compile(
        prim_func,
        target_arch="sm_90a",
        artifact_dir=arguments.artifact_dir / arguments.case,
    )
    if compilation.artifact is None or compilation.runtime_kernel is None:
        raise RuntimeError(
            "fresh compilation failed: "
            + "; ".join(item.message for item in compilation.diagnostics)
        )
    if compilation.artifact.cache_hit:
        raise RuntimeError("Phase-2 gate unexpectedly used a compilation cache")
    bundle = build_physical_overlay(
        semantic,
        PhysicalArtifactInputs(
            compilation.artifact,
            kernel_name=_compiled_kernel_name(
                compilation.artifact.generated_device_source
            ),
        ),
    )
    validation = validate_vnext_bundle(bundle)
    if not validation.valid:
        raise RuntimeError(
            "invalid vNext physical bundle: "
            + "; ".join(item.code for item in validation.diagnostics)
        )
    clone = decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle))
    if clone.facts_digest != bundle.facts_digest:
        raise RuntimeError("strict physical codec round-trip changed facts digest")
    checks = _case_assertions(arguments.case, clone)
    overlay = clone.physical_overlay
    assert overlay is not None
    result = {
        "case": arguments.case,
        "schema_version": clone.semantic.schema_version,
        "coverage_state": overlay.coverage_state,
        "fresh_compilation": True,
        "cache_hit": compilation.artifact.cache_hit,
        "source_hash": compilation.artifact.source_hash,
        "binary_hash": compilation.artifact.binary_hash,
        "facts_digest": clone.facts_digest,
        "strict_round_trip": True,
        "checks": checks,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
