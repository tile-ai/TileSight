"""Run one real Phase-1 Semantic Fact IR preservation gate on H200.

The harness stops at semantic TIR.  It executes TileOps only to select the
exact runtime kernel/builder, then validates and strict-round-trips the vNext
bundle without invoking lowering, a cost model, or TileSight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CASES = (
    "gemm",
    "add_broadcast",
    "gelu",
    "sum",
    "sum_tiled",
    "rms_norm",
    "softmax",
    "conv2d_1x1",
    "dropout",
    "fft_c2c",
    "persistent_attention",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _record_one_kernel(op: Any, inputs: tuple[Any, ...], torch: Any) -> tuple[Any, Any]:
    from tileops.kernels.kernel_base import Kernel

    calls: list[Kernel] = []
    original = Kernel.__call__

    def recording(self: Kernel, *args: Any, **kwargs: Any) -> Any:
        calls.append(self)
        return original(self, *args, **kwargs)

    Kernel.__call__ = recording
    try:
        output = op(*inputs)
        torch.cuda.synchronize()
    finally:
        Kernel.__call__ = original
    if len(calls) != 1:
        raise RuntimeError(
            f"expected one TileOps kernel boundary, observed {len(calls)}: "
            f"{[type(item).__name__ for item in calls]}"
        )
    return calls[0], output


def _single_kernel_case(case: str, torch: Any) -> tuple[Any, dict[str, Any], str]:
    from argparse import Namespace

    from experiments.reproducers.tileops_semantic_first_batch_fixtures import (
        _make_case,
        _specialization,
    )

    rows, cols = (512, 32768) if case == "sum_tiled" else (4096, 1024)
    source_case = "sum" if case == "sum_tiled" else case
    arguments = Namespace(
        case=source_case,
        rows=rows,
        cols=cols,
        dtype="float16",
        device=0,
    )
    builders: list[Any] = []
    reduction_impl = None
    factories = None
    if source_case == "sum":
        from tileops.kernels.reduction import reduce as reduction_impl

        factories = (
            reduction_impl._simple_reduce_kernel,
            reduction_impl._simple_reduce_kernel_tiled,
        )

        def simple(*args: Any, **kwargs: Any) -> Any:
            builder = factories[0](*args, **kwargs)
            builders.append(builder)
            return builder

        def tiled(*args: Any, **kwargs: Any) -> Any:
            builder = factories[1](*args, **kwargs)
            builders.append(builder)
            return builder

        reduction_impl._simple_reduce_kernel = simple
        reduction_impl._simple_reduce_kernel_tiled = tiled
    try:
        op, inputs, kernel_id = _make_case(arguments, torch)
        selected, _output = _record_one_kernel(op, inputs, torch)
    finally:
        if reduction_impl is not None and factories is not None:
            reduction_impl._simple_reduce_kernel = factories[0]
            reduction_impl._simple_reduce_kernel_tiled = factories[1]
    specialization = _specialization(selected, source_case)
    builder = builders[-1] if builders else selected.kernel
    return builder.get_tir(**specialization), specialization, kernel_id


def _second_batch_case(
    case: str, torch: Any, device: int
) -> tuple[Any, dict[str, Any], str]:
    from experiments.reproducers.tileops_semantic_second_batch_fixtures import (
        _make_case,
        _specialization,
    )

    op, inputs, kernel_id = _make_case(case, torch, f"cuda:{device}")
    selected, _output = _record_one_kernel(op, inputs, torch)
    specialization = _specialization(selected, case)
    return selected.kernel.get_tir(**specialization), specialization, kernel_id


def _attention_case(torch: Any, device: int) -> tuple[Any, dict[str, Any], str]:
    from tileops.ops.attention.gqa import GroupedQueryAttentionPrefillFwdOp

    batch, heads, sequence, dimension = 1, 32, 2048, 128
    dtype = torch.float16
    op = GroupedQueryAttentionPrefillFwdOp(
        batch=batch,
        heads=heads,
        heads_kv=heads,
        dim=dimension,
        max_seqlen_q=sequence,
        max_seqlen_kv=sequence,
        is_causal=True,
        dtype=dtype,
        backend="dense",
        validate_uniform_cu_seqlens=False,
        softcap=None,
        tune=False,
    )
    target = f"cuda:{device}"
    q = torch.empty((sequence, heads, dimension), device=target, dtype=dtype)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    cu = torch.tensor((0, sequence), device=target, dtype=torch.int32)
    scales = torch.ones((batch, heads), device=target)
    selected, _output = _record_one_kernel(
        op,
        (q, k, v, cu, cu, scales, scales, scales),
        torch,
    )
    specialization = {
        "block_m": selected.config["block_m"],
        "block_n": selected.config["block_n"],
    }
    return (
        selected.kernel.get_tir(**specialization),
        specialization,
        "tileops.GQAFwdWsPersistentCausalKernel",
    )


def _gemm_case() -> tuple[Any, dict[str, Any], str]:
    from tests.test_gemm_vertical import build_kernel

    specialization = {
        "block_M": 128,
        "block_N": 128,
        "block_K": 32,
        "num_stages": 3,
        "thread_num": 128,
    }
    return build_kernel().get_tir(**specialization), specialization, "official-gemm"


def _descendant_opcodes(bundle: Any, operation: Any) -> set[str]:
    expressions = {item.id: item for item in bundle.semantic.expressions}
    pending = list(operation.value_root_ids)
    seen = set(pending)
    while pending:
        expression = expressions.get(pending.pop())
        if expression is None:
            continue
        for operand_id in expression.operand_ids:
            if operand_id not in seen:
                seen.add(operand_id)
                pending.append(operand_id)
    return {expressions[item].opcode for item in seen if item in expressions}


def _case_assertions(case: str, bundle: Any) -> dict[str, Any]:
    semantic = bundle.semantic
    unknown_expressions = tuple(
        item for item in semantic.expressions if item.expression_class == "unknown"
    )
    opaque_operations = tuple(
        item for item in semantic.operations if item.kind == "opaque"
    )
    unknown_diagnostics = tuple(
        item
        for item in semantic.diagnostics
        if item.code
        in {
            "VNEXT_UNKNOWN_EXECUTABLE_STATEMENT",
            "VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT",
            "VNEXT_TILEOP_SEMANTIC_HANDLER_MISSING",
            "VNEXT_TILEOP_SEMANTIC_HANDLER_FAILED",
        }
    )
    checks: dict[str, Any] = {
        "coverage_state": semantic.coverage_state,
        "operation_count": len(semantic.operations),
        "control_count": len(semantic.controls),
        "region_count": len(semantic.regions),
        "loop_count": len(semantic.loops),
        "access_count": len(semantic.accesses),
        "diagnostic_count": len(semantic.diagnostics),
        "diagnostic_codes": sorted(item.code for item in semantic.diagnostics),
        "unknown_expression_count": len(unknown_expressions),
        "opaque_operation_count": len(opaque_operations),
        "unknown_diagnostic_count": len(unknown_diagnostics),
        "observed_actor_hint_count": sum(
            item.actor_hint is not None for item in semantic.regions
        ),
    }
    if case == "gemm":
        checks["contraction_count"] = sum(
            item.kind == "contraction" for item in semantic.operations
        )
        assert checks["contraction_count"] == 1
    elif case in {"add_broadcast", "gelu"}:
        checks["elementwise_count"] = sum(
            item.kind == "elementwise" for item in semantic.operations
        )
        assert checks["elementwise_count"] == 1
    elif case in {"sum", "sum_tiled", "rms_norm"}:
        checks["reduction_count"] = sum(
            item.kind == "reduction" for item in semantic.operations
        )
        assert checks["reduction_count"] == 1
        if case == "sum_tiled":
            axes = {item.id: item for item in semantic.axes}
            checks["serial_two"] = any(
                item.trip_count == 2 and axes[item.axis_id].kind == "serial"
                for item in semantic.loops
                if item.axis_id is not None
            )
            assert checks["serial_two"]
    elif case == "softmax":
        multiplicities = {
            operation_id: item.payload
            for item in bundle.derived_evidence
            if item.kind == "logical_multiplicity"
            for operation_id in item.payload.operation_ids
        }
        matches = []
        for operation in semantic.operations:
            opcodes = _descendant_opcodes(bundle, operation)
            if "sub" in opcodes and any("exp" in item for item in opcodes):
                payload = multiplicities.get(operation.id)
                if payload is not None:
                    matches.append((payload.logical_shape, payload.logical_count))
        checks["subtract_exp_multiplicity"] = matches
        assert matches == [((16, 1024), 16384), ((16, 1024), 16384)]
    elif case == "conv2d_1x1":
        checks["contraction_count"] = sum(
            item.kind == "contraction" for item in semantic.operations
        )
        assert checks["contraction_count"] == 1
    elif case == "dropout":
        identities = {
            item.call_identity
            for item in semantic.operations
            if item.call_identity is not None
        }
        checks["rng_identities"] = sorted(
            item for item in identities if "rng" in item or "rand" in item
        )
        assert checks["rng_identities"] == ["tl.rng_init", "tl.rng_rand_float"]
    elif case == "fft_c2c":
        checks.update(
            native_regions=sum(item.kind == "native" for item in semantic.regions),
            sync_controls=sum(item.kind == "sync" for item in semantic.controls),
            zero_trip_loops=sum(item.trip_count == 0 for item in semantic.loops),
        )
        assert checks["native_regions"] == 3
        assert checks["sync_controls"] == 2
        assert checks["zero_trip_loops"] == 1
    elif case == "persistent_attention":
        actor_evidence = tuple(
            item for item in bundle.derived_evidence if item.kind == "actor_intent"
        )
        mma_evidence = tuple(
            item.payload
            for item in bundle.derived_evidence
            if item.kind == "mma_lowering_policy"
        )
        accesses = {item.id: item for item in semantic.accesses}
        buffers = {item.id: item for item in semantic.buffers}
        carry_endpoint_proofs = all(
            carry.state_buffer_id in buffers
            and all(
                accesses[item].buffer_id == carry.state_buffer_id
                and accesses[item].access_kind in {"write", "read_write", "atomic"}
                for item in carry.source_write_access_ids
            )
            and all(
                accesses[item].buffer_id == carry.state_buffer_id
                and accesses[item].access_kind in {"read", "read_write", "atomic"}
                for item in carry.target_read_access_ids
            )
            for carry in semantic.carries
        )
        checks.update(
            persistent_loops=sum(item.persistent for item in semantic.loops),
            state_carries=len(semantic.carries),
            producer_intents=sum(
                item.kind == "actor_intent" and item.payload.role == "producer"
                for item in bundle.derived_evidence
            ),
            consumer_intents=sum(
                item.kind == "actor_intent" and item.payload.role == "consumer"
                for item in bundle.derived_evidence
            ),
            distinct_actor_regions=len(
                {item.payload.region_id for item in actor_evidence}
            ),
            actor_statuses=sorted({item.payload.status for item in actor_evidence}),
            persistent_work_assignments=sum(
                item.work_assignment_expr_id is not None
                for item in semantic.loops
                if item.persistent
            ),
            mma_policy_count=len(mma_evidence),
            contraction_count=sum(
                item.kind == "contraction" for item in semantic.operations
            ),
            mma_policy_statuses=sorted({item.status for item in mma_evidence}),
            mma_instruction_identities=sorted(
                item.instruction_identity for item in mma_evidence
            ),
            carry_endpoint_proofs=carry_endpoint_proofs,
        )
        assert checks["persistent_loops"] == 3
        assert checks["state_carries"] == 8
        assert checks["producer_intents"] == 1
        assert checks["consumer_intents"] == 2
        assert checks["distinct_actor_regions"] == 3
        assert checks["actor_statuses"] == ["symbolic"]
        assert checks["persistent_work_assignments"] == 0
        assert checks["contraction_count"] == 16
        assert checks["mma_policy_count"] == checks["contraction_count"]
        assert checks["mma_policy_statuses"] == ["exact"]
        assert checks["carry_endpoint_proofs"]

    expected_structure = {
        "gemm": ("complete", 6, 0, 17, 6, 12, 0),
        "add_broadcast": ("complete", 4, 0, 14, 6, 3, 0),
        "gelu": ("partial", 4, 0, 14, 6, 7, 1),
        "sum": ("complete", 5, 0, 16, 7, 10, 0),
        "sum_tiled": ("complete", 7, 0, 21, 9, 14, 0),
        "rms_norm": ("partial", 9, 0, 22, 9, 19, 1),
        "softmax": ("partial", 12, 0, 28, 12, 23, 1),
        "conv2d_1x1": ("complete", 8, 0, 23, 9, 12, 0),
        "dropout": ("complete", 5, 1, 19, 6, 2, 0),
        "fft_c2c": ("complete", 191, 16, 294, 30, 124, 0),
        "persistent_attention": ("complete", 129, 84, 333, 55, 270, 0),
    }
    observed_structure = (
        checks["coverage_state"],
        checks["operation_count"],
        checks["control_count"],
        checks["region_count"],
        checks["loop_count"],
        checks["access_count"],
        checks["diagnostic_count"],
    )
    assert observed_structure == expected_structure[case]
    assert checks["observed_actor_hint_count"] == 0
    if semantic.coverage_state == "partial":
        assert checks["unknown_expression_count"] == checks["diagnostic_count"]
        assert checks["opaque_operation_count"] == checks["diagnostic_count"]
        assert checks["unknown_diagnostic_count"] == checks["diagnostic_count"]
        assert set(checks["diagnostic_codes"]) == {
            "VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT"
        }
    else:
        assert checks["unknown_expression_count"] == 0
        assert checks["opaque_operation_count"] == 0
        assert checks["unknown_diagnostic_count"] == 0
    return checks


def main() -> int:
    arguments = _arguments()
    import torch

    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )

    torch.cuda.set_device(arguments.device)
    if arguments.case == "gemm":
        prim_func, specialization, kernel_id = _gemm_case()
    elif arguments.case in {"add_broadcast", "gelu", "sum", "sum_tiled"}:
        prim_func, specialization, kernel_id = _single_kernel_case(
            arguments.case, torch
        )
    elif arguments.case == "persistent_attention":
        prim_func, specialization, kernel_id = _attention_case(torch, arguments.device)
    else:
        prim_func, specialization, kernel_id = _second_batch_case(
            arguments.case, torch, arguments.device
        )
    _snapshot, census, bundle = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id=kernel_id,
        target_arch="sm_90a",
        specialization=specialization,
    )
    clone = decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle))
    if clone.facts_digest != bundle.facts_digest:
        raise RuntimeError("strict vNext codec round-trip changed the facts digest")
    if len(bundle.semantic.dispositions) != len(census.occurrences):
        raise RuntimeError("occurrence dispositions do not conserve the census")
    if {item.occurrence_id for item in bundle.semantic.dispositions} != set(
        bundle.semantic.census_occurrence_ids
    ):
        raise RuntimeError("occurrence disposition identities do not match the census")
    if bundle.physical_overlay is not None or bundle.resolved_schedule is not None:
        raise RuntimeError("Phase 1 semantic gate produced physical/resolved facts")
    checks = _case_assertions(arguments.case, bundle)
    result = {
        "case": arguments.case,
        "schema_version": bundle.semantic.schema_version,
        "coverage_state": bundle.semantic.coverage_state,
        "facts_digest": bundle.facts_digest,
        "census_occurrences": len(census.occurrences),
        "semantic_facts": len(bundle.semantic.all_facts()),
        "candidate_actions": len(bundle.candidate_actions),
        "physical_overlay": bundle.physical_overlay is not None,
        "resolved_schedule": bundle.resolved_schedule is not None,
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
