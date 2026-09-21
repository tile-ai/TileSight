"""Canonical model semantics catalog surfaces definitions."""
from __future__ import annotations

from dataclasses import dataclass
from tilesight_for_tilelang.contracts.schema.semantic import CallEffect
from tilesight_for_tilelang.contracts.semantics.effects import _EFFECT_RANK
from tilesight_for_tilelang.contracts.semantics.effects import canonical_effect_set
from tilesight_for_tilelang.contracts.semantics.surface import CallSurface
from .math_calls import MATH_CALL_RULES, math_call_rule
from .shuffle_calls import SHUFFLE_CALL_RULES, SHUFFLE_CALL_ALIASES, shuffle_call_rule


def _surface(
    surface_id: str,
    operator: str,
    *effects: CallEffect,
    external_callee: str | None = None,
    semantic_opcode: str | None = None,
    semantic_kind: str | None = None,
    work_kind: str | None = None,
    operation_category: str | None = None,
    result_semantics_id: str | None = None,
    synchronization_protocol: str = "synchronous",
) -> CallSurface:
    return CallSurface(
        surface_id,
        operator,
        external_callee,
        canonical_effect_set(*effects),
        semantic_opcode,
        semantic_kind,
        work_kind,
        operation_category,
        result_semantics_id,
        synchronization_protocol=synchronization_protocol,
    )


_SURFACES = (
    _surface(
        "TIRX.CALL.PTX_COMMIT_GROUP.V1", "tirx.ptx_commit_group", "control", "sync",
        synchronization_protocol="cp_async_commit_group",
    ),
    _surface(
        "TL.CALL.TILEOP_ASYNC_COPY.V1", "tl.tileop.async_copy",
        "memory_read", "memory_write",
        synchronization_protocol="cp_async_submit_group",
    ),
    _surface(
        "TIRX.CALL.PTX_WAIT_GROUP.V1", "tirx.ptx_wait_group", "control", "sync",
        synchronization_protocol="cp_async_wait_group",
    ),
    _surface(
        "TL.CALL.TILEOP_COPY.V1",
        "tl.tileop.copy",
        "memory_read",
        "memory_write",
    ),
    _surface(
        "TL.CALL.TILEOP_TMA_COPY.V1",
        "tl.tileop.tma_copy",
        "memory_read",
        "memory_write",
        "sync",
        synchronization_protocol="tma_submit",
    ),
    _surface(
        "TL.CALL.TILEOP_GEMM.V1",
        "tl.tileop.gemm",
        "memory_read",
        "memory_write",
    ),
    _surface(
        "TL.CALL.TILEOP_WGMMA_GEMM.V1",
        "tl.tileop.wgmma_gemm",
        "memory_read",
        "memory_write",
        synchronization_protocol="wgmma_submit_group",
    ),
    _surface("TL.CALL.TILEOP_FILL.V1", "tl.tileop.fill", "memory_write"),
    _surface(
        "TL.CALL.TILEOP_REDUCE.V1",
        "tl.tileop.reduce",
        "memory_read",
        "memory_write",
        "sync",
    ),
    _surface(
        "TL.CALL.TILEOP_ATOMIC_ADD.V1",
        "tl.tileop.atomic_add",
        "memory_read",
        "memory_write",
        "atomic",
    ),
    _surface(
        "TL.CALL.TILEOP_ATOMICADD.V1",
        "tl.tileop.atomicadd",
        "memory_read",
        "memory_write",
        "atomic",
        semantic_kind="atomic",
        work_kind="atomic",
        operation_category="atomic",
    ),
    _surface("TL.CALL.REGION.V1", "tl.tileop.region", "pure_arithmetic"),
    _surface("TL.CALL.SET_MAX_NREG.V1", "tl.set_max_nreg", "control"),
    _surface(
        "TL.CALL.NAMED_BARRIER_ARRIVE.V1",
        "tl.named_barrier_arrive",
        "control",
        "sync",
        synchronization_protocol="named_arrive",
    ),
    _surface(
        "TL.CALL.FENCE_PROXY_ASYNC.V1",
        "tl.fence_proxy_async",
        "control",
        "sync",
    ),
    _surface(
        "TL.CALL.MBARRIER_WAIT_PARITY.V1",
        "tl.mbarrier_wait_parity",
        "control",
        "sync",
        synchronization_protocol="mbarrier_wait",
    ),
    _surface(
        "TIRX.CALL.PTX_ARRIVE_BARRIER.V1",
        "tirx.ptx_arrive_barrier",
        "control",
        "sync",
        synchronization_protocol="mbarrier_arrive",
    ),
    _surface(
        "TL.CALL.PTX_CP_ASYNC_BARRIER_NOINC.V1",
        "tl.ptx_cp_async_barrier_noinc",
        "control",
        "sync",
        synchronization_protocol="cp_async_mbarrier_arrive",
    ),
    _surface("TL.CALL.WAIT_WGMMA.V1", "tl.wait_wgmma", "control", "sync",
             synchronization_protocol="wgmma_wait_group"),
    _surface(
        "TL.CALL.WARPGROUP_FENCE_OPERAND.V1",
        "tl.warpgroup_fence_operand",
        "control",
        "sync",
    ),
    _surface(
        "TIR.CALL.STORAGE_SYNC.V1",
        "tir.tvm_storage_sync",
        "control",
        "sync",
        synchronization_protocol="storage_sync",
    ),
    _surface(
        "TIRX.CALL.STORAGE_SYNC.V1",
        "tirx.tvm_storage_sync",
        "control",
        "sync",
        synchronization_protocol="storage_sync",
    ),
    _surface("TL.CALL.STORAGE_SYNC.V1", "tl.storage_sync", "control", "sync"),
    _surface("TL.CALL.BREAK_LOOP.V1", "tl.break_loop", "control"),
    _surface("TL.CALL.BREAK_LOOP_IF.V1", "tl.break_loop_if", "control"),
    _surface("TL.CALL.LOOP_BREAK.V1", "tl.loop_break", "control"),
    _surface("TL.CALL.TILEOP_BREAK_LOOP.V1", "tl.tileop.break_loop", "control"),
    _surface("TIRX.CALL.BITWISE_AND.V1", "tirx.bitwise_and", "pure_arithmetic"),
    _surface("TIRX.CALL.BITWISE_OR.V1", "tirx.bitwise_or", "pure_arithmetic"),
    _surface("TIRX.CALL.BITWISE_XOR.V1", "tirx.bitwise_xor", "pure_arithmetic"),
    _surface("TIRX.CALL.BITWISE_NOT.V1", "tirx.bitwise_not", "pure_arithmetic"),
    _surface("TIRX.CALL.REINTERPRET.V1", "tirx.reinterpret", "conversion"),
    _surface("TL.CALL.ACCESS_PTR.V1", "tl.access_ptr", "pure_arithmetic"),
    _surface("TIRX.CALL.SHIFT_LEFT.V1", "tirx.shift_left", "pure_arithmetic"),
    _surface("TIRX.CALL.SHIFT_RIGHT.V1", "tirx.shift_right", "pure_arithmetic"),
    _surface("TIRX.CALL.IF_THEN_ELSE.V1", "tirx.if_then_else", "pure_arithmetic"),
    _surface("TIRX.CALL.TVM_TUPLE.V1", "tirx.tvm_tuple", "pure_arithmetic"),
    _surface("TIRX.CALL.ADDRESS_OF.V1", "tirx.address_of", "pure_arithmetic"),
    _surface("TIRX.CALL.FABS.V1", "tirx.fabs", "pure_arithmetic"),
    _surface("TIRX.CALL.COS.V1", "tirx.cos", "sfu"),
    _surface("TIRX.CALL.EXP2.V1", "tirx.exp2", "sfu"),
    _surface("TIRX.CALL.LOG2.V1", "tirx.log2", "sfu"),
    _surface("TIRX.CALL.SIN.V1", "tirx.sin", "sfu"),
    _surface("TIRX.CALL.ISINF.V1", "tirx.isinf", "pure_arithmetic"),
    _surface("TIRX.CALL.ISFINITE.V1", "tirx.isfinite", "pure_arithmetic"),
    _surface("TIRX.CALL.ISNAN.V1", "tirx.isnan", "pure_arithmetic"),
    _surface("TL.CALL.INFINITY.V1", "tl.infinity", "pure_arithmetic"),
    _surface("TL.CALL.RNG_INIT.V1", "tl.rng_init", "pure_arithmetic"),
    _surface("TL.CALL.RNG_RAND_FLOAT.V1", "tl.rng_rand_float", "pure_arithmetic"),
    _surface("TIRX.CALL.EXP.V1", "tirx.exp", "sfu"),
    _surface("TIRX.CALL.RSQRT.V1", "tirx.rsqrt", "sfu"),
    _surface("TIRX.CALL.SQRT.V1", "tirx.sqrt", "sfu"),
    _surface("TIRX.CALL.LOG.V1", "tirx.log", "sfu"),
    _surface("TIRX.CALL.TANH.V1", "tirx.tanh", "sfu"),
    _surface("TIRX.CALL.ERF.V1", "tirx.erf", "sfu"),
    _surface("TIRX.CALL.POW.V1", "tirx.pow", "sfu"),
    _surface("TIRX.CALL.SIGMOID.V1", "tirx.sigmoid", "sfu"),
    _surface("TIRX.CALL.FLOOR.V1", "tirx.floor", "conversion"),
    _surface("TIRX.CALL.TRUNC.V1", "tirx.trunc", "conversion"),
    _surface("TIRX.CALL.NEARBYINT.V1", "tirx.nearbyint", "conversion"),
    _surface("TIRX.CALL.CEIL.V1", "tirx.ceil", "conversion"),
    _surface(
        "TL.CALL.ATOMIC_ADD_ELEM_OP.V1",
        "tl.atomic_add_elem_op",
        "memory_read",
        "memory_write",
        "atomic",
        semantic_kind="atomic",
        work_kind="atomic",
        operation_category="atomic",
        result_semantics_id="memory_effect",
    ),
    _surface(
        "TL.CALL.ATOMIC_ADD_RET_ELEM_OP.V1",
        "tl.atomic_add_ret_elem_op",
        "memory_read",
        "memory_write",
        "atomic",
        semantic_kind="atomic",
        work_kind="atomic",
        operation_category="atomic",
        result_semantics_id="value_and_memory_effect",
    ),
    _surface(
        "TL.CALL.TILEOP_CUMSUM.V1",
        "tl.tileop.cumsum",
        "memory_read",
        "memory_write",
        "sync",
        semantic_kind="reduction",
        work_kind="reduction",
        operation_category="reduction",
        result_semantics_id="memory_effect",
    ),
    _surface(
        "TIRX.CALL.THREAD_ALLREDUCE.V1",
        "tirx.tvm_thread_allreduce",
        "pure_arithmetic",
        "sync",
        semantic_kind="reduction",
        work_kind="reduction",
        operation_category="reduction",
        result_semantics_id="value_and_token",
    ),
    _surface(
        "TL.CALL.TILEOP_IM2COL.V1",
        "tl.tileop.im2col",
        "memory_read",
        "memory_write",
        semantic_kind="memory",
        work_kind="transfer",
        operation_category="memory_transfer",
        result_semantics_id="memory_effect",
    ),
    _surface(
        "TL.EXTERN.TANH_APPROX_F32.V1",
        "tirx.call_extern",
        "sfu",
        external_callee="tl::tileops_tanh_approx_f32",
        semantic_opcode="sfu.tanh.approx.f32",
    ),
    _surface(
        "TL.EXTERN.BARRIER_ARRIVE_NAMED.V1",
        "tirx.call_extern",
        "control",
        "sync",
        external_callee="tl::tileops_barrier_arrive_named",
    ),
    _surface(
        "TL.EXTERN.WAIT_WGMMA_ANCHOR_0.V1",
        "tirx.call_extern",
        "control",
        "sync",
        external_callee="tl::wait_wgmma_anchor<0>",
    ),
    _surface(
        "TL.EXTERN.WAIT_WGMMA_ANCHOR_1.V1",
        "tirx.call_extern",
        "control",
        "sync",
        external_callee="tl::wait_wgmma_anchor<1>",
    ),
)


_SURFACES += tuple(rule.surface() for rule in MATH_CALL_RULES)
_SURFACES += tuple(rule.surface() for rule in (*SHUFFLE_CALL_RULES, *SHUFFLE_CALL_ALIASES))
_BY_KEY = {item.key: item for item in _SURFACES}


def resolve_call_surface(
    operator: str,
    external_callee: str | None = None,
    *,
    schema_version: str = "v1",
    result_dtype: str | None = None,
    argument_dtypes: tuple[str, ...] | None = None,
    argument_literals: tuple[object, ...] | None = None,
) -> CallSurface | None:
    shuffle = shuffle_call_rule(operator) if external_callee is None else None
    if shuffle is not None and any(
        item is not None for item in (result_dtype, argument_dtypes, argument_literals)
    ):
        if not shuffle.accepts(result_dtype, argument_dtypes, argument_literals):
            return None
    rule = math_call_rule(operator, external_callee)
    if rule is not None and (result_dtype is not None or argument_dtypes is not None):
        if not rule.accepts(result_dtype, argument_dtypes):
            return None
    return _BY_KEY.get((operator, external_callee, schema_version))


def resolve_tir_call_surface(call) -> CallSurface | None:
    """Apply the same exact signature check to expressions and call facts."""
    operator = str(getattr(call.op, "name", call.op))
    callee = None
    args = tuple(call.args)
    if operator in {"tir.call_extern", "tirx.call_extern", "tir.call_pure_extern", "tirx.call_pure_extern"} and args:
        if type(args[0]).__name__ == "StringImm":
            callee = str(args[0].value)
            args = args[1:]
    return resolve_call_surface(
        operator, callee, result_dtype=str(call.dtype),
        argument_dtypes=tuple(str(getattr(arg, "dtype", "unknown")) for arg in args),
        argument_literals=tuple(
            int(arg.value) if type(arg).__name__ == "IntImm" else None
            for arg in args
        ),
    )


def call_surfaces() -> tuple[CallSurface, ...]:
    return _SURFACES


__all__ = [
    "CallSurface",
    "call_surfaces",
    "canonical_effect_set",
    "resolve_call_surface",
]
