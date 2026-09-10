"""Versioned canonical TIR/TileLang call-surface registry.

This module is the only production location allowed to map callee strings to
semantic effects.  Consumers query surface IDs and effect sets; they do not
branch on TileOps class, module, fixture, or family names.
"""

from __future__ import annotations

from dataclasses import dataclass

from .vnext_schema import CallEffect

_EFFECT_RANK = {
    "pure_arithmetic": 0,
    "conversion": 1,
    "sfu": 2,
    "memory_read": 3,
    "memory_write": 4,
    "atomic": 5,
    "control": 6,
    "sync": 7,
    "opaque": 8,
}


def canonical_effect_set(*effects: CallEffect) -> tuple[CallEffect, ...]:
    if not effects:
        raise ValueError("a call surface requires at least one semantic effect")
    return tuple(sorted(set(effects), key=_EFFECT_RANK.__getitem__))  # type: ignore[return-value]


@dataclass(frozen=True)
class CallSurface:
    surface_id: str
    operator: str
    external_callee: str | None
    effect_set: tuple[CallEffect, ...]
    semantic_opcode: str | None = None
    semantic_kind: str | None = None
    work_kind: str | None = None
    operation_category: str | None = None
    result_semantics_id: str | None = None
    schema_version: str = "v1"
    synchronization_protocol: str = "synchronous"

    def __post_init__(self) -> None:
        if not self.surface_id or not self.operator:
            raise ValueError("call surface identity/operator must not be empty")
        if self.effect_set != canonical_effect_set(*self.effect_set):
            raise ValueError("call surface effects must be canonical")
        if "opaque" in self.effect_set:
            raise ValueError("registered call surfaces cannot carry opaque effects")

    @property
    def key(self) -> tuple[str, str | None, str]:
        return self.operator, self.external_callee, self.schema_version

    @property
    def legacy_side_effect_status(self) -> str:
        """Project exact effects for the transitional SemanticOperationFact field."""

        effects = set(self.effect_set)
        if effects <= {"pure_arithmetic", "conversion", "sfu", "control", "sync"}:
            return "pure"
        if "memory_write" in effects or "atomic" in effects:
            return "read_write" if "memory_read" in effects else "write"
        if "memory_read" in effects:
            return "read"
        return "unknown"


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
        "TL.CALL.SHFL_XOR_SYNC.V1",
        "tl.shfl_xor_sync",
        "pure_arithmetic",
        semantic_opcode="cuda.shuffle.xor",
    ),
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

_BY_KEY = {item.key: item for item in _SURFACES}


def resolve_call_surface(
    operator: str,
    external_callee: str | None = None,
    *,
    schema_version: str = "v1",
) -> CallSurface | None:
    return _BY_KEY.get((operator, external_callee, schema_version))


def call_surfaces() -> tuple[CallSurface, ...]:
    return _SURFACES


__all__ = [
    "CallSurface",
    "call_surfaces",
    "canonical_effect_set",
    "resolve_call_surface",
]
