"""Canonical contracts schema semantic definitions."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import fields
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.core import FactSource
from tilesight_for_tilelang.contracts.schema.common import CoverageState
from tilesight_for_tilelang.contracts.schema.common import PhysicalTransportKind
from tilesight_for_tilelang.contracts.schema.common import _deep_immutable
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _require_choice
from tilesight_for_tilelang.contracts.schema.common import _require_instance_tuple
from typing import Any
from typing import Literal
import re


OccurrenceState = Literal[
    "decoded_operation",
    "decoded_control",
    "decoded_region_metadata",
    "opaque_executable",
    "explicitly_non_executable",
]


ExpressionClass = Literal["load", "compute", "literal", "reference", "cast", "unknown"]


CallEffect = Literal[
    "pure_arithmetic",
    "conversion",
    "sfu",
    "memory_read",
    "memory_write",
    "atomic",
    "control",
    "sync",
    "opaque",
]


SemanticOperationKind = Literal[
    "primitive",
    "arithmetic",
    "elementwise",
    "copy",
    "reduction",
    "contraction",
    "fill",
    "atomic",
    "memory",
    "opaque",
]


SemanticControlKind = Literal[
    "barrier",
    "commit",
    "wait",
    "fence",
    "conditional_branch",
    "persistent_break",
    "loop_control",
    "sync",
    "token",
    "unknown_control",
]


SemanticRegionKind = Literal[
    "kernel",
    "sequence",
    "loop",
    "pipelined_loop",
    "persistent_loop",
    "branch",
    "actor",
    "native",
    "operation",
    "unknown",
]


SemanticAxisKind = Literal[
    "serial",
    "parallel",
    "vectorized",
    "unrolled",
    "thread_binding",
    "block_binding",
    "spatial",
    "reduction",
    "unknown",
]


SemanticBufferScope = Literal[
    "global",
    "shared",
    "dynamic_shared",
    "local",
    "fragment",
    "register",
    "tensor_memory",
    "constant",
    "barrier",
    "scalar_state",
    "unknown",
]


SemanticDependencyKind = Literal[
    "read_after_write",
    "write_after_read",
    "write_after_write",
    "control",
    "token",
    "barrier",
    "loop_carried",
    "program_order",
]


LayoutKind = Literal[
    "row_major",
    "column_major",
    "blocked",
    "affine",
    "swizzled",
    "fragment",
    "symbolic",
    "unknown",
]


def _require_json_literal(label: str, value: Any) -> None:
    if value is not None and type(value) not in {
        str,
        int,
        bool,
        FloatLiteralFact,
    }:
        raise TypeError(f"{label} must be an exact JSON primitive or null")


_FLOAT_LITERAL_WIDTHS = {
    "float8_e4m3fn": 8,
    "float16": 16,
    "bfloat16": 16,
    "float32": 32,
    "float64": 64,
}


@dataclass(frozen=True)
class FloatLiteralFact:
    """Bit-preserving floating literal used at the semantic boundary.

    ``raw_bits_hex`` is authoritative. ``display_value`` is report-only. A
    lossy fact is permitted only when the foreign IR surface did not expose
    original payload bits; exact downstream projectors must reject it.
    """

    dtype: str
    category: Literal["finite", "positive_infinity", "negative_infinity", "nan"]
    raw_bits_hex: str
    display_value: str
    literal_fidelity: Literal["exact", "lossy"] = "exact"

    def __post_init__(self) -> None:
        width = _FLOAT_LITERAL_WIDTHS.get(self.dtype)
        if width is None:
            raise ValueError(f"unsupported floating literal dtype: {self.dtype!r}")
        expected_digits = width // 4
        if not re.fullmatch(r"[0-9a-f]+", self.raw_bits_hex):
            raise ValueError("floating literal raw bits must be lowercase hexadecimal")
        if len(self.raw_bits_hex) != expected_digits:
            raise ValueError(
                f"{self.dtype} raw bits require exactly {expected_digits} hex digits"
            )
        _require_choice(
            "floating literal category",
            self.category,
            {"finite", "positive_infinity", "negative_infinity", "nan"},
        )
        _require_choice(
            "floating literal fidelity", self.literal_fidelity, {"exact", "lossy"}
        )
        bits = int(self.raw_bits_hex, 16)
        exponent_bits = (
            4
            if self.dtype == "float8_e4m3fn"
            else 8
            if self.dtype in {"bfloat16", "float32"}
            else 5
            if self.dtype == "float16"
            else 11
        )
        mantissa_bits = width - exponent_bits - 1
        exponent = (bits >> mantissa_bits) & ((1 << exponent_bits) - 1)
        mantissa = bits & ((1 << mantissa_bits) - 1)
        sign = bits >> (width - 1)
        all_ones = (1 << exponent_bits) - 1
        if self.dtype == "float8_e4m3fn":
            actual = "nan" if exponent == all_ones and mantissa == 0b111 else "finite"
        else:
            actual = (
                "nan"
                if exponent == all_ones and mantissa != 0
                else "negative_infinity"
                if exponent == all_ones and sign == 1
                else "positive_infinity"
                if exponent == all_ones
                else "finite"
            )
        if actual != self.category:
            raise ValueError(
                f"floating literal category {self.category!r} disagrees with raw bits ({actual})"
            )


@dataclass(frozen=True)
class OccurrenceDisposition:
    occurrence_id: str
    source_path: str
    state: OccurrenceState
    fact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "occurrence disposition state",
            self.state,
            {
                "decoded_operation",
                "decoded_control",
                "decoded_region_metadata",
                "opaque_executable",
                "explicitly_non_executable",
            },
        )
        if _duplicate_ids(self.fact_ids):
            raise ValueError("occurrence disposition fact ids must be unique")


@dataclass(frozen=True)
class SemanticAxisFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    name: str
    extent: int | str
    kind: SemanticAxisKind
    parent_axis_id: str | None = None
    binding_tag: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "semantic axis kind",
            self.kind,
            {
                "serial",
                "parallel",
                "vectorized",
                "unrolled",
                "thread_binding",
                "block_binding",
                "spatial",
                "reduction",
                "unknown",
            },
        )
        if self.binding_tag is not None and (
            not self.binding_tag or self.binding_tag.strip() != self.binding_tag
        ):
            raise ValueError(
                "semantic axis binding_tag must be normalized and non-empty"
            )
        if self.binding_tag is not None and self.kind not in {
            "thread_binding",
            "block_binding",
        }:
            raise ValueError("only binding axes may carry a semantic binding_tag")


@dataclass(frozen=True)
class SemanticBufferFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    name: str
    shape: tuple[int | str, ...]
    dtype: str
    scope: SemanticBufferScope
    role: Literal["input", "output", "workspace", "unknown"]

    def __post_init__(self) -> None:
        _require_choice(
            "semantic buffer scope",
            self.scope,
            {
                "global",
                "shared",
                "dynamic_shared",
                "local",
                "fragment",
                "register",
                "tensor_memory",
                "constant",
                "barrier",
                "scalar_state",
                "unknown",
            },
        )
        _require_choice(
            "semantic buffer role",
            self.role,
            {"input", "output", "workspace", "unknown"},
        )


@dataclass(frozen=True)
class SemanticLaunchFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    grid: tuple[int | str, int | str, int | str]
    block: tuple[int | str, int | str, int | str]
    cluster: tuple[int | str, int | str, int | str] | None = None


@dataclass(frozen=True)
class ValueExpressionFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    root_kind: Literal["value", "address", "predicate"]
    opcode: str
    dtype: str
    expression_class: ExpressionClass
    operand_ids: tuple[str, ...] = ()
    literal: int | bool | str | FloatLiteralFact | None = None
    access_leaf_id: str | None = None
    definition_id: str | None = None

    def __post_init__(self) -> None:
        _require_json_literal("value expression literal", self.literal)
        _require_choice(
            "expression root kind", self.root_kind, {"value", "address", "predicate"}
        )
        _require_choice(
            "expression class",
            self.expression_class,
            {"load", "compute", "literal", "reference", "cast", "unknown"},
        )
        if self.expression_class == "literal" and self.literal is None:
            raise ValueError("literal expression requires a literal value")
        if self.expression_class != "literal" and self.literal is not None:
            raise ValueError("only literal expressions may carry a literal value")
        normalized_opcode = self.opcode.strip().lower().replace("_", ".")
        if (
            normalized_opcode
            in {
                "bufferload",
                "buffer.load",
                "tir.bufferload",
                "tir.buffer.load",
            }
            and self.expression_class != "load"
        ):
            raise ValueError("BufferLoad opcode requires expression_class='load'")
        if self.expression_class == "load" and self.access_leaf_id is None:
            raise ValueError("load expression requires a typed access leaf")
        if self.access_leaf_id is not None and self.expression_class != "load":
            raise ValueError("only load expressions may own an access leaf")
        if self.expression_class == "load" and self.root_kind != "value":
            raise ValueError("load expression must be a value root")


@dataclass(frozen=True)
class VariableDefinitionFact:
    """One source binding; expressions remain the sole value-node owners."""

    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    name: str
    binding_kind: Literal["bind", "let_stmt"]
    value_expr_id: str
    owner_operation_id: str
    region_id: str
    domain_id: str | None

    def __post_init__(self) -> None:
        _require_choice(
            "variable binding kind", self.binding_kind, {"bind", "let_stmt"}
        )
        if not self.name:
            raise ValueError("variable display name must not be empty")


@dataclass(frozen=True)
class BufferAccessFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    buffer_id: str
    access_kind: Literal["read", "write", "read_write", "atomic", "unknown"]
    index_root_ids: tuple[str, ...]
    value_root_id: str | None = None
    predicate_expr_id: str | None = None
    requested_transport: PhysicalTransportKind | None = None
    region_shape: tuple[int | str, ...] = ()
    enclosing_axis_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "buffer access kind",
            self.access_kind,
            {"read", "write", "read_write", "atomic", "unknown"},
        )
        if self.requested_transport is not None:
            _require_choice(
                "requested semantic transport",
                self.requested_transport,
                {"tma", "cp_async", "vector_ldst", "scalar_ldst", "unknown"},
            )
        if len(self.region_shape) != len(self.index_root_ids):
            raise ValueError("semantic access region_shape must match the index rank")
        if any(type(item) is int and item < 0 for item in self.region_shape):
            raise ValueError("semantic access region extents must be non-negative")
        if _duplicate_ids(self.enclosing_axis_ids):
            raise ValueError("semantic access enclosing axis ids must be unique")


@dataclass(frozen=True)
class LogicalDomainFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    axis_ids: tuple[str, ...]
    shape: tuple[int | str, ...]
    mapping: Literal["identity", "affine", "symbolic", "unknown"]
    mapping_expr_ids: tuple[str, ...] = ()
    fact_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "logical domain mapping",
            self.mapping,
            {"identity", "affine", "symbolic", "unknown"},
        )


@dataclass(frozen=True)
class LayoutMappingFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    logical_domain_id: str
    layout_kind: LayoutKind
    layout_identity: str
    tile_shape: tuple[int | str, ...] = ()
    mapping_expr_ids: tuple[str, ...] = ()
    fact_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "layout kind",
            self.layout_kind,
            {
                "row_major",
                "column_major",
                "blocked",
                "affine",
                "swizzled",
                "fragment",
                "symbolic",
                "unknown",
            },
        )
        if not self.layout_identity:
            raise ValueError("layout identity must not be empty")


@dataclass(frozen=True)
class PrimitiveArgument:
    name: str
    role: str
    value_expr_ids: tuple[str, ...] = ()
    semantic_fact_ids: tuple[str, ...] = ()
    literal: int | bool | str | FloatLiteralFact | None = None

    def __post_init__(self) -> None:
        _require_json_literal("primitive argument literal", self.literal)


@dataclass(frozen=True)
class PrimitiveCallPayload:
    schema_id: str
    call_identity: str
    arguments: tuple[PrimitiveArgument, ...] = ()
    result_expr_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_instance_tuple(
            "PrimitiveCallPayload.arguments", self.arguments, PrimitiveArgument
        )


_CALL_EFFECT_RANK = {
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


@dataclass(frozen=True)
class PrimitiveCallOccurrence:
    """One concrete TIR call with canonical surface/effect resolution."""

    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    call_surface_id: str | None
    operator_identity: str
    callee_identity: str
    argument_expr_ids: tuple[str, ...] = ()
    argument_fact_ids: tuple[str, ...] = ()
    result_expr_ids: tuple[str, ...] = ()
    effect_set: tuple[CallEffect, ...] = ("opaque",)
    resolution: Literal["exact", "opaque"] = "opaque"

    def __post_init__(self) -> None:
        if (
            not self.operator_identity
            or self.operator_identity.strip() != self.operator_identity
        ):
            raise ValueError("call operator identity must be normalized and non-empty")
        if (
            not self.callee_identity
            or self.callee_identity.strip() != self.callee_identity
        ):
            raise ValueError("call callee identity must be normalized and non-empty")
        if not self.effect_set:
            raise ValueError("call effect set must not be empty")
        if any(item not in _CALL_EFFECT_RANK for item in self.effect_set):
            raise ValueError("call effect set contains an unknown effect")
        canonical = tuple(
            sorted(set(self.effect_set), key=_CALL_EFFECT_RANK.__getitem__)
        )
        if self.effect_set != canonical:
            raise ValueError("call effect set must be unique and canonically ordered")
        if self.resolution == "exact":
            if self.call_surface_id is None or "opaque" in self.effect_set:
                raise ValueError(
                    "exact call resolution requires a surface and no opaque effect"
                )
        elif self.call_surface_id is not None or "opaque" not in self.effect_set:
            raise ValueError(
                "opaque call resolution requires no surface and an opaque effect"
            )


@dataclass(frozen=True)
class SemanticAnnotationFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    key: str
    target_fact_ids: tuple[str, ...] = ()
    value_expr_ids: tuple[str, ...] = ()
    literal: int | bool | str | FloatLiteralFact | None = None

    def __post_init__(self) -> None:
        _require_json_literal("semantic annotation literal", self.literal)


@dataclass(frozen=True)
class SemanticOperationFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    kind: SemanticOperationKind
    region_id: str
    domain_id: str | None = None
    value_root_ids: tuple[str, ...] = ()
    access_ids: tuple[str, ...] = ()
    control_ids: tuple[str, ...] = ()
    primitive_identity: str | None = None
    call_identity: str | None = None
    side_effect_status: Literal["pure", "read", "write", "read_write", "unknown"] = (
        "unknown"
    )
    primitive_payload: PrimitiveCallPayload | None = None
    call_occurrence_id: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "semantic operation kind",
            self.kind,
            {
                "primitive",
                "arithmetic",
                "elementwise",
                "copy",
                "reduction",
                "contraction",
                "fill",
                "atomic",
                "memory",
                "opaque",
            },
        )
        _require_choice(
            "operation side effect status",
            self.side_effect_status,
            {"pure", "read", "write", "read_write", "unknown"},
        )
        if self.kind == "opaque" and not (
            self.call_identity or self.primitive_identity
        ):
            raise ValueError("opaque operation requires typed call identity")
        if self.primitive_payload is not None:
            if not isinstance(self.primitive_payload, PrimitiveCallPayload):
                raise TypeError(
                    "primitive_payload must be PrimitiveCallPayload or None"
                )
            if (
                self.call_identity is not None
                and self.primitive_payload.call_identity != self.call_identity
            ):
                raise ValueError(
                    "primitive payload call identity does not match operation"
                )


@dataclass(frozen=True)
class ControlFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    kind: SemanticControlKind
    region_id: str
    token_expr_ids: tuple[str, ...] = ()
    participant_domain_id: str | None = None
    paired_control_ids: tuple[str, ...] = ()
    condition_expr_id: str | None = None
    true_region_id: str | None = None
    false_region_id: str | None = None
    loop_region_id: str | None = None
    work_assignment_expr_id: str | None = None
    side_effects_known: bool = False
    control_identity: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "semantic control kind",
            self.kind,
            {
                "barrier",
                "commit",
                "wait",
                "fence",
                "conditional_branch",
                "persistent_break",
                "loop_control",
                "sync",
                "token",
                "unknown_control",
            },
        )
        if self.control_identity is not None and (
            not self.control_identity
            or self.control_identity.strip() != self.control_identity
        ):
            raise ValueError("control_identity must be normalized and non-empty")


@dataclass(frozen=True)
class SemanticRegionFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    kind: SemanticRegionKind
    parent_id: str | None
    child_ids: tuple[str, ...] = ()
    loop_axis_id: str | None = None
    predicate_expr_id: str | None = None
    actor_hint: str | None = None
    operation_id: str | None = None
    control_id: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "semantic region kind",
            self.kind,
            {
                "kernel",
                "sequence",
                "loop",
                "pipelined_loop",
                "persistent_loop",
                "branch",
                "actor",
                "native",
                "operation",
                "unknown",
            },
        )


@dataclass(frozen=True)
class SemanticLoopFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    region_id: str
    axis_id: str | None
    loop_kind: Literal["finite", "pipelined", "persistent", "unknown"]
    trip_count: int | None
    trip_count_expr_id: str | None = None
    pipeline_stages: int | None = None
    persistent: bool = False
    work_assignment_expr_id: str | None = None
    exit_control_ids: tuple[str, ...] = ()
    carry_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "semantic loop kind",
            self.loop_kind,
            {"finite", "pipelined", "persistent", "unknown"},
        )
        count_fields = int(self.trip_count is not None) + int(
            self.trip_count_expr_id is not None
        )
        if self.loop_kind in {"finite", "pipelined"} and count_fields != 1:
            raise ValueError(
                "finite/pipelined loop requires exactly one trip count or expression"
            )
        if self.loop_kind in {"persistent", "unknown"} and count_fields > 1:
            raise ValueError("loop cannot have both trip count and count expression")
        if self.trip_count is not None and self.trip_count < 0:
            raise ValueError("semantic loop trip_count must be non-negative")
        if self.loop_kind == "pipelined" and self.trip_count == 0:
            raise ValueError("pipelined semantic loop trip_count must be positive")
        if self.pipeline_stages is not None and self.pipeline_stages <= 0:
            raise ValueError("semantic loop pipeline_stages must be positive")
        if self.persistent != (self.loop_kind == "persistent"):
            raise ValueError("persistent flag and semantic loop kind must agree")


@dataclass(frozen=True)
class SemanticStateCarryFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    loop_id: str
    state_access_ids: tuple[str, ...]
    state_buffer_id: str
    source_write_access_ids: tuple[str, ...]
    target_read_access_ids: tuple[str, ...]
    source_control_id: str | None = None
    target_control_id: str | None = None
    iteration_distance: int = 1

    def __post_init__(self) -> None:
        if not self.source_write_access_ids or not self.target_read_access_ids:
            raise ValueError("semantic carry requires write and read endpoints")
        expected = tuple(
            dict.fromkeys((*self.source_write_access_ids, *self.target_read_access_ids))
        )
        if self.state_access_ids != expected:
            raise ValueError(
                "semantic carry state_access_ids must be the ordered endpoint union"
            )
        for label, values in (
            ("state", self.state_access_ids),
            ("source write", self.source_write_access_ids),
            ("target read", self.target_read_access_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"semantic carry {label} access ids must be unique")
        if self.iteration_distance <= 0:
            raise ValueError("semantic carry iteration distance must be positive")


@dataclass(frozen=True)
class ExplicitDependencyFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    source_fact_id: str
    target_fact_id: str
    kind: SemanticDependencyKind
    token_expr_ids: tuple[str, ...] = ()
    iteration_distance: int = 0

    def __post_init__(self) -> None:
        _require_choice(
            "semantic dependency kind",
            self.kind,
            {
                "read_after_write",
                "write_after_read",
                "write_after_write",
                "control",
                "token",
                "barrier",
                "loop_carried",
                "program_order",
            },
        )
        if _duplicate_ids(self.token_expr_ids):
            raise ValueError("explicit dependency token expression ids must be unique")
        if self.kind == "loop_carried":
            if self.iteration_distance <= 0:
                raise ValueError(
                    "loop-carried explicit dependency requires positive distance"
                )
        elif self.iteration_distance != 0:
            raise ValueError("non-loop explicit dependency requires zero distance")


SemanticFact = (
    SemanticAxisFact
    | SemanticBufferFact
    | SemanticLaunchFact
    | ValueExpressionFact
    | VariableDefinitionFact
    | PrimitiveCallOccurrence
    | BufferAccessFact
    | LogicalDomainFact
    | LayoutMappingFact
    | SemanticAnnotationFact
    | SemanticOperationFact
    | ControlFact
    | SemanticRegionFact
    | SemanticLoopFact
    | SemanticStateCarryFact
    | ExplicitDependencyFact
)


@dataclass(frozen=True)
class SemanticProgramTree:
    """A non-owning, stable view of the semantic region topology."""

    root_region_id: str
    region_ids: tuple[str, ...]


@dataclass(frozen=True)
class KernelPlan:
    schema_version: str
    kernel_id: str
    root_region_id: str
    axes: tuple[SemanticAxisFact, ...] = ()
    buffers: tuple[SemanticBufferFact, ...] = ()
    launch: SemanticLaunchFact | None = None
    expressions: tuple[ValueExpressionFact, ...] = ()
    variable_definitions: tuple[VariableDefinitionFact, ...] = ()
    calls: tuple[PrimitiveCallOccurrence, ...] = ()
    accesses: tuple[BufferAccessFact, ...] = ()
    domains: tuple[LogicalDomainFact, ...] = ()
    layouts: tuple[LayoutMappingFact, ...] = ()
    annotations: tuple[SemanticAnnotationFact, ...] = ()
    operations: tuple[SemanticOperationFact, ...] = ()
    controls: tuple[ControlFact, ...] = ()
    regions: tuple[SemanticRegionFact, ...] = ()
    loops: tuple[SemanticLoopFact, ...] = ()
    carries: tuple[SemanticStateCarryFact, ...] = ()
    explicit_dependencies: tuple[ExplicitDependencyFact, ...] = ()
    census_occurrence_ids: tuple[str, ...] = ()
    dispositions: tuple[OccurrenceDisposition, ...] = ()
    coverage_state: CoverageState = "partial"
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "kernel plan coverage state",
            self.coverage_state,
            {"complete", "partial", "failed"},
        )
        for item in fields(self):
            if item.name not in {
                "schema_version",
                "kernel_id",
                "root_region_id",
                "coverage_state",
            }:
                object.__setattr__(
                    self, item.name, _deep_immutable(getattr(self, item.name))
                )
        type_contracts = (
            ("axes", self.axes, SemanticAxisFact),
            ("buffers", self.buffers, SemanticBufferFact),
            ("expressions", self.expressions, ValueExpressionFact),
            ("variable_definitions", self.variable_definitions, VariableDefinitionFact),
            ("calls", self.calls, PrimitiveCallOccurrence),
            ("accesses", self.accesses, BufferAccessFact),
            ("domains", self.domains, LogicalDomainFact),
            ("layouts", self.layouts, LayoutMappingFact),
            ("annotations", self.annotations, SemanticAnnotationFact),
            ("operations", self.operations, SemanticOperationFact),
            ("controls", self.controls, ControlFact),
            ("regions", self.regions, SemanticRegionFact),
            ("loops", self.loops, SemanticLoopFact),
            ("carries", self.carries, SemanticStateCarryFact),
            (
                "explicit_dependencies",
                self.explicit_dependencies,
                ExplicitDependencyFact,
            ),
            ("dispositions", self.dispositions, OccurrenceDisposition),
            ("diagnostics", self.diagnostics, Diagnostic),
        )
        for label, value, expected in type_contracts:
            _require_instance_tuple(f"KernelPlan.{label}", value, expected)
        if self.launch is not None and not isinstance(self.launch, SemanticLaunchFact):
            raise TypeError("KernelPlan.launch must be SemanticLaunchFact or None")

    def all_facts(self) -> tuple[SemanticFact, ...]:
        return (
            *self.axes,
            *self.buffers,
            *((self.launch,) if self.launch is not None else ()),
            *self.expressions,
            *self.variable_definitions,
            *self.calls,
            *self.accesses,
            *self.domains,
            *self.layouts,
            *self.annotations,
            *self.operations,
            *self.controls,
            *self.regions,
            *self.loops,
            *self.carries,
            *self.explicit_dependencies,
        )

    @property
    def semantic_tree(self) -> SemanticProgramTree:
        """Return the region-tree view without duplicating semantic facts."""

        return SemanticProgramTree(
            root_region_id=self.root_region_id,
            region_ids=tuple(region.id for region in self.regions),
        )
