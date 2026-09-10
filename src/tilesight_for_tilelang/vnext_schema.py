"""Frozen vNext fact, physical-overlay, and resolved-schedule contracts.

This module is deliberately data-only.  Phase 0 freezes the contracts and
their postconditions; Phase 1-3 progressively make the existing adapter
produce them.  It is not a second profiling pipeline and contains no TileLang
or TileSight runtime objects.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import cache
from itertools import pairwise
from math import isfinite
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from .contracts import content_digest
from .models import Diagnostic, FactSource, _FrozenJsonMap, _mapping_items
from .semantic_order import (
    semantic_region_ancestors,
    semantic_region_precedes,
    semantic_region_preorder,
)

VNEXT_SCHEMA_VERSION = "1.36"


@cache
def _resolved_type_hints(value_type: type[Any]) -> dict[str, Any]:
    """Resolve immutable schema annotations once per dataclass type."""

    return get_type_hints(value_type)


CoverageState = Literal["complete", "partial", "failed"]
OccurrenceState = Literal[
    "decoded_operation",
    "decoded_control",
    "decoded_region_metadata",
    "opaque_executable",
    "explicitly_non_executable",
]
BindingKind = Literal["exact", "split", "fused", "candidate", "unknown"]
BindingScope = Literal["action", "access", "control", "actor", "region"]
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
CompletionSemantics = Literal[
    "synchronous", "issue", "async_completion", "barrier_completion", "unknown"
]
PhysicalInstructionKind = Literal[
    "tensor_core",
    "cuda_core",
    "sfu",
    "load_store",
    "tma",
    "shared_memory",
    "tensor_memory",
]
PhysicalControlKind = Literal[
    "barrier", "commit", "wait", "fence", "branch", "loop", "sync", "token"
]
PhysicalThreadKind = Literal[
    "cta",
    "warpgroup",
    "warp",
    "thread",
    "cluster",
    "producer_warpgroup",
    "consumer_warpgroup",
]
PhysicalTransportKind = Literal[
    "tma", "cp_async", "vector_ldst", "scalar_ldst", "unknown"
]
PhysicalTransportDirection = Literal[
    "global_to_shared",
    "shared_to_register",
    "register_to_shared",
    "shared_to_global",
    "global_to_register",
    "register_to_global",
    "shared_to_shared",
    "unknown",
]
PhysicalReductionTopology = Literal[
    "warp_shuffle", "cta_allreduce", "shared_tree", "multi_stage", "unknown"
]
PhysicalMemoryScope = Literal[
    "global",
    "shared",
    "cluster_shared",
    "local",
    "register",
    "tensor_memory",
    "constant",
]
PhysicalRegisterPolicy = Literal[
    "fixed", "setmaxnreg", "compiler_allocated", "dynamic", "launch_bound"
]
PhysicalLimitingResource = Literal[
    "registers",
    "shared_memory",
    "blocks",
    "warps",
    "threads",
    "cluster",
    "launch_bounds",
    "unknown",
]
ResolvedActorRole = Literal["producer", "consumer", "mixed", "generic"]
ResolvedRegionKind = Literal[
    "kernel",
    "sequence",
    "loop",
    "periodic_loop",
    "persistent_loop",
    "branch",
    "actor",
    "native",
    "operation",
    "physical_only",
    "unknown",
]
GraphHintKind = Literal[
    "periodic_region",
    "actor_binding",
    "phase_grouping",
    "boundary_anchor",
    "resource_order",
]
GraphHintPolicy = Literal["require", "prefer"]
ResolvedResourceKind = Literal[
    "tensor_core",
    "cuda_core",
    "sfu",
    "tma",
    "shared_memory",
    "tensor_memory",
    "l2",
    "dram",
    "barrier",
]
ResolvedResourceOrderPolicy = Literal["fixed", "selected", "preferred"]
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
DerivedEvidenceStatus = Literal["exact", "symbolic", "unknown"]
PhaseGroupingRationale = Literal[
    "shared_iteration",
    "producer_consumer_pipeline",
    "explicit_sequence",
    "physical_fusion_candidate",
    "unknown",
]


def _require_choice(label: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        raise ValueError(
            f"{label} must be one of {tuple(sorted(allowed))}; got {value!r}"
        )


def _deep_immutable(value: Any) -> Any:
    """Clone nested contract data and make every collection immutable."""

    if isinstance(value, Mapping):
        items = _mapping_items("vNext contract mapping", value)
        if any(type(key) is not str for key, _item in items):
            raise TypeError("vNext contract mapping keys must be exact strings")
        return _FrozenJsonMap(
            tuple((key, _deep_immutable(item)) for key, item in items)
        )
    if type(value) in {tuple, list}:
        return tuple(_deep_immutable(item) for item in value)
    if isinstance(value, Sequence) and type(value) not in {str, bytes, bytearray}:
        raise TypeError("vNext sequences must use a plain trusted list or tuple")
    if type(value) in {set, frozenset}:
        return frozenset(_deep_immutable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        raise TypeError("vNext sets must use a plain trusted set or frozenset")
    if is_dataclass(value):
        updates = {
            item.name: _deep_immutable(getattr(value, item.name))
            for item in fields(value)
            if item.init
        }
        return replace(value, **updates)
    return value


def _require_instance_tuple(
    label: str, value: tuple[Any, ...], expected: type[Any]
) -> None:
    invalid = tuple(type(item).__name__ for item in value if type(item) is not expected)
    if invalid:
        raise TypeError(f"{label} contains invalid member types: {invalid}")


def _require_json_mapping(label: str, value: Mapping[str, Any]) -> None:
    def valid(item: Any) -> bool:
        if isinstance(item, Enum):
            return False
        if type(item) is float and not isfinite(item):
            return False
        if item is None or type(item) in {str, int, float, bool}:
            return True
        if type(item) in {tuple, list}:
            return all(valid(child) for child in item)
        if isinstance(item, Mapping):
            try:
                items = _mapping_items(label, item)
            except TypeError:
                return False
            return all(type(key) is str and valid(child) for key, child in items)
        return False

    if not isinstance(value, Mapping) or not valid(value):
        raise TypeError(f"{label} must contain only JSON-like values")


def _collect_type_errors(
    value: Any,
    annotation: Any,
    path: str,
) -> list[str]:
    """Recursively enforce dataclass field annotations at the public boundary."""

    if annotation is Any:
        return []
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        return (
            []
            if any(type(value) is type(item) and value == item for item in arguments)
            else [path]
        )
    if origin in {Union, UnionType}:
        return (
            []
            if any(not _collect_type_errors(value, item, path) for item in arguments)
            else [path]
        )
    if origin is tuple:
        if type(value) is not tuple:
            return [path]
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return [
                error
                for index, item in enumerate(value)
                for error in _collect_type_errors(
                    item, arguments[0], f"{path}[{index}]"
                )
            ]
        if len(value) != len(arguments):
            return [path]
        return [
            error
            for index, (item, item_type) in enumerate(
                zip(value, arguments, strict=True)
            )
            for error in _collect_type_errors(item, item_type, f"{path}[{index}]")
        ]
    if origin in {dict, Mapping}:
        if type(value) not in {dict, _FrozenJsonMap}:
            return [path]
        key_type, item_type = arguments or (Any, Any)
        return [
            error
            for key, item in value.items()
            for error in (
                *_collect_type_errors(key, key_type, f"{path}.<key>"),
                *_collect_type_errors(item, item_type, f"{path}[{key!r}]"),
            )
        ]
    if isinstance(annotation, type):
        if is_dataclass(annotation) or annotation in {str, int, float, bool}:
            if type(value) is not annotation:
                return [path]
        elif not isinstance(value, annotation):
            return [path]
        if is_dataclass(value):
            hints = _resolved_type_hints(type(value))
            return [
                error
                for item in fields(value)
                for error in _collect_type_errors(
                    getattr(value, item.name),
                    hints.get(item.name, Any),
                    f"{path}.{item.name}",
                )
            ]
        return []
    return []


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


def _require_derived_status(value: DerivedEvidenceStatus) -> None:
    _require_choice("derived evidence status", value, {"exact", "symbolic", "unknown"})


def _known_extent(value: int | str) -> bool:
    return (type(value) is int and value > 0) or (
        type(value) is str
        and bool(value.strip())
        and value.strip().lower() != "unknown"
    )


@dataclass(frozen=True)
class LogicalMultiplicityEvidence:
    logical_shape: tuple[int | str, ...]
    logical_count: int | str
    operation_ids: tuple[str, ...]
    axis_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["logical_multiplicity"] = field(
        init=False, default="logical_multiplicity"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.logical_shape or not self.operation_ids:
            raise ValueError("logical multiplicity requires shape and operations")
        if _duplicate_ids(self.operation_ids) or _duplicate_ids(self.axis_ids):
            raise ValueError("logical multiplicity operation/axis ids must be unique")
        if not all(
            _known_extent(item) for item in self.logical_shape
        ) or not _known_extent(self.logical_count):
            raise ValueError(
                "logical multiplicity cannot encode unknown/non-positive work"
            )
        if self.status == "exact" and (
            not all(type(item) is int for item in self.logical_shape)
            or type(self.logical_count) is not int
        ):
            raise ValueError(
                "exact logical multiplicity requires concrete integer work"
            )
        if (
            all(type(item) is int for item in self.logical_shape)
            and type(self.logical_count) is int
        ):
            product = 1
            for item in self.logical_shape:
                product *= item
            if product != self.logical_count:
                raise ValueError("logical multiplicity count must equal shape product")


@dataclass(frozen=True)
class AccessCanonicalizationEvidence:
    access_id: str
    canonical_buffer_id: str
    canonical_index_expr_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["access_canonicalization"] = field(
        init=False, default="access_canonicalization"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.access_id or not self.canonical_buffer_id:
            raise ValueError("access canonicalization requires access and buffer")
        if _duplicate_ids(self.canonical_index_expr_ids):
            raise ValueError("canonical index expression ids must be unique")


@dataclass(frozen=True)
class ContractionDomainEvidence:
    operation_id: str
    operand_access_ids: tuple[str, ...]
    result_access_ids: tuple[str, ...]
    batch_axis_ids: tuple[str, ...]
    free_axis_ids: tuple[str, ...]
    reduction_axis_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["contraction_domain"] = field(
        init=False, default="contraction_domain"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.operation_id or not self.operand_access_ids:
            raise ValueError("contraction domain requires operation and operands")
        if not self.free_axis_ids or not self.reduction_axis_ids:
            raise ValueError("contraction domain requires free and reduction axes")
        for label, values in (
            ("operand access", self.operand_access_ids),
            ("result access", self.result_access_ids),
            ("batch axis", self.batch_axis_ids),
            ("free axis", self.free_axis_ids),
            ("reduction axis", self.reduction_axis_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"contraction {label} ids must be unique")
        axis_sets = (
            set(self.batch_axis_ids),
            set(self.free_axis_ids),
            set(self.reduction_axis_ids),
        )
        if any(
            left & right
            for index, left in enumerate(axis_sets)
            for right in axis_sets[index + 1 :]
        ):
            raise ValueError("contraction batch/free/reduction axes must be disjoint")


@dataclass(frozen=True)
class ActorIntentEvidence:
    region_id: str
    control_id: str
    mode_expr_id: str
    role: ResolvedActorRole
    status: DerivedEvidenceStatus
    kind: Literal["actor_intent"] = field(init=False, default="actor_intent")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        _require_choice(
            "derived actor role",
            self.role,
            {"producer", "consumer", "mixed", "generic"},
        )


@dataclass(frozen=True)
class MmaLoweringPolicyEvidence:
    operation_id: str
    thread_axis_ids: tuple[str, ...]
    target_arch: str
    instruction_identity: str
    warp_tile: tuple[int, int, int]
    thread_count: int
    status: DerivedEvidenceStatus
    kind: Literal["mma_lowering_policy"] = field(
        init=False, default="mma_lowering_policy"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if (
            not self.operation_id
            or not self.target_arch
            or not self.instruction_identity
        ):
            raise ValueError(
                "MMA lowering policy evidence requires normalized identities"
            )
        if any(
            not item or item.strip() != item
            for item in (self.target_arch, self.instruction_identity)
        ):
            raise ValueError("MMA lowering policy identities must be normalized")
        if len(self.warp_tile) != 3 or any(item <= 0 for item in self.warp_tile):
            raise ValueError("MMA lowering policy requires a positive rank-3 warp tile")
        if self.thread_count <= 0:
            raise ValueError("MMA lowering policy requires a positive thread count")
        if not self.thread_axis_ids or _duplicate_ids(self.thread_axis_ids):
            raise ValueError("MMA lowering policy requires unique thread axes")
        if self.status != "exact":
            raise ValueError("registered lowering-policy evidence must be exact")


@dataclass(frozen=True)
class DependencyDerivationEvidence:
    source_fact_ids: tuple[str, ...]
    target_fact_ids: tuple[str, ...]
    dependency_kind: SemanticDependencyKind
    iteration_distance: int
    status: DerivedEvidenceStatus
    kind: Literal["dependency"] = field(init=False, default="dependency")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        _require_choice(
            "derived dependency kind",
            self.dependency_kind,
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
        if not self.source_fact_ids or not self.target_fact_ids:
            raise ValueError("derived dependency requires source and target facts")
        if _duplicate_ids(self.source_fact_ids) or _duplicate_ids(self.target_fact_ids):
            raise ValueError("derived dependency endpoint ids must be unique")
        if self.dependency_kind == "loop_carried":
            if self.iteration_distance <= 0:
                raise ValueError(
                    "loop-carried derived dependency requires positive distance"
                )
        elif self.iteration_distance != 0:
            raise ValueError("non-loop derived dependency requires zero distance")


@dataclass(frozen=True)
class CompletionDerivationEvidence:
    target_fact_ids: tuple[str, ...]
    semantics: CompletionSemantics
    status: DerivedEvidenceStatus
    kind: Literal["completion"] = field(init=False, default="completion")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        _require_choice(
            "derived completion semantics",
            self.semantics,
            {
                "synchronous",
                "issue",
                "async_completion",
                "barrier_completion",
                "unknown",
            },
        )
        if not self.target_fact_ids:
            raise ValueError("derived completion requires target facts")
        if _duplicate_ids(self.target_fact_ids):
            raise ValueError("derived completion target ids must be unique")
        if self.semantics == "unknown" and self.status != "unknown":
            raise ValueError("unknown completion semantics requires unknown status")


@dataclass(frozen=True)
class StateDerivationEvidence:
    state_access_ids: tuple[str, ...]
    semantic_loop_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["state"] = field(init=False, default="state")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.state_access_ids:
            raise ValueError("derived state requires semantic accesses")
        if _duplicate_ids(self.state_access_ids) or _duplicate_ids(
            self.semantic_loop_ids
        ):
            raise ValueError("derived state access/loop ids must be unique")


@dataclass(frozen=True)
class UnknownDerivedEvidence:
    reason: str
    status: Literal["unknown"] = field(init=False, default="unknown")
    kind: Literal["unknown"] = field(init=False, default="unknown")

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("unknown derived evidence requires a reason")


DerivedEvidencePayload = (
    LogicalMultiplicityEvidence
    | AccessCanonicalizationEvidence
    | ContractionDomainEvidence
    | ActorIntentEvidence
    | MmaLoweringPolicyEvidence
    | DependencyDerivationEvidence
    | CompletionDerivationEvidence
    | StateDerivationEvidence
    | UnknownDerivedEvidence
)


@dataclass(frozen=True)
class DerivedEvidenceRecord:
    id: str
    producer_id: str
    producer_version: str
    input_fact_ids: tuple[str, ...]
    payload: DerivedEvidencePayload
    confidence: float

    def __post_init__(self) -> None:
        if not self.id or not self.input_fact_ids:
            raise ValueError("derived evidence requires id and input facts")
        if _duplicate_ids(self.input_fact_ids):
            raise ValueError("derived evidence input fact ids must be unique")
        if not self.producer_id or not self.producer_version:
            raise ValueError("derived evidence requires producer identity and version")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("derived evidence confidence must be in [0, 1]")
        allowed_payload_types = (
            LogicalMultiplicityEvidence,
            AccessCanonicalizationEvidence,
            ContractionDomainEvidence,
            ActorIntentEvidence,
            MmaLoweringPolicyEvidence,
            DependencyDerivationEvidence,
            CompletionDerivationEvidence,
            StateDerivationEvidence,
            UnknownDerivedEvidence,
        )
        if type(self.payload) not in allowed_payload_types:
            raise TypeError("derived evidence requires a frozen typed payload")
        object.__setattr__(self, "payload", _deep_immutable(self.payload))

    @property
    def kind(self) -> str:
        return self.payload.kind


@dataclass(frozen=True)
class CandidateScheduleAction:
    id: str
    semantic_region_ids: tuple[str, ...]
    operation_ids: tuple[str, ...] = ()
    access_ids: tuple[str, ...] = ()
    control_ids: tuple[str, ...] = ()
    requested_completion_semantics: CompletionSemantics = "unknown"
    candidate_actor_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    producer_id: str = ""
    producer_version: str = ""

    def __post_init__(self) -> None:
        _require_choice(
            "candidate completion semantics",
            self.requested_completion_semantics,
            {
                "synchronous",
                "issue",
                "async_completion",
                "barrier_completion",
                "unknown",
            },
        )
        if not self.producer_id or not self.producer_version:
            raise ValueError("candidate action requires producer identity and version")
        if not (
            self.semantic_region_ids
            or self.operation_ids
            or self.access_ids
            or self.control_ids
        ):
            raise ValueError("candidate action requires at least one semantic origin")
        for label, values in (
            ("semantic region", self.semantic_region_ids),
            ("operation", self.operation_ids),
            ("access", self.access_ids),
            ("control", self.control_ids),
            ("actor", self.candidate_actor_ids),
            ("evidence", self.evidence_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"candidate action {label} ids must be unique")


@dataclass(frozen=True)
class PhaseGroupingEvidence:
    id: str
    action_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]
    derived_evidence_ids: tuple[str, ...]
    rationale: PhaseGroupingRationale
    source: FactSource
    producer_id: str
    producer_version: str
    physical_binding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "phase grouping rationale",
            self.rationale,
            {
                "shared_iteration",
                "producer_consumer_pipeline",
                "explicit_sequence",
                "physical_fusion_candidate",
                "unknown",
            },
        )
        if not self.id or len(self.action_ids) < 2:
            raise ValueError("phase grouping evidence requires id and multiple actions")
        if not (
            self.semantic_fact_ids
            or self.derived_evidence_ids
            or self.physical_binding_ids
        ):
            raise ValueError("phase grouping evidence requires supporting facts")
        if not self.producer_id or not self.producer_version:
            raise ValueError(
                "phase grouping evidence requires producer identity/version"
            )
        for label, values in (
            ("action", self.action_ids),
            ("semantic fact", self.semantic_fact_ids),
            ("derived evidence", self.derived_evidence_ids),
            ("physical binding", self.physical_binding_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"phase grouping {label} ids must be unique")


@dataclass(frozen=True)
class GraphConstructionHint:
    id: str
    kind: GraphHintKind
    target_semantic_fact_ids: tuple[str, ...]
    source: FactSource
    ordered_target_ids: tuple[str, ...] = ()
    resource: ResolvedResourceKind | None = None
    policy: GraphHintPolicy | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "graph hint kind",
            self.kind,
            {
                "periodic_region",
                "actor_binding",
                "phase_grouping",
                "boundary_anchor",
                "resource_order",
            },
        )
        if not self.target_semantic_fact_ids:
            raise ValueError("graph construction hint requires semantic targets")
        if self.kind == "resource_order":
            if (
                not self.ordered_target_ids
                or self.resource is None
                or self.policy is None
            ):
                raise ValueError(
                    "resource-order hint requires ordered targets, resource, and policy"
                )
            _require_choice(
                "graph hint resource",
                self.resource,
                {
                    "tensor_core",
                    "cuda_core",
                    "sfu",
                    "tma",
                    "shared_memory",
                    "tensor_memory",
                    "l2",
                    "dram",
                    "barrier",
                },
            )
            _require_choice("graph hint policy", self.policy, {"require", "prefer"})
        elif (
            self.ordered_target_ids
            or self.resource is not None
            or self.policy is not None
        ):
            raise ValueError(
                "only resource-order hints may carry order/resource/policy fields"
            )
        object.__setattr__(self, "source", _deep_immutable(self.source))


@dataclass(frozen=True)
class AcceptedGraphConstructionHints:
    hints: tuple[GraphConstructionHint, ...] = ()
    rejected_hint_ids: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "hints", _deep_immutable(self.hints))
        object.__setattr__(
            self, "rejected_hint_ids", _deep_immutable(self.rejected_hint_ids)
        )
        object.__setattr__(self, "diagnostics", _deep_immutable(self.diagnostics))
        _require_instance_tuple(
            "AcceptedGraphConstructionHints.hints", self.hints, GraphConstructionHint
        )
        _require_instance_tuple(
            "AcceptedGraphConstructionHints.diagnostics", self.diagnostics, Diagnostic
        )


@dataclass(frozen=True)
class PhysicalCheckpoint:
    id: str
    source: FactSource
    covered_semantic_region_ids: tuple[str, ...] = ()
    uncovered_semantic_region_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhysicalOccurrenceCoverage:
    """Auditable partition of executable occurrences seen at one checkpoint."""

    id: str
    checkpoint_id: str
    census_digest: str
    observed_executable_occurrences: int
    observed_signature_counts: tuple[tuple[str, int], ...]
    evidence_occurrence_counts: tuple[tuple[str, int], ...]
    source: FactSource

    def __post_init__(self) -> None:
        if not self.census_digest or self.census_digest.strip() != self.census_digest:
            raise ValueError("physical occurrence census digest must be normalized")
        if (
            type(self.observed_executable_occurrences) is not int
            or self.observed_executable_occurrences < 0
        ):
            raise ValueError(
                "physical occurrence count must be an exact non-negative integer"
            )
        evidence_ids = tuple(item[0] for item in self.evidence_occurrence_counts)
        if _duplicate_ids(evidence_ids):
            raise ValueError("physical occurrence evidence ids must be unique")
        if any(
            type(evidence_id) is not str
            or not evidence_id
            or evidence_id.strip() != evidence_id
            or type(count) is not int
            or count <= 0
            for evidence_id, count in self.evidence_occurrence_counts
        ):
            raise ValueError(
                "physical occurrence ledger entries require normalized ids and "
                "positive exact counts"
            )
        signatures = tuple(item[0] for item in self.observed_signature_counts)
        if _duplicate_ids(signatures) or any(
            type(signature) is not str
            or not signature
            or signature.strip() != signature
            or type(count) is not int
            or count <= 0
            for signature, count in self.observed_signature_counts
        ):
            raise ValueError(
                "physical occurrence signatures require unique normalized names "
                "and positive exact counts"
            )


@dataclass(frozen=True)
class PhysicalCompiledKernelEvidence:
    id: str
    kernel_name: str
    binary_identity: str | None
    source: FactSource
    source_identity: str | None = None
    compiled_artifact_identity: str | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("source_identity", self.source_identity),
            ("binary_identity", self.binary_identity),
            ("compiled_artifact_identity", self.compiled_artifact_identity),
        ):
            if value is not None and (
                type(value) is not str or not value or value.strip() != value
            ):
                raise ValueError(
                    f"compiled kernel {label} must be an exact normalized string"
                )


@dataclass(frozen=True)
class PhysicalLaunchEvidence:
    id: str
    compiled_kernel_id: str
    grid: tuple[int | str, int | str, int | str]
    block: tuple[int | str, int | str, int | str]
    cluster: tuple[int | str, int | str, int | str] | None
    dynamic_smem_bytes: int | str | None
    source: FactSource


@dataclass(frozen=True)
class PhysicalInstructionGroup:
    id: str
    compiled_kernel_id: str
    kind: PhysicalInstructionKind
    instruction_fingerprints: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical instruction kind",
            self.kind,
            {
                "tensor_core",
                "cuda_core",
                "sfu",
                "load_store",
                "tma",
                "shared_memory",
                "tensor_memory",
            },
        )
        if not self.instruction_fingerprints:
            raise ValueError("physical instruction group requires fingerprints")


@dataclass(frozen=True)
class PhysicalControlGroup:
    id: str
    compiled_kernel_id: str
    kind: PhysicalControlKind
    paired_group_ids: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical control kind",
            self.kind,
            {"barrier", "commit", "wait", "fence", "branch", "loop", "sync", "token"},
        )


@dataclass(frozen=True)
class PhysicalThreadGroup:
    id: str
    compiled_kernel_id: str
    kind: PhysicalThreadKind
    thread_ranges: tuple[tuple[int, int], ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical thread kind",
            self.kind,
            {
                "cta",
                "warpgroup",
                "warp",
                "thread",
                "cluster",
                "producer_warpgroup",
                "consumer_warpgroup",
            },
        )
        if not self.thread_ranges:
            raise ValueError("physical thread group requires at least one thread range")
        if any(start < 0 or end < start for start, end in self.thread_ranges):
            raise ValueError(
                "physical thread ranges must be non-negative inclusive ranges"
            )


@dataclass(frozen=True)
class PhysicalUnknownGroup:
    id: str
    compiled_kernel_id: str
    kind_hint: str | None
    reason: str
    source: FactSource


@dataclass(frozen=True)
class PhysicalLaneMappingEvidence:
    id: str
    layout_mapping_id: str
    thread_group_id: str
    lanes_per_axis: tuple[tuple[str, int], ...]
    vector_width: int
    source: FactSource

    def __post_init__(self) -> None:
        if not self.lanes_per_axis:
            raise ValueError("physical lane mapping requires at least one axis mapping")
        axis_ids = tuple(item[0] for item in self.lanes_per_axis)
        if _duplicate_ids(axis_ids):
            raise ValueError("physical lane mapping axis ids must be unique")
        if any(not axis_id or axis_id != axis_id.strip() for axis_id in axis_ids):
            raise ValueError(
                "physical lane mapping axis ids must be non-empty and normalized"
            )
        if any(lane_count <= 0 for _, lane_count in self.lanes_per_axis):
            raise ValueError("physical lane counts must be positive")
        if self.vector_width <= 0:
            raise ValueError("physical lane vector width must be positive")


@dataclass(frozen=True)
class PhysicalTransportEvidence:
    id: str
    semantic_fact_ids: tuple[str, ...]
    physical_group_ids: tuple[str, ...]
    transport: PhysicalTransportKind
    direction: PhysicalTransportDirection
    instruction_fingerprint: str | None
    source: FactSource

    def __post_init__(self) -> None:
        if not self.semantic_fact_ids or not self.physical_group_ids:
            raise ValueError(
                "physical transport requires semantic and physical endpoints"
            )
        if _duplicate_ids(self.semantic_fact_ids) or _duplicate_ids(
            self.physical_group_ids
        ):
            raise ValueError("physical transport endpoints must be unique")
        if len(self.physical_group_ids) != 1:
            raise ValueError(
                "physical transport requires exactly one instruction group; "
                "multi-group transport needs a typed mapping contract"
            )
        _require_choice(
            "physical transport",
            self.transport,
            {"tma", "cp_async", "vector_ldst", "scalar_ldst", "unknown"},
        )
        _require_choice(
            "physical transport direction",
            self.direction,
            {
                "global_to_shared",
                "shared_to_register",
                "register_to_shared",
                "shared_to_global",
                "global_to_register",
                "register_to_global",
                "shared_to_shared",
                "unknown",
            },
        )


@dataclass(frozen=True)
class PhysicalReductionEvidence:
    id: str
    operation_id: str
    physical_group_ids: tuple[str, ...]
    topology: PhysicalReductionTopology
    participant_thread_group_ids: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        if not self.physical_group_ids or not self.participant_thread_group_ids:
            raise ValueError("physical reduction requires groups and participants")
        if _duplicate_ids(self.physical_group_ids) or _duplicate_ids(
            self.participant_thread_group_ids
        ):
            raise ValueError("physical reduction endpoints must be unique")
        _require_choice(
            "physical reduction topology",
            self.topology,
            {"warp_shuffle", "cta_allreduce", "shared_tree", "multi_stage", "unknown"},
        )


@dataclass(frozen=True)
class PhysicalMemoryAllocationEvidence:
    id: str
    buffer_id: str | None
    scope: PhysicalMemoryScope
    size_bytes: int | str
    reused_with_allocation_ids: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical memory scope",
            self.scope,
            {
                "global",
                "shared",
                "cluster_shared",
                "local",
                "register",
                "tensor_memory",
                "constant",
            },
        )


@dataclass(frozen=True)
class PhysicalRegisterPolicyEvidence:
    id: str
    thread_group_id: str
    registers_per_thread: int | str
    policy: PhysicalRegisterPolicy
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical register policy",
            self.policy,
            {"fixed", "setmaxnreg", "compiler_allocated", "dynamic", "launch_bound"},
        )


@dataclass(frozen=True)
class PhysicalOccupancyEvidence:
    id: str
    compiled_kernel_id: str
    resident_ctas_per_sm: int | None
    limiting_resources: tuple[PhysicalLimitingResource, ...]
    source: FactSource

    def __post_init__(self) -> None:
        if self.resident_ctas_per_sm is not None and (
            type(self.resident_ctas_per_sm) is not int or self.resident_ctas_per_sm <= 0
        ):
            raise ValueError(
                "physical occupancy must be a positive exact integer or unknown"
            )
        for resource in self.limiting_resources:
            _require_choice(
                "physical occupancy limiting resource",
                resource,
                {
                    "registers",
                    "shared_memory",
                    "blocks",
                    "warps",
                    "threads",
                    "cluster",
                    "launch_bounds",
                    "unknown",
                },
            )


@dataclass(frozen=True)
class SemanticPhysicalBinding:
    id: str
    scope: BindingScope
    kind: BindingKind
    semantic_fact_ids: tuple[str, ...]
    physical_group_ids: tuple[str, ...]
    source: FactSource
    confidence: float
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "semantic/physical binding scope",
            self.scope,
            {"action", "access", "control", "actor", "region"},
        )
        _require_choice(
            "semantic/physical binding kind",
            self.kind,
            {"exact", "split", "fused", "candidate", "unknown"},
        )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("semantic/physical binding confidence must be in [0, 1]")
        if not self.semantic_fact_ids or not self.physical_group_ids:
            raise ValueError(
                "semantic/physical binding requires non-empty semantic and physical sides"
            )
        if _duplicate_ids(self.semantic_fact_ids) or _duplicate_ids(
            self.physical_group_ids
        ):
            raise ValueError("binding endpoints must be unique")
        if _duplicate_ids(self.evidence_ids):
            raise ValueError("binding evidence IDs must be unique")
        if self.kind == "exact" and not (
            len(self.semantic_fact_ids) == len(self.physical_group_ids) == 1
        ):
            raise ValueError(
                "exact binding requires one semantic and one physical fact"
            )
        if self.kind == "split" and not (
            len(self.semantic_fact_ids) == 1 and len(self.physical_group_ids) > 1
        ):
            raise ValueError(
                "split binding requires one semantic and multiple physical facts"
            )
        if self.kind == "fused" and not (
            len(self.semantic_fact_ids) > 1 and len(self.physical_group_ids) == 1
        ):
            raise ValueError(
                "fused binding requires multiple semantic and one physical fact"
            )


@dataclass(frozen=True)
class PhysicalExecutionOverlay:
    schema_version: str
    checkpoints: tuple[PhysicalCheckpoint, ...] = ()
    occurrence_coverages: tuple[PhysicalOccurrenceCoverage, ...] = ()
    compiled_kernels: tuple[PhysicalCompiledKernelEvidence, ...] = ()
    launches: tuple[PhysicalLaunchEvidence, ...] = ()
    instruction_groups: tuple[PhysicalInstructionGroup, ...] = ()
    control_groups: tuple[PhysicalControlGroup, ...] = ()
    thread_groups: tuple[PhysicalThreadGroup, ...] = ()
    lane_mappings: tuple[PhysicalLaneMappingEvidence, ...] = ()
    transports: tuple[PhysicalTransportEvidence, ...] = ()
    reductions: tuple[PhysicalReductionEvidence, ...] = ()
    memory_allocations: tuple[PhysicalMemoryAllocationEvidence, ...] = ()
    register_policies: tuple[PhysicalRegisterPolicyEvidence, ...] = ()
    occupancy: tuple[PhysicalOccupancyEvidence, ...] = ()
    binding_candidates: tuple[SemanticPhysicalBinding, ...] = ()
    unknown_groups: tuple[PhysicalUnknownGroup, ...] = ()
    coverage_state: CoverageState = "partial"
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "physical overlay coverage state",
            self.coverage_state,
            {"complete", "partial", "failed"},
        )
        for item in fields(self):
            if item.name not in {"schema_version", "coverage_state"}:
                object.__setattr__(
                    self, item.name, _deep_immutable(getattr(self, item.name))
                )
        type_contracts = (
            ("checkpoints", self.checkpoints, PhysicalCheckpoint),
            (
                "occurrence_coverages",
                self.occurrence_coverages,
                PhysicalOccurrenceCoverage,
            ),
            ("compiled_kernels", self.compiled_kernels, PhysicalCompiledKernelEvidence),
            ("launches", self.launches, PhysicalLaunchEvidence),
            ("instruction_groups", self.instruction_groups, PhysicalInstructionGroup),
            ("control_groups", self.control_groups, PhysicalControlGroup),
            ("thread_groups", self.thread_groups, PhysicalThreadGroup),
            ("lane_mappings", self.lane_mappings, PhysicalLaneMappingEvidence),
            ("transports", self.transports, PhysicalTransportEvidence),
            ("reductions", self.reductions, PhysicalReductionEvidence),
            (
                "memory_allocations",
                self.memory_allocations,
                PhysicalMemoryAllocationEvidence,
            ),
            (
                "register_policies",
                self.register_policies,
                PhysicalRegisterPolicyEvidence,
            ),
            ("occupancy", self.occupancy, PhysicalOccupancyEvidence),
            ("binding_candidates", self.binding_candidates, SemanticPhysicalBinding),
            ("unknown_groups", self.unknown_groups, PhysicalUnknownGroup),
            ("diagnostics", self.diagnostics, Diagnostic),
        )
        for label, value, expected in type_contracts:
            _require_instance_tuple(
                f"PhysicalExecutionOverlay.{label}", value, expected
            )

    def all_evidence_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *(item.id for item in self.checkpoints),
                *(item.id for item in self.occurrence_coverages),
                *(item.id for item in self.compiled_kernels),
                *(item.id for item in self.launches),
                *(item.id for item in self.instruction_groups),
                *(item.id for item in self.control_groups),
                *(item.id for item in self.thread_groups),
                *(item.id for item in self.unknown_groups),
                *(item.id for item in self.lane_mappings),
                *(item.id for item in self.transports),
                *(item.id for item in self.reductions),
                *(item.id for item in self.memory_allocations),
                *(item.id for item in self.register_policies),
                *(item.id for item in self.occupancy),
                *(item.id for item in self.binding_candidates),
            )
        )

    def schedulable_group_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *(item.id for item in self.instruction_groups),
                *(item.id for item in self.control_groups),
                *(item.id for item in self.unknown_groups),
            )
        )

    def all_group_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *self.schedulable_group_ids(),
                *(item.id for item in self.thread_groups),
            )
        )

    @property
    def unknown_group_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.unknown_groups)


@dataclass(frozen=True)
class CompiledScheduleConstraints:
    id: str
    order_policy: Literal["fixed", "best_effort"]
    ordered_input_ids: tuple[str, ...] = ()
    best_effort_input_ids: tuple[str, ...] = ()
    semantic_dependency_ids: tuple[str, ...] = ()
    control_fact_ids: tuple[str, ...] = ()
    action_thread_group_assignments: tuple[tuple[str, str], ...] = ()
    sources: tuple[FactSource, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("compiled constraints require a stable id")
        if self.order_policy not in {"fixed", "best_effort"}:
            raise ValueError("compiled order policy must be fixed or best_effort")
        if self.order_policy == "fixed" and not self.ordered_input_ids:
            raise ValueError("fixed compiled order requires an order specification")
        if self.order_policy == "fixed" and self.best_effort_input_ids:
            raise ValueError("fixed compiled order cannot carry best-effort inputs")
        if self.order_policy == "best_effort" and (
            self.ordered_input_ids or not self.best_effort_input_ids
        ):
            raise ValueError(
                "best_effort compiled order requires unordered inputs and no fixed order"
            )
        if _duplicate_ids(self.ordered_input_ids):
            raise ValueError("compiled order input ids must be unique")
        if _duplicate_ids(self.best_effort_input_ids):
            raise ValueError("compiled best-effort input ids must be unique")
        if _duplicate_ids(self.semantic_dependency_ids):
            raise ValueError("compiled semantic dependency ids must be unique")
        if _duplicate_ids(self.control_fact_ids):
            raise ValueError("compiled control fact ids must be unique")
        if len(set(self.action_thread_group_assignments)) != len(
            self.action_thread_group_assignments
        ):
            raise ValueError("compiled action/thread assignments must be unique")
        if not self.sources:
            raise ValueError("compiled constraints require compiler/lowering evidence")
        allowed = {"lowering_checkpoint", "generated_cuda", "binary_metadata"}
        invalid = tuple(
            source.kind for source in self.sources if source.kind not in allowed
        )
        if invalid:
            raise ValueError(
                "compiled constraints require lowering/codegen/binary provenance; "
                f"got {invalid}"
            )
        if any(
            not source.source_ref or not source.extractor_version
            for source in self.sources
        ):
            raise ValueError(
                "compiled constraints require source_ref and extractor_version"
            )
        object.__setattr__(self, "sources", _deep_immutable(self.sources))


@dataclass(frozen=True)
class RealizedExecutionTrace:
    order_policy: Literal["realized"]
    observed_interleaving: tuple[tuple[str, float], ...]
    source: FactSource
    coverage_state: Literal["complete", "partial"] = "partial"

    def __post_init__(self) -> None:
        if self.order_policy != "realized":
            raise ValueError("realized execution trace order_policy must be realized")
        _require_choice(
            "realized trace coverage", self.coverage_state, {"complete", "partial"}
        )
        if not self.observed_interleaving:
            raise ValueError("realized execution trace requires observations")
        if self.source.kind != "runtime_trace":
            raise ValueError("realized execution order requires runtime trace evidence")
        if not self.source.source_ref or not self.source.extractor_version:
            raise ValueError(
                "realized execution trace requires source_ref and extractor_version"
            )
        timestamps = tuple(item[1] for item in self.observed_interleaving)
        if any(not isfinite(item) or item < 0.0 for item in timestamps):
            raise ValueError(
                "realized execution timestamps must be finite and non-negative"
            )
        if any(left > right for left, right in pairwise(timestamps)):
            raise ValueError("realized execution timestamps must be monotonic")
        object.__setattr__(self, "source", _deep_immutable(self.source))


@dataclass(frozen=True)
class ResolvedActor:
    id: str
    role: ResolvedActorRole
    binding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "resolved actor role",
            self.role,
            {"producer", "consumer", "mixed", "generic"},
        )


@dataclass(frozen=True)
class ResolvedPhase:
    id: str
    actor_id: str
    semantic_region_ids: tuple[str, ...]
    candidate_action_ids: tuple[str, ...] = ()
    physical_group_ids: tuple[str, ...] = ()
    binding_ids: tuple[str, ...] = ()
    grouping_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_action_ids and not self.physical_group_ids:
            raise ValueError(
                "resolved phase requires candidate-action or physical-group origin"
            )
        for label, values in (
            ("semantic region", self.semantic_region_ids),
            ("candidate action", self.candidate_action_ids),
            ("physical group", self.physical_group_ids),
            ("binding", self.binding_ids),
            ("grouping evidence", self.grouping_evidence_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"resolved phase {label} ids must be unique")


@dataclass(frozen=True)
class ResolvedDependency:
    id: str
    source_phase_id: str
    target_phase_id: str
    kind: SemanticDependencyKind
    evidence_ids: tuple[str, ...]
    iteration_distance: int = 0

    def __post_init__(self) -> None:
        _require_choice(
            "resolved dependency kind",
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
        if not self.evidence_ids:
            raise ValueError("resolved dependency requires input evidence")
        if self.kind == "loop_carried":
            if self.iteration_distance <= 0:
                raise ValueError("loop-carried dependency requires positive distance")
        elif self.iteration_distance != 0:
            raise ValueError("non-loop-carried dependency requires zero distance")
        if self.source_phase_id == self.target_phase_id and self.kind != "loop_carried":
            raise ValueError("only loop-carried dependencies may be self edges")


@dataclass(frozen=True)
class ResolvedState:
    id: str
    region_id: str
    phase_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.phase_ids or not self.semantic_fact_ids or not self.evidence_ids:
            raise ValueError(
                "resolved state requires phases, semantic facts, and evidence"
            )
        for values in (self.phase_ids, self.semantic_fact_ids, self.evidence_ids):
            if _duplicate_ids(values):
                raise ValueError("resolved state references must be unique")


@dataclass(frozen=True)
class ResolvedCarry:
    id: str
    state_id: str
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.iteration_distance <= 0 or not self.evidence_ids:
            raise ValueError("resolved carry requires positive distance and evidence")
        if _duplicate_ids(self.evidence_ids):
            raise ValueError("resolved carry evidence must be unique")


@dataclass(frozen=True)
class ResolvedPipelineBuffer:
    id: str
    semantic_buffer_ids: tuple[str, ...]
    producer_phase_ids: tuple[str, ...]
    consumer_phase_ids: tuple[str, ...]
    capacity: int | str | None
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not (
            self.semantic_buffer_ids
            and self.producer_phase_ids
            and self.consumer_phase_ids
            and self.evidence_ids
        ):
            raise ValueError(
                "resolved pipeline buffer requires buffers, producers, consumers, and evidence"
            )
        if type(self.capacity) is int and self.capacity <= 0:
            raise ValueError("resolved pipeline buffer capacity must be positive")
        for values in (
            self.semantic_buffer_ids,
            self.producer_phase_ids,
            self.consumer_phase_ids,
            self.evidence_ids,
        ):
            if _duplicate_ids(values):
                raise ValueError("resolved pipeline buffer references must be unique")


@dataclass(frozen=True)
class ResolvedResourceOrder:
    id: str
    resource: ResolvedResourceKind
    phase_ids: tuple[str, ...]
    policy: ResolvedResourceOrderPolicy
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_choice(
            "resolved resource",
            self.resource,
            {
                "tensor_core",
                "cuda_core",
                "sfu",
                "tma",
                "shared_memory",
                "tensor_memory",
                "l2",
                "dram",
                "barrier",
            },
        )
        _require_choice(
            "resolved resource order policy",
            self.policy,
            {"fixed", "selected", "preferred"},
        )
        if not self.phase_ids or not self.evidence_ids:
            raise ValueError("resolved resource order requires phases and evidence")
        if _duplicate_ids(self.phase_ids) or _duplicate_ids(self.evidence_ids):
            raise ValueError("resolved resource order phases/evidence must be unique")


@dataclass(frozen=True)
class ResolvedCompiledConstraintWitness:
    id: str
    compiled_constraint_id: str
    phase_ids: tuple[str, ...]
    outcome: Literal["preserved", "selected"]
    supporting_dependency_ids: tuple[str, ...] = ()
    supporting_binding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "compiled constraint witness outcome",
            self.outcome,
            {"preserved", "selected"},
        )
        if not self.id or not self.compiled_constraint_id or not self.phase_ids:
            raise ValueError("compiled constraint witness requires ids and phases")
        for label, values in (
            ("phase", self.phase_ids),
            ("dependency", self.supporting_dependency_ids),
            ("binding", self.supporting_binding_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(
                    f"compiled constraint witness {label} ids must be unique"
                )


@dataclass(frozen=True)
class PeriodicRegionAnnotation:
    id: str
    resolved_region_id: str
    semantic_loop_ids: tuple[str, ...]
    iterations: int | None
    iterations_expr_id: str | None = None
    stages: int | None = None
    boundary_anchor_phase_id: str | None = None
    selection_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if _duplicate_ids(self.semantic_loop_ids):
            raise ValueError("periodic semantic loop IDs must be unique")
        if _duplicate_ids(self.selection_evidence_ids):
            raise ValueError("periodic selection evidence IDs must be unique")
        if self.iterations is not None and self.iterations_expr_id is not None:
            raise ValueError(
                "periodic annotation cannot have both an iteration count and expression"
            )
        if self.iterations is not None and self.iterations <= 0:
            raise ValueError("periodic annotation iterations must be positive")
        if self.stages is not None and self.stages <= 0:
            raise ValueError("periodic annotation stages must be positive")


@dataclass(frozen=True)
class ResolvedExecutionRegion:
    id: str
    kind: ResolvedRegionKind
    parent_id: str | None
    child_ids: tuple[str, ...] = ()
    semantic_region_ids: tuple[str, ...] = ()
    phase_ids: tuple[str, ...] = ()
    physical_group_ids: tuple[str, ...] = ()
    periodic_annotation_id: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "resolved execution region kind",
            self.kind,
            {
                "kernel",
                "sequence",
                "loop",
                "periodic_loop",
                "persistent_loop",
                "branch",
                "actor",
                "native",
                "operation",
                "physical_only",
                "unknown",
            },
        )


@dataclass(frozen=True)
class ResolvedScheduleGraph:
    schema_version: str
    resolver_id: str
    resolver_version: str
    semantic_root_region_id: str
    root_execution_region_id: str
    execution_regions: tuple[ResolvedExecutionRegion, ...] = ()
    periodic_annotations: tuple[PeriodicRegionAnnotation, ...] = ()
    phases: tuple[ResolvedPhase, ...] = ()
    actors: tuple[ResolvedActor, ...] = ()
    dependencies: tuple[ResolvedDependency, ...] = ()
    states: tuple[ResolvedState, ...] = ()
    carries: tuple[ResolvedCarry, ...] = ()
    pipeline_buffers: tuple[ResolvedPipelineBuffer, ...] = ()
    resource_orders: tuple[ResolvedResourceOrder, ...] = ()
    compiled_constraint_witnesses: tuple[ResolvedCompiledConstraintWitness, ...] = ()
    bindings: tuple[SemanticPhysicalBinding, ...] = ()
    consumed_action_ids: tuple[str, ...] = ()
    unresolved_action_ids: tuple[str, ...] = ()
    consumed_grouping_evidence_ids: tuple[str, ...] = ()
    unresolved_grouping_evidence_ids: tuple[str, ...] = ()
    consumed_physical_group_ids: tuple[str, ...] = ()
    unknown_physical_group_ids: tuple[str, ...] = ()
    unresolved_thread_group_ids: tuple[str, ...] = ()
    unresolved_binding_candidate_ids: tuple[str, ...] = ()
    unresolved_carry_fact_ids: tuple[str, ...] = ()
    consumed_internal_dependency_evidence_ids: tuple[str, ...] = ()
    unresolved_dependency_evidence_ids: tuple[str, ...] = ()
    unresolved_graph_hint_ids: tuple[str, ...] = ()
    unresolved_periodic_loop_ids: tuple[str, ...] = ()
    unresolved_state_evidence_ids: tuple[str, ...] = ()
    unresolved_compiled_constraint_ids: tuple[str, ...] = ()
    coverage_state: CoverageState = "partial"
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "resolved graph coverage state",
            self.coverage_state,
            {"complete", "partial", "failed"},
        )
        if not self.resolver_id or not self.resolver_version:
            raise ValueError("resolved graph requires resolver identity and version")
        for label, values in (
            ("consumed action", self.consumed_action_ids),
            ("unresolved action", self.unresolved_action_ids),
            ("consumed grouping evidence", self.consumed_grouping_evidence_ids),
            ("unresolved grouping evidence", self.unresolved_grouping_evidence_ids),
            ("consumed physical group", self.consumed_physical_group_ids),
            ("unknown physical group", self.unknown_physical_group_ids),
            ("unresolved thread group", self.unresolved_thread_group_ids),
            (
                "unresolved binding candidate",
                self.unresolved_binding_candidate_ids,
            ),
            ("unresolved carry fact", self.unresolved_carry_fact_ids),
            (
                "consumed internal dependency evidence",
                self.consumed_internal_dependency_evidence_ids,
            ),
            (
                "unresolved dependency evidence",
                self.unresolved_dependency_evidence_ids,
            ),
            ("unresolved graph hint", self.unresolved_graph_hint_ids),
            ("unresolved periodic loop", self.unresolved_periodic_loop_ids),
            ("unresolved state evidence", self.unresolved_state_evidence_ids),
            (
                "unresolved compiled constraint",
                self.unresolved_compiled_constraint_ids,
            ),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"resolved {label} ids must be unique")
        for item in fields(self):
            if item.name not in {
                "schema_version",
                "resolver_id",
                "resolver_version",
                "semantic_root_region_id",
                "root_execution_region_id",
                "coverage_state",
            }:
                object.__setattr__(
                    self, item.name, _deep_immutable(getattr(self, item.name))
                )
        type_contracts = (
            ("execution_regions", self.execution_regions, ResolvedExecutionRegion),
            (
                "periodic_annotations",
                self.periodic_annotations,
                PeriodicRegionAnnotation,
            ),
            ("phases", self.phases, ResolvedPhase),
            ("actors", self.actors, ResolvedActor),
            ("dependencies", self.dependencies, ResolvedDependency),
            ("states", self.states, ResolvedState),
            ("carries", self.carries, ResolvedCarry),
            ("pipeline_buffers", self.pipeline_buffers, ResolvedPipelineBuffer),
            ("resource_orders", self.resource_orders, ResolvedResourceOrder),
            (
                "compiled_constraint_witnesses",
                self.compiled_constraint_witnesses,
                ResolvedCompiledConstraintWitness,
            ),
            ("bindings", self.bindings, SemanticPhysicalBinding),
            ("diagnostics", self.diagnostics, Diagnostic),
        )
        for label, value, expected in type_contracts:
            _require_instance_tuple(f"ResolvedScheduleGraph.{label}", value, expected)


@dataclass(frozen=True)
class AnalysisPlanBundle:
    """The final vNext bundle contract, not a parallel profiling pipeline."""

    semantic: KernelPlan
    derived_evidence: tuple[DerivedEvidenceRecord, ...] = ()
    candidate_actions: tuple[CandidateScheduleAction, ...] = ()
    phase_grouping_evidence: tuple[PhaseGroupingEvidence, ...] = ()
    unresolved_semantic_fact_ids: tuple[str, ...] = ()
    accepted_hints: AcceptedGraphConstructionHints = field(
        default_factory=AcceptedGraphConstructionHints
    )
    physical_overlay: PhysicalExecutionOverlay | None = None
    compiled_constraints: CompiledScheduleConstraints | None = None
    resolved_schedule: ResolvedScheduleGraph | None = None
    realized_trace: RealizedExecutionTrace | None = None
    facts_digest: str = field(init=False)

    def __post_init__(self) -> None:
        from .contracts import content_digest
        from .serialization import to_jsonable

        for name in (
            "semantic",
            "derived_evidence",
            "candidate_actions",
            "phase_grouping_evidence",
            "unresolved_semantic_fact_ids",
            "accepted_hints",
            "physical_overlay",
            "compiled_constraints",
            "resolved_schedule",
            "realized_trace",
        ):
            object.__setattr__(self, name, _deep_immutable(getattr(self, name)))
        if type(self.semantic) is not KernelPlan:
            raise TypeError("AnalysisPlanBundle.semantic must be KernelPlan")
        _require_instance_tuple(
            "AnalysisPlanBundle.derived_evidence",
            self.derived_evidence,
            DerivedEvidenceRecord,
        )
        _require_instance_tuple(
            "AnalysisPlanBundle.candidate_actions",
            self.candidate_actions,
            CandidateScheduleAction,
        )
        _require_instance_tuple(
            "AnalysisPlanBundle.phase_grouping_evidence",
            self.phase_grouping_evidence,
            PhaseGroupingEvidence,
        )
        if _duplicate_ids(self.unresolved_semantic_fact_ids):
            raise ValueError("unresolved semantic fact ids must be unique")
        if type(self.accepted_hints) is not AcceptedGraphConstructionHints:
            raise TypeError(
                "AnalysisPlanBundle.accepted_hints must be AcceptedGraphConstructionHints"
            )
        if (
            self.physical_overlay is not None
            and type(self.physical_overlay) is not PhysicalExecutionOverlay
        ):
            raise TypeError(
                "AnalysisPlanBundle.physical_overlay must be PhysicalExecutionOverlay or None"
            )
        if (
            self.compiled_constraints is not None
            and type(self.compiled_constraints) is not CompiledScheduleConstraints
        ):
            raise TypeError(
                "AnalysisPlanBundle.compiled_constraints must be CompiledScheduleConstraints or None"
            )
        if (
            self.resolved_schedule is not None
            and type(self.resolved_schedule) is not ResolvedScheduleGraph
        ):
            raise TypeError(
                "AnalysisPlanBundle.resolved_schedule must be ResolvedScheduleGraph or None"
            )
        if (
            self.realized_trace is not None
            and type(self.realized_trace) is not RealizedExecutionTrace
        ):
            raise TypeError(
                "AnalysisPlanBundle.realized_trace must be RealizedExecutionTrace or None"
            )
        semantic = replace(self.semantic, diagnostics=())
        hints = replace(self.accepted_hints, diagnostics=())
        physical = (
            None
            if self.physical_overlay is None
            else replace(self.physical_overlay, diagnostics=())
        )
        resolved = (
            None
            if self.resolved_schedule is None
            else replace(self.resolved_schedule, diagnostics=())
        )
        object.__setattr__(
            self,
            "facts_digest",
            content_digest(
                to_jsonable(
                    {
                        "semantic": semantic,
                        "derived_evidence": self.derived_evidence,
                        "candidate_actions": self.candidate_actions,
                        "phase_grouping_evidence": self.phase_grouping_evidence,
                        "unresolved_semantic_fact_ids": self.unresolved_semantic_fact_ids,
                        "accepted_hints": hints,
                        "physical_overlay": physical,
                        "compiled_constraints": self.compiled_constraints,
                        "resolved_schedule": resolved,
                        "realized_trace": self.realized_trace,
                    }
                )
            ),
        )


@dataclass(frozen=True)
class PostconditionReport:
    valid: bool
    diagnostics: tuple[Diagnostic, ...]
    effective_coverage_state: CoverageState


def _error(code: str, message: str, **details: Any) -> Diagnostic:
    return Diagnostic(
        code,
        "error",
        message,
        details=details,
        stage="schema_validation",
        boundary="adapter.vnext.postcondition",
    )


def _duplicate_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    counts = Counter(values)
    return tuple(sorted(value for value, count in counts.items() if count > 1))


def _derived_payload_fact_ids(payload: DerivedEvidencePayload) -> frozenset[str]:
    """Return only semantic facts explicitly named by a typed payload."""

    result: set[str] = set()
    if type(payload) is LogicalMultiplicityEvidence:
        result.update((*payload.operation_ids, *payload.axis_ids))
    elif type(payload) is AccessCanonicalizationEvidence:
        result.update(
            (
                payload.access_id,
                payload.canonical_buffer_id,
                *payload.canonical_index_expr_ids,
            )
        )
    elif type(payload) is ContractionDomainEvidence:
        result.update(
            (
                payload.operation_id,
                *payload.operand_access_ids,
                *payload.result_access_ids,
                *payload.batch_axis_ids,
                *payload.free_axis_ids,
                *payload.reduction_axis_ids,
            )
        )
    elif type(payload) is ActorIntentEvidence:
        result.update((payload.region_id, payload.control_id, payload.mode_expr_id))
    elif type(payload) is MmaLoweringPolicyEvidence:
        result.update((payload.operation_id, *payload.thread_axis_ids))
    elif type(payload) is DependencyDerivationEvidence:
        result.update((*payload.source_fact_ids, *payload.target_fact_ids))
    elif type(payload) is CompletionDerivationEvidence:
        result.update(payload.target_fact_ids)
    elif type(payload) is StateDerivationEvidence:
        result.update((*payload.state_access_ids, *payload.semantic_loop_ids))
    return frozenset(result)


def _invalid_identity_paths(value: Any, path: str) -> tuple[str, ...]:
    """Find empty or whitespace-padded identities throughout a public contract."""

    invalid: list[str] = []
    if not is_dataclass(value):
        return ()
    for item in fields(value):
        child = getattr(value, item.name)
        child_path = f"{path}.{item.name}"
        identity_field = item.name == "id" or item.name.endswith(("_id", "_ids"))
        if identity_field:
            candidates = child if isinstance(child, tuple) else (child,)
            for index, candidate in enumerate(candidates):
                if candidate is None:
                    continue
                if type(candidate) is str and (
                    not candidate or candidate != candidate.strip()
                ):
                    suffix = f"[{index}]" if isinstance(child, tuple) else ""
                    invalid.append(f"{child_path}{suffix}")
        if is_dataclass(child):
            invalid.extend(_invalid_identity_paths(child, child_path))
        elif isinstance(child, tuple):
            for index, entry in enumerate(child):
                if is_dataclass(entry):
                    invalid.extend(
                        _invalid_identity_paths(entry, f"{child_path}[{index}]")
                    )
    return tuple(invalid)


def validate_kernel_plan_purity(tree: KernelPlan) -> PostconditionReport:
    """Require observed semantic facts to retain source evidence only."""

    diagnostics: list[Diagnostic] = []
    if invalid_paths := _invalid_identity_paths(tree, "semantic"):
        diagnostics.append(
            _error(
                "VNEXT_INVALID_IDENTITY",
                "contract identities must be non-empty and whitespace-normalized",
                field_paths=invalid_paths,
            )
        )
    if tree.schema_version != VNEXT_SCHEMA_VERSION:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_SCHEMA_MISMATCH",
                "semantic tree schema version is not the frozen vNext schema",
                actual=tree.schema_version,
                expected=VNEXT_SCHEMA_VERSION,
            )
        )
    ids = tuple(fact.id for fact in tree.all_facts())
    if duplicates := _duplicate_ids(ids):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_FACT_ID",
                "semantic fact ids are not unique",
                ids=duplicates,
            )
        )
    stable_ids = tuple(fact.stable_id for fact in tree.all_facts())
    if duplicates := _duplicate_ids(stable_ids):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_STABLE_ID",
                "semantic stable ids are not unique",
                ids=duplicates,
            )
        )
    for fact in tree.all_facts():
        if fact.source.kind != "semantic_tir":
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_FACT_IN_SEMANTIC_TREE",
                    "semantic tree contains non-observed evidence",
                    fact_id=fact.id,
                    source_kind=fact.source.kind,
                )
            )
        if not fact.occurrence_ids or not fact.source.source_ref:
            diagnostics.append(
                _error(
                    "VNEXT_UNSOURCED_SEMANTIC_FACT",
                    "semantic TIR fact has no census occurrence",
                    fact_id=fact.id,
                )
            )
        if duplicates := _duplicate_ids(fact.occurrence_ids):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_FACT_OCCURRENCE",
                    "semantic fact occurrence ids must be unique",
                    fact_id=fact.id,
                    occurrence_ids=duplicates,
                )
            )
    if tree.launch is None:
        diagnostics.append(
            _error("VNEXT_MISSING_LAUNCH_FACT", "semantic tree requires launch intent")
        )
    if duplicates := _duplicate_ids(tree.census_occurrence_ids):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_CENSUS_OCCURRENCE",
                "census occurrence ids are not unique",
                occurrence_ids=duplicates,
            )
        )
    dispositions = tuple(item.occurrence_id for item in tree.dispositions)
    if duplicates := _duplicate_ids(dispositions):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_OCCURRENCE_DISPOSITION",
                "a census occurrence has more than one disposition",
                occurrence_ids=duplicates,
            )
        )
    for disposition in tree.dispositions:
        if duplicates := _duplicate_ids(disposition.fact_ids):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_DISPOSITION_FACT",
                    "one disposition cannot repeat a fact id",
                    occurrence_id=disposition.occurrence_id,
                    fact_ids=duplicates,
                )
            )
    census_ids = set(tree.census_occurrence_ids)
    disposition_ids = set(dispositions)
    if missing := tuple(sorted(census_ids - disposition_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNCLASSIFIED_CENSUS_OCCURRENCE",
                "census occurrences have no disposition",
                occurrence_ids=missing,
            )
        )
    if extra := tuple(sorted(disposition_ids - census_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_DISPOSITION_OCCURRENCE",
                "dispositions reference occurrences outside the census",
                occurrence_ids=extra,
            )
        )
    fact_ids = {fact.id for fact in tree.all_facts()}
    disposition_fact_ids = {
        fact_id for disposition in tree.dispositions for fact_id in disposition.fact_ids
    }
    if unknown := tuple(sorted(disposition_fact_ids - fact_ids)):
        diagnostics.append(
            _error(
                "VNEXT_DISPOSITION_UNKNOWN_FACT",
                "occurrence disposition references unknown facts",
                fact_ids=unknown,
            )
        )
    if unaccounted := tuple(sorted(fact_ids - disposition_fact_ids)):
        diagnostics.append(
            _error(
                "VNEXT_FACT_WITHOUT_DISPOSITION",
                "semantic facts are not owned by any occurrence disposition",
                fact_ids=unaccounted,
            )
        )
    for fact in tree.all_facts():
        if unknown := tuple(sorted(set(fact.occurrence_ids) - census_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_FACT_UNKNOWN_OCCURRENCE",
                    "semantic fact references occurrences outside the census",
                    fact_id=fact.id,
                    occurrence_ids=unknown,
                )
            )
        owner_occurrences = {
            disposition.occurrence_id
            for disposition in tree.dispositions
            if fact.id in disposition.fact_ids
        }
        if owner_occurrences != set(fact.occurrence_ids):
            diagnostics.append(
                _error(
                    "VNEXT_FACT_DISPOSITION_MISMATCH",
                    "fact occurrence_ids and disposition ownership disagree",
                    fact_id=fact.id,
                    fact_occurrence_ids=tuple(sorted(fact.occurrence_ids)),
                    disposition_occurrence_ids=tuple(sorted(owner_occurrences)),
                )
            )
    facts_by_id = {fact.id: fact for fact in tree.all_facts()}
    calls_by_id = {item.id: item for item in tree.calls}
    for disposition in tree.dispositions:
        owned = tuple(
            facts_by_id[fact_id]
            for fact_id in disposition.fact_ids
            if fact_id in facts_by_id
        )
        expected_type: type[Any] | tuple[type[Any], ...] | None = None
        if disposition.state == "decoded_operation":
            expected_type = (SemanticOperationFact, PrimitiveCallOccurrence)
        elif disposition.state == "decoded_control":
            expected_type = ControlFact
        elif disposition.state == "decoded_region_metadata":
            expected_type = (
                SemanticRegionFact,
                SemanticBufferFact,
                SemanticLaunchFact,
                SemanticAxisFact,
                SemanticAnnotationFact,
                SemanticLoopFact,
                SemanticStateCarryFact,
                ExplicitDependencyFact,
            )
        elif disposition.state == "opaque_executable":
            if not any(
                (isinstance(fact, SemanticOperationFact) and fact.kind == "opaque")
                or (
                    isinstance(fact, PrimitiveCallOccurrence)
                    and fact.resolution == "opaque"
                )
                or (isinstance(fact, ControlFact) and fact.kind == "unknown_control")
                or (isinstance(fact, SemanticRegionFact) and fact.kind == "unknown")
                for fact in owned
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_OPAQUE_DISPOSITION_WITHOUT_OPAQUE_FACT",
                        "opaque executable disposition must retain an opaque fact",
                        occurrence_id=disposition.occurrence_id,
                    )
                )
        elif disposition.state == "explicitly_non_executable" and owned:
            diagnostics.append(
                _error(
                    "VNEXT_NON_EXECUTABLE_WITH_FACTS",
                    "explicitly non-executable occurrence cannot own semantic facts",
                    occurrence_id=disposition.occurrence_id,
                )
            )
        if expected_type is not None and not any(
            isinstance(fact, expected_type) for fact in owned
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DISPOSITION_STATE_MISMATCH",
                    "occurrence disposition does not own the required fact type",
                    occurrence_id=disposition.occurrence_id,
                    state=disposition.state,
                )
            )
        if disposition.state == "decoded_operation" and any(
            isinstance(fact, SemanticOperationFact) and fact.kind == "opaque"
            for fact in owned
        ):
            diagnostics.append(
                _error(
                    "VNEXT_OPAQUE_OPERATION_DISPOSITION_MISMATCH",
                    "opaque operation must use opaque_executable disposition",
                    occurrence_id=disposition.occurrence_id,
                )
            )
    if tree.coverage_state == "complete" and (
        any(item.state == "opaque_executable" for item in tree.dispositions)
        or any(item.kind == "opaque" for item in tree.operations)
        or any(item.expression_class == "unknown" for item in tree.expressions)
        or any(item.kind == "unknown_control" for item in tree.controls)
        or any(item.kind == "unknown" for item in tree.regions)
        or any(item.kind == "unknown" for item in tree.axes)
        or any(
            item.role == "unknown" or item.scope == "unknown" for item in tree.buffers
        )
        or any(item.access_kind == "unknown" for item in tree.accesses)
        or any(item.requested_transport == "unknown" for item in tree.accesses)
        or any(item.mapping == "unknown" for item in tree.domains)
        or any(item.layout_kind == "unknown" for item in tree.layouts)
        or any(item.loop_kind == "unknown" for item in tree.loops)
        or any(item.side_effect_status == "unknown" for item in tree.operations)
        or any(item.resolution == "opaque" for item in tree.calls)
    ):
        diagnostics.append(
            _error(
                "VNEXT_FALSE_COMPLETE_SEMANTIC_COVERAGE",
                "semantic coverage cannot be complete while executable facts are opaque",
            )
        )
    diagnostics.extend(_validate_semantic_references(tree))
    for operation in tree.operations:
        if operation.call_occurrence_id is None:
            continue
        call = calls_by_id.get(operation.call_occurrence_id)
        if call is None or operation.primitive_payload is None:
            continue
        payload = operation.primitive_payload
        payload_expr_ids = tuple(
            expression_id
            for argument in payload.arguments
            for expression_id in argument.value_expr_ids
        )
        payload_fact_ids = tuple(
            fact_id
            for argument in payload.arguments
            for fact_id in argument.semantic_fact_ids
        )
        mismatches: list[str] = []
        if operation.call_identity != call.operator_identity:
            mismatches.append("operation.call_identity")
        if payload.call_identity != call.operator_identity:
            mismatches.append("payload.call_identity")
        if payload_expr_ids != call.argument_expr_ids:
            mismatches.append("argument_expr_ids")
        if payload_fact_ids != call.argument_fact_ids:
            mismatches.append("argument_fact_ids")
        if payload.result_expr_ids != call.result_expr_ids:
            mismatches.append("result_expr_ids")
        if call.callee_identity != call.operator_identity:
            callee_arguments = tuple(
                argument.literal
                for argument in payload.arguments
                if argument.role == "callee_symbol"
            )
            if callee_arguments != (call.callee_identity,):
                mismatches.append("callee_identity")
        if mismatches:
            diagnostics.append(
                _error(
                    "VNEXT_CALL_PAYLOAD_CONSERVATION_MISMATCH",
                    "operation payload and authoritative call occurrence disagree",
                    operation_id=operation.id,
                    call_occurrence_id=call.id,
                    mismatches=tuple(mismatches),
                )
            )
    for control in tree.controls:
        if control.kind == "conditional_branch" and (
            control.condition_expr_id is None or control.true_region_id is None
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_CONDITIONAL_BRANCH",
                    "conditional branch requires condition and true region references",
                    control_id=control.id,
                )
            )
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        tree.coverage_state if not diagnostics else "failed",
    )


def _validate_semantic_references(tree: KernelPlan) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    facts = {fact.id for fact in tree.all_facts()}
    axes = {fact.id for fact in tree.axes}
    buffers = {fact.id for fact in tree.buffers}
    expressions = {fact.id for fact in tree.expressions}
    calls = {fact.id for fact in tree.calls}
    accesses = {fact.id for fact in tree.accesses}
    domains = {fact.id for fact in tree.domains}
    controls = {fact.id for fact in tree.controls}
    regions = {fact.id for fact in tree.regions}
    loops = {fact.id for fact in tree.loops}
    carries = {fact.id for fact in tree.carries}
    access_by_id = {fact.id: fact for fact in tree.accesses}
    expression_by_id = {fact.id: fact for fact in tree.expressions}
    region_by_id = {fact.id: fact for fact in tree.regions}

    def check(owner: str, label: str, values: tuple[str, ...], known: set[str]) -> None:
        if unknown := tuple(sorted(set(values) - known)):
            diagnostics.append(
                _error(
                    "VNEXT_DANGLING_SEMANTIC_REFERENCE",
                    f"{label} references unknown semantic facts",
                    owner_id=owner,
                    reference_kind=label,
                    fact_ids=unknown,
                )
            )

    for axis in tree.axes:
        check(
            axis.id,
            "parent_axis",
            (() if axis.parent_axis_id is None else (axis.parent_axis_id,)),
            axes,
        )
    for expression in tree.expressions:
        check(expression.id, "expression_operand", expression.operand_ids, expressions)
        if expression.definition_id is not None:
            definitions = {item.id: item for item in tree.variable_definitions}
            check(
                expression.id,
                "variable_definition",
                (expression.definition_id,),
                set(definitions),
            )
            definition = definitions.get(expression.definition_id)
            if definition is not None and (
                expression.expression_class != "reference"
                or expression.operand_ids != (definition.value_expr_id,)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_VARIABLE_REFERENCE_MISMATCH",
                        "definition reference and operand link disagree",
                        expression_id=expression.id,
                    )
                )
        check(
            expression.id,
            "expression_access_leaf",
            (() if expression.access_leaf_id is None else (expression.access_leaf_id,)),
            accesses,
        )
        if expression.access_leaf_id in access_by_id and access_by_id[
            expression.access_leaf_id
        ].access_kind not in {"read", "read_write", "atomic"}:
            diagnostics.append(
                _error(
                    "VNEXT_EXPRESSION_ACCESS_LEAF_NOT_READABLE",
                    "expression load leaf must reference a readable access",
                    expression_id=expression.id,
                    access_id=expression.access_leaf_id,
                )
            )
        if expression.expression_class == "load" and expression.access_leaf_id is None:
            diagnostics.append(
                _error(
                    "VNEXT_BUFFER_LOAD_WITHOUT_ACCESS_LEAF",
                    "buffer-load expression requires a typed readable access leaf",
                    expression_id=expression.id,
                )
            )
    for definition in tree.variable_definitions:
        check(
            definition.id, "definition_value", (definition.value_expr_id,), expressions
        )
        check(
            definition.id,
            "definition_operation",
            (definition.owner_operation_id,),
            {op.id for op in tree.operations},
        )
        check(definition.id, "definition_region", (definition.region_id,), regions)
        if definition.domain_id is not None:
            check(definition.id, "definition_domain", (definition.domain_id,), domains)
        owner = next(
            (op for op in tree.operations if op.id == definition.owner_operation_id),
            None,
        )
        if owner is not None and (
            definition.value_expr_id not in owner.value_root_ids
            or definition.region_id != owner.region_id
            or definition.domain_id != owner.domain_id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DEFINITION_OWNER_MISMATCH",
                    "definition value and execution domain must belong to its owner operation",
                    definition_id=definition.id,
                )
            )
    for call in tree.calls:
        check(call.id, "call_argument_expr", call.argument_expr_ids, expressions)
        check(
            call.id,
            "call_argument_fact",
            call.argument_fact_ids,
            facts - {call.id},
        )
        check(call.id, "call_result_expr", call.result_expr_ids, expressions)
    for access in tree.accesses:
        check(access.id, "buffer", (access.buffer_id,), buffers)
        check(access.id, "access_index", access.index_root_ids, expressions)
        check(access.id, "access_enclosing_axis", access.enclosing_axis_ids, axes)
        check(
            access.id,
            "access_value",
            (() if access.value_root_id is None else (access.value_root_id,)),
            expressions,
        )
        check(
            access.id,
            "access_predicate",
            (() if access.predicate_expr_id is None else (access.predicate_expr_id,)),
            expressions,
        )
        invalid_indices = tuple(
            expression_id
            for expression_id in access.index_root_ids
            if expression_id in expression_by_id
            and expression_by_id[expression_id].root_kind != "address"
        )
        if invalid_indices:
            diagnostics.append(
                _error(
                    "VNEXT_ACCESS_INDEX_NOT_ADDRESS_ROOT",
                    "buffer access indices must reference address-root expressions",
                    access_id=access.id,
                    expression_ids=invalid_indices,
                )
            )
        if (
            access.value_root_id in expression_by_id
            and expression_by_id[access.value_root_id].root_kind != "value"
        ):
            diagnostics.append(
                _error(
                    "VNEXT_ACCESS_VALUE_NOT_VALUE_ROOT",
                    "buffer access value must reference a value-root expression",
                    access_id=access.id,
                )
            )
        if (
            access.predicate_expr_id in expression_by_id
            and expression_by_id[access.predicate_expr_id].root_kind != "predicate"
        ):
            diagnostics.append(
                _error(
                    "VNEXT_ACCESS_PREDICATE_NOT_PREDICATE_ROOT",
                    "buffer access predicate must reference a predicate-root expression",
                    access_id=access.id,
                )
            )
    expression_edges = {
        expression.id: (
            *expression.operand_ids,
            *(
                access_by_id[expression.access_leaf_id].index_root_ids
                if expression.access_leaf_id in access_by_id
                else ()
            ),
        )
        for expression in tree.expressions
    }
    visiting: set[str] = set()
    visited: set[str] = set()

    def expression_has_cycle(expression_id: str) -> bool:
        if expression_id in visiting:
            return True
        if expression_id in visited:
            return False
        visiting.add(expression_id)
        cyclic = any(
            child in expression_edges and expression_has_cycle(child)
            for child in expression_edges.get(expression_id, ())
        )
        visiting.remove(expression_id)
        visited.add(expression_id)
        return cyclic

    cyclic_expression_ids = tuple(
        expression_id
        for expression_id in expression_edges
        if expression_has_cycle(expression_id)
    )
    if cyclic_expression_ids:
        diagnostics.append(
            _error(
                "VNEXT_EXPRESSION_GRAPH_CYCLE",
                "semantic value/address expression graph must be acyclic",
                expression_ids=cyclic_expression_ids,
            )
        )
    for domain in tree.domains:
        check(domain.id, "domain_axis", domain.axis_ids, axes)
        check(domain.id, "domain_mapping_expr", domain.mapping_expr_ids, expressions)
        check(domain.id, "domain_fact_ref", domain.fact_refs, expressions | accesses)
    for layout in tree.layouts:
        check(layout.id, "layout_domain", (layout.logical_domain_id,), domains)
        check(layout.id, "layout_mapping_expr", layout.mapping_expr_ids, expressions)
        check(layout.id, "layout_fact_ref", layout.fact_refs, expressions | accesses)
    for annotation in tree.annotations:
        check(
            annotation.id,
            "annotation_target",
            annotation.target_fact_ids,
            facts - {annotation.id},
        )
        check(
            annotation.id,
            "annotation_value",
            annotation.value_expr_ids,
            expressions,
        )
    for operation in tree.operations:
        check(operation.id, "operation_region", (operation.region_id,), regions)
        check(
            operation.id,
            "operation_domain",
            (() if operation.domain_id is None else (operation.domain_id,)),
            domains,
        )
        check(operation.id, "operation_value", operation.value_root_ids, expressions)
        check(operation.id, "operation_access", operation.access_ids, accesses)
        check(operation.id, "operation_control", operation.control_ids, controls)
        check(
            operation.id,
            "operation_call_occurrence",
            (
                ()
                if operation.call_occurrence_id is None
                else (operation.call_occurrence_id,)
            ),
            calls,
        )
        payload = operation.primitive_payload
        if payload is not None:
            if not payload.schema_id or not payload.call_identity:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_PRIMITIVE_PAYLOAD",
                        "typed primitive payload requires schema and call identity",
                        operation_id=operation.id,
                    )
                )
            for argument in payload.arguments:
                check(
                    operation.id,
                    f"primitive_argument_value:{argument.name}",
                    argument.value_expr_ids,
                    expressions,
                )
                check(
                    operation.id,
                    f"primitive_argument_fact:{argument.name}",
                    argument.semantic_fact_ids,
                    facts,
                )
            check(
                operation.id,
                "primitive_result_expr",
                payload.result_expr_ids,
                expressions,
            )
    for control in tree.controls:
        check(control.id, "control_region", (control.region_id,), regions)
        check(control.id, "control_token", control.token_expr_ids, expressions)
        check(
            control.id,
            "control_domain",
            (
                ()
                if control.participant_domain_id is None
                else (control.participant_domain_id,)
            ),
            domains,
        )
        check(control.id, "paired_control", control.paired_control_ids, controls)
        check(
            control.id,
            "control_condition",
            (() if control.condition_expr_id is None else (control.condition_expr_id,)),
            expressions,
        )
        check(
            control.id,
            "branch_region",
            tuple(
                item
                for item in (control.true_region_id, control.false_region_id)
                if item is not None
            ),
            regions,
        )
        check(
            control.id,
            "control_loop_region",
            (() if control.loop_region_id is None else (control.loop_region_id,)),
            regions,
        )
        check(
            control.id,
            "work_assignment_expr",
            (
                ()
                if control.work_assignment_expr_id is None
                else (control.work_assignment_expr_id,)
            ),
            expressions,
        )
        if (
            control.condition_expr_id in expression_by_id
            and expression_by_id[control.condition_expr_id].root_kind != "predicate"
        ):
            diagnostics.append(
                _error(
                    "VNEXT_CONTROL_CONDITION_NOT_PREDICATE",
                    "control condition must reference a predicate expression",
                    control_id=control.id,
                )
            )
        if control.kind == "conditional_branch" and control.region_id in region_by_id:
            if region_by_id[control.region_id].kind != "branch":
                diagnostics.append(
                    _error(
                        "VNEXT_CONDITIONAL_OWNER_NOT_BRANCH",
                        "conditional control must be owned by a branch region",
                        control_id=control.id,
                        region_id=control.region_id,
                    )
                )
            branch_children = set(region_by_id[control.region_id].child_ids)
            required_children = {
                item
                for item in (control.true_region_id, control.false_region_id)
                if item is not None
            }
            if not required_children <= branch_children:
                diagnostics.append(
                    _error(
                        "VNEXT_BRANCH_REGION_STRUCTURE_MISMATCH",
                        "conditional branch targets must be children of its owning region",
                        control_id=control.id,
                    )
                )
            if (
                control.true_region_id is not None
                and control.true_region_id == control.false_region_id
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_BRANCH_TARGETS_NOT_DISTINCT",
                        "conditional true and false regions must be distinct",
                        control_id=control.id,
                    )
                )
        if control.kind == "persistent_break" and (
            control.condition_expr_id is None or control.loop_region_id is None
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_PERSISTENT_BREAK",
                    "persistent break requires condition and target loop region",
                    control_id=control.id,
                )
            )
        elif control.kind == "persistent_break" and control.loop_region_id not in {
            loop.region_id for loop in tree.loops
        }:
            diagnostics.append(
                _error(
                    "VNEXT_BREAK_TARGET_NOT_LOOP",
                    "persistent break target must own a semantic loop fact",
                    control_id=control.id,
                    region_id=control.loop_region_id,
                )
            )
    for region in tree.regions:
        check(
            region.id,
            "region_parent",
            (() if region.parent_id is None else (region.parent_id,)),
            regions,
        )
        check(region.id, "region_child", region.child_ids, regions)
        check(
            region.id,
            "region_loop_axis",
            (() if region.loop_axis_id is None else (region.loop_axis_id,)),
            axes,
        )
        check(
            region.id,
            "region_predicate",
            (() if region.predicate_expr_id is None else (region.predicate_expr_id,)),
            expressions,
        )
        check(
            region.id,
            "region_operation",
            (() if region.operation_id is None else (region.operation_id,)),
            {item.id for item in tree.operations},
        )
        check(
            region.id,
            "region_control",
            (() if region.control_id is None else (region.control_id,)),
            controls,
        )
    loop_region_counts = Counter(loop.region_id for loop in tree.loops)
    invalid_loop_region_owners = tuple(
        sorted(
            region.id
            for region in tree.regions
            if (
                loop_region_counts[region.id] > 1
                or (
                    tree.coverage_state == "complete"
                    and region.kind in {"loop", "pipelined_loop", "persistent_loop"}
                    and loop_region_counts[region.id] != 1
                )
            )
        )
    )
    if invalid_loop_region_owners:
        diagnostics.append(
            _error(
                "VNEXT_LOOP_REGION_OWNERSHIP",
                "each complete semantic loop region must own exactly one loop fact",
                region_ids=invalid_loop_region_owners,
                owner_counts=tuple(
                    (item, loop_region_counts[item])
                    for item in invalid_loop_region_owners
                ),
            )
        )
    for loop in tree.loops:
        check(loop.id, "loop_region", (loop.region_id,), regions)
        check(
            loop.id,
            "loop_axis",
            (() if loop.axis_id is None else (loop.axis_id,)),
            axes,
        )
        check(
            loop.id,
            "loop_trip_count_expr",
            (() if loop.trip_count_expr_id is None else (loop.trip_count_expr_id,)),
            expressions,
        )
        check(
            loop.id,
            "loop_work_assignment",
            (
                ()
                if loop.work_assignment_expr_id is None
                else (loop.work_assignment_expr_id,)
            ),
            expressions,
        )
        check(loop.id, "loop_exit_control", loop.exit_control_ids, controls)
        check(loop.id, "loop_carry", loop.carry_ids, carries)
        owner_region = region_by_id.get(loop.region_id)
        if owner_region is not None and owner_region.kind not in {
            "loop",
            "pipelined_loop",
            "persistent_loop",
        }:
            diagnostics.append(
                _error(
                    "VNEXT_LOOP_OWNED_BY_NON_LOOP_REGION",
                    "semantic loop must be owned by a typed loop region",
                    loop_id=loop.id,
                    region_id=loop.region_id,
                    region_kind=owner_region.kind,
                )
            )
        expected_region_kind = {
            "finite": "loop",
            "pipelined": "pipelined_loop",
            "persistent": "persistent_loop",
        }.get(loop.loop_kind)
        if (
            owner_region is not None
            and expected_region_kind is not None
            and owner_region.kind != expected_region_kind
        ):
            diagnostics.append(
                _error(
                    "VNEXT_LOOP_KIND_REGION_MISMATCH",
                    "semantic loop kind must match its owning typed loop region",
                    loop_id=loop.id,
                    loop_kind=loop.loop_kind,
                    region_id=loop.region_id,
                    expected_region_kind=expected_region_kind,
                    actual_region_kind=owner_region.kind,
                )
            )
        if loop.loop_kind not in {"pipelined", "persistent"} and (
            loop.pipeline_stages is not None
        ):
            diagnostics.append(
                _error(
                    "VNEXT_NONPIPELINED_LOOP_STAGES",
                    "only pipelined or persistent loops may declare pipeline stages",
                    loop_id=loop.id,
                    loop_kind=loop.loop_kind,
                    pipeline_stages=loop.pipeline_stages,
                )
            )
        if (
            owner_region is not None
            and loop.axis_id is not None
            and owner_region.loop_axis_id != loop.axis_id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_LOOP_AXIS_REGION_MISMATCH",
                    "semantic loop axis must match its owning loop region",
                    loop_id=loop.id,
                    region_id=loop.region_id,
                )
            )
        trip_expression = expression_by_id.get(loop.trip_count_expr_id or "")
        if trip_expression is not None and not (
            trip_expression.root_kind == "value"
            and trip_expression.dtype.lower().startswith(("int", "uint"))
            and (
                trip_expression.expression_class != "literal"
                or type(trip_expression.literal) is int
            )
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_LOOP_TRIP_COUNT_EXPRESSION",
                    "dynamic loop trip count must be an integer value expression",
                    loop_id=loop.id,
                    expression_id=trip_expression.id,
                )
            )
        if (
            trip_expression is not None
            and trip_expression.expression_class == "literal"
            and type(trip_expression.literal) is int
        ):
            diagnostics.append(
                _error(
                    "VNEXT_NONCANONICAL_LITERAL_LOOP_TRIP_COUNT",
                    "statically known integer loop counts must use trip_count, not trip_count_expr_id",
                    loop_id=loop.id,
                    expression_id=trip_expression.id,
                    literal=trip_expression.literal,
                )
            )
        if loop.persistent and not loop.exit_control_ids:
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_PERSISTENT_LOOP",
                    "persistent loop requires an explicit exit control",
                    loop_id=loop.id,
                )
            )
        if loop.persistent:
            controls_by_id = {item.id: item for item in tree.controls}
            invalid_exit = tuple(
                control_id
                for control_id in loop.exit_control_ids
                if control_id not in controls_by_id
                or controls_by_id[control_id].kind != "persistent_break"
                or controls_by_id[control_id].loop_region_id != loop.region_id
            )
            if invalid_exit:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_PERSISTENT_EXIT",
                        "persistent loop exits must be breaks targeting that loop",
                        loop_id=loop.id,
                        control_ids=invalid_exit,
                    )
                )
    for carry in tree.carries:
        check(carry.id, "carry_loop", (carry.loop_id,), loops)
        check(carry.id, "carry_access", carry.state_access_ids, accesses)
        check(carry.id, "carry_buffer", (carry.state_buffer_id,), buffers)
        check(
            carry.id,
            "carry_source_write",
            carry.source_write_access_ids,
            accesses,
        )
        check(
            carry.id,
            "carry_target_read",
            carry.target_read_access_ids,
            accesses,
        )
        check(
            carry.id,
            "carry_control",
            tuple(
                item
                for item in (carry.source_control_id, carry.target_control_id)
                if item is not None
            ),
            controls,
        )
        if carry.iteration_distance <= 0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_DISTANCE",
                    "semantic carry iteration distance must be positive",
                    carry_id=carry.id,
                )
            )
        buffer_by_id = {item.id: item for item in tree.buffers}
        carry_accesses = tuple(
            access_by_id[item]
            for item in carry.state_access_ids
            if item in access_by_id
        )
        if (
            carry.state_buffer_id not in buffer_by_id
            or buffer_by_id[carry.state_buffer_id].scope
            not in {"scalar_state", "fragment"}
            or any(item.buffer_id != carry.state_buffer_id for item in carry_accesses)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_STATE_BUFFER",
                    "semantic carry endpoints must reference one local state buffer",
                    carry_id=carry.id,
                )
            )
        invalid_source = tuple(
            item
            for item in carry.source_write_access_ids
            if item in access_by_id
            and access_by_id[item].access_kind not in {"write", "read_write", "atomic"}
        )
        invalid_target = tuple(
            item
            for item in carry.target_read_access_ids
            if item in access_by_id
            and access_by_id[item].access_kind not in {"read", "read_write", "atomic"}
        )
        if invalid_source or invalid_target:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_ENDPOINT_MODE",
                    "semantic carry requires source writes and target reads",
                    carry_id=carry.id,
                    invalid_source_access_ids=invalid_source,
                    invalid_target_access_ids=invalid_target,
                )
            )
        loop_by_id = {item.id: item for item in tree.loops}
        operation_region_by_access = {
            access_id: operation.region_id
            for operation in tree.operations
            for access_id in operation.access_ids
        }

        def region_is_within(region_id: str, ancestor_id: str) -> bool:
            current: str | None = region_id
            while current is not None:
                if current == ancestor_id:
                    return True
                current = region_by_id[current].parent_id
            return False

        semantic_loop = loop_by_id.get(carry.loop_id)
        if semantic_loop is not None and any(
            access_id not in operation_region_by_access
            or not region_is_within(
                operation_region_by_access[access_id], semantic_loop.region_id
            )
            for access_id in carry.state_access_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_CARRY_ENDPOINT_OUTSIDE_LOOP",
                    "semantic carry endpoints must be owned inside the referenced loop",
                    carry_id=carry.id,
                )
            )
    for dependency in tree.explicit_dependencies:
        check(
            dependency.id,
            "dependency_endpoint",
            (dependency.source_fact_id, dependency.target_fact_id),
            facts,
        )
        check(
            dependency.id,
            "dependency_token",
            dependency.token_expr_ids,
            expressions,
        )
    return diagnostics


def validate_no_topology_duplication(
    tree: KernelPlan,
    resolved: ResolvedScheduleGraph | None,
) -> PostconditionReport:
    """Validate one rooted semantic tree and ID-only resolved references."""

    diagnostics: list[Diagnostic] = []
    regions = {item.id: item for item in tree.regions}
    if tree.root_region_id not in regions:
        diagnostics.append(
            _error("VNEXT_UNKNOWN_ROOT_REGION", "semantic root region is missing")
        )
    else:
        if regions[tree.root_region_id].parent_id is not None:
            diagnostics.append(
                _error(
                    "VNEXT_ROOT_REGION_HAS_PARENT",
                    "semantic root region cannot have a parent",
                    region_id=tree.root_region_id,
                )
            )
        seen: set[str] = set()
        active: set[str] = set()

        def visit(region_id: str) -> None:
            if region_id in active:
                diagnostics.append(
                    _error(
                        "VNEXT_REGION_CYCLE",
                        "semantic region tree contains a cycle",
                        region_id=region_id,
                    )
                )
                return
            if region_id in seen:
                diagnostics.append(
                    _error(
                        "VNEXT_REGION_MULTIPLE_PARENTS",
                        "semantic region is reachable more than once",
                        region_id=region_id,
                    )
                )
                return
            region = regions.get(region_id)
            if region is None:
                diagnostics.append(
                    _error(
                        "VNEXT_UNKNOWN_CHILD_REGION",
                        "semantic region references an unknown child",
                        region_id=region_id,
                    )
                )
                return
            seen.add(region_id)
            active.add(region_id)
            for child_id in region.child_ids:
                child = regions.get(child_id)
                if child is not None and child.parent_id != region_id:
                    diagnostics.append(
                        _error(
                            "VNEXT_REGION_PARENT_MISMATCH",
                            "child parent_id disagrees with parent child_ids",
                            region_id=child_id,
                        )
                    )
                visit(child_id)
            active.remove(region_id)

        visit(tree.root_region_id)
        unreachable = tuple(sorted(set(regions) - seen))
        if unreachable:
            diagnostics.append(
                _error(
                    "VNEXT_UNREACHABLE_REGION",
                    "semantic regions are outside the root tree",
                    region_ids=unreachable,
                )
            )
    if resolved is not None:
        known_regions = set(regions)
        referenced = {
            region_id
            for phase in resolved.phases
            for region_id in phase.semantic_region_ids
        }
        if unknown := tuple(sorted(referenced - known_regions)):
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_UNKNOWN_REGION",
                    "resolved phases reference unknown semantic regions",
                    region_ids=unknown,
                )
            )
        if resolved.semantic_root_region_id != tree.root_region_id:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_ROOT_MISMATCH",
                    "resolved graph must reference the semantic root",
                )
            )
        execution_regions = {item.id: item for item in resolved.execution_regions}
        if resolved.root_execution_region_id not in execution_regions:
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_RESOLVED_ROOT",
                    "resolved execution root region is missing",
                )
            )
        else:
            if (
                execution_regions[resolved.root_execution_region_id].parent_id
                is not None
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_ROOT_HAS_PARENT",
                        "resolved execution root cannot have a parent",
                        region_id=resolved.root_execution_region_id,
                    )
                )
            resolved_seen: set[str] = set()
            resolved_active: set[str] = set()

            def visit_resolved(region_id: str) -> None:
                if region_id in resolved_active:
                    diagnostics.append(
                        _error(
                            "VNEXT_RESOLVED_REGION_CYCLE",
                            "resolved execution region tree contains a cycle",
                            region_id=region_id,
                        )
                    )
                    return
                if region_id in resolved_seen:
                    diagnostics.append(
                        _error(
                            "VNEXT_RESOLVED_REGION_MULTIPLE_PARENTS",
                            "resolved execution region is reachable more than once",
                            region_id=region_id,
                        )
                    )
                    return
                region = execution_regions.get(region_id)
                if region is None:
                    diagnostics.append(
                        _error(
                            "VNEXT_UNKNOWN_RESOLVED_CHILD",
                            "resolved region references an unknown child",
                            region_id=region_id,
                        )
                    )
                    return
                resolved_seen.add(region_id)
                resolved_active.add(region_id)
                for child_id in region.child_ids:
                    child = execution_regions.get(child_id)
                    if child is not None and child.parent_id != region_id:
                        diagnostics.append(
                            _error(
                                "VNEXT_RESOLVED_PARENT_MISMATCH",
                                "resolved child parent_id disagrees with parent child_ids",
                                region_id=child_id,
                            )
                        )
                    visit_resolved(child_id)
                resolved_active.remove(region_id)

            visit_resolved(resolved.root_execution_region_id)
            if unreachable := tuple(sorted(set(execution_regions) - resolved_seen)):
                diagnostics.append(
                    _error(
                        "VNEXT_UNREACHABLE_RESOLVED_REGION",
                        "resolved regions are outside the execution root",
                        region_ids=unreachable,
                    )
                )
        phase_ids = {item.id for item in resolved.phases}
        annotation_ids = {item.id for item in resolved.periodic_annotations}
        if duplicates := _duplicate_ids(
            tuple(item.id for item in resolved.execution_regions)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_RESOLVED_REGION_ID",
                    "resolved execution region ids are not unique",
                    region_ids=duplicates,
                )
            )
        if duplicates := _duplicate_ids(
            tuple(item.id for item in resolved.periodic_annotations)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_PERIODIC_ANNOTATION_ID",
                    "periodic annotation ids are not unique",
                    annotation_ids=duplicates,
                )
            )
        region_phase_occurrences: list[str] = []
        for region in resolved.execution_regions:
            if unknown := tuple(
                sorted(set(region.semantic_region_ids) - known_regions)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_REGION_UNKNOWN_SEMANTIC_REF",
                        "resolved region references unknown semantic regions",
                        region_id=region.id,
                        semantic_region_ids=unknown,
                    )
                )
            if unknown := tuple(sorted(set(region.phase_ids) - phase_ids)):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_REGION_UNKNOWN_PHASE",
                        "resolved region references unknown phases",
                        region_id=region.id,
                        phase_ids=unknown,
                    )
                )
            region_phase_occurrences.extend(region.phase_ids)
            if (
                region.periodic_annotation_id is not None
                and region.periodic_annotation_id not in annotation_ids
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_REGION_UNKNOWN_PERIODIC_ANNOTATION",
                        "resolved region references an unknown periodic annotation",
                        region_id=region.id,
                    )
                )
        missing_region_phases = phase_ids - set(region_phase_occurrences)
        duplicate_region_phases = _duplicate_ids(tuple(region_phase_occurrences))
        if missing_region_phases or duplicate_region_phases:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_REGION_PHASE_COVERAGE",
                    "each resolved phase must belong to exactly one execution region",
                    missing=tuple(sorted(missing_region_phases)),
                    duplicates=duplicate_region_phases,
                )
            )
        loop_ids = {item.id for item in tree.loops}
        loops_by_id = {item.id: item for item in tree.loops}
        for annotation in resolved.periodic_annotations:
            if annotation.resolved_region_id not in execution_regions:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_UNKNOWN_RESOLVED_REGION",
                        "periodic annotation references an unknown resolved region",
                        annotation_id=annotation.id,
                    )
                )
            if unknown := tuple(sorted(set(annotation.semantic_loop_ids) - loop_ids)):
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_UNKNOWN_SEMANTIC_LOOP",
                        "periodic annotation references unknown semantic loops",
                        annotation_id=annotation.id,
                        loop_ids=unknown,
                    )
                )
            region = execution_regions.get(annotation.resolved_region_id)
            if region is not None and region.periodic_annotation_id != annotation.id:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_REGION_BACKREFERENCE_MISMATCH",
                        "periodic annotation and execution region must reference each other",
                        annotation_id=annotation.id,
                        region_id=annotation.resolved_region_id,
                    )
                )
            if (
                region is not None
                and region.kind
                not in {
                    "loop",
                    "periodic_loop",
                    "persistent_loop",
                }
                and not (
                    region.kind == "branch" and len(annotation.semantic_loop_ids) > 1
                )
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_ANNOTATION_ON_NON_LOOP",
                        "periodic annotation must target a resolved loop region",
                        annotation_id=annotation.id,
                        region_id=region.id,
                    )
                )
            semantic_loop_regions = {
                loops_by_id[loop_id].region_id
                for loop_id in annotation.semantic_loop_ids
                if loop_id in loops_by_id
            }
            retained_or_nested = (
                set() if region is None else set(region.semantic_region_ids)
            )
            if region is not None:
                for loop_region_id in semantic_loop_regions:
                    if any(
                        semantic_region_id
                        in semantic_region_ancestors(tree.regions, loop_region_id)
                        for semantic_region_id in region.semantic_region_ids
                    ):
                        retained_or_nested.add(loop_region_id)
            if region is not None and not semantic_loop_regions <= retained_or_nested:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_SEMANTIC_REGION_MISMATCH",
                        "periodic resolved region must retain its semantic loop regions",
                        annotation_id=annotation.id,
                    )
                )
    operation_owners = Counter(
        region.operation_id
        for region in tree.regions
        if region.operation_id is not None
    )
    control_owners = Counter(
        region.control_id for region in tree.regions if region.control_id is not None
    )
    for operation in tree.operations:
        if operation_owners[operation.id] != 1:
            diagnostics.append(
                _error(
                    "VNEXT_OPERATION_REGION_OWNERSHIP",
                    "semantic operation must have exactly one owning region",
                    operation_id=operation.id,
                    owner_count=operation_owners[operation.id],
                )
            )
        elif (
            operation.region_id not in regions
            or regions[operation.region_id].operation_id != operation.id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_OPERATION_REGION_MISMATCH",
                    "operation region_id disagrees with region ownership",
                    operation_id=operation.id,
                )
            )
    for control in tree.controls:
        if control_owners[control.id] != 1:
            diagnostics.append(
                _error(
                    "VNEXT_CONTROL_REGION_OWNERSHIP",
                    "semantic control must have exactly one owning region",
                    control_id=control.id,
                    owner_count=control_owners[control.id],
                )
            )
        elif (
            control.region_id not in regions
            or regions[control.region_id].control_id != control.id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_CONTROL_REGION_MISMATCH",
                    "control region_id disagrees with region ownership",
                    control_id=control.id,
                )
            )
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        (
            resolved.coverage_state
            if resolved is not None and not diagnostics
            else tree.coverage_state
            if not diagnostics
            else "failed"
        ),
    )


def validate_domain_layout_physical_separation(
    tree: KernelPlan,
    overlay: PhysicalExecutionOverlay | None,
) -> PostconditionReport:
    """Protect logical-domain -> layout -> physical-lane directionality."""

    diagnostics: list[Diagnostic] = []
    expressions = {item.id for item in tree.expressions}
    accesses = {item.id for item in tree.accesses}
    domains = {item.id for item in tree.domains}
    layouts = {item.id for item in tree.layouts}
    physical_ids = overlay.all_evidence_ids() if overlay is not None else frozenset()
    for domain in tree.domains:
        invalid = set(domain.fact_refs) - expressions - accesses
        if invalid:
            diagnostics.append(
                _error(
                    "VNEXT_DOMAIN_NON_SEMANTIC_REF",
                    "logical domain references facts outside value/access semantics",
                    domain_id=domain.id,
                    fact_ids=tuple(sorted(invalid)),
                )
            )
    for layout in tree.layouts:
        if layout.logical_domain_id not in domains:
            diagnostics.append(
                _error(
                    "VNEXT_LAYOUT_UNKNOWN_DOMAIN",
                    "layout mapping references an unknown logical domain",
                    layout_id=layout.id,
                )
            )
        leaked = set(layout.fact_refs) & set(physical_ids)
        if leaked:
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_REF_IN_LAYOUT",
                    "semantic layout references physical evidence",
                    layout_id=layout.id,
                    evidence_ids=tuple(sorted(leaked)),
                )
            )
    if overlay is not None:
        for lane in overlay.lane_mappings:
            if lane.layout_mapping_id not in layouts:
                diagnostics.append(
                    _error(
                        "VNEXT_LANE_UNKNOWN_LAYOUT",
                        "physical lane mapping references an unknown semantic layout",
                        lane_mapping_id=lane.id,
                    )
                )
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        (
            overlay.coverage_state
            if overlay is not None and not diagnostics
            else tree.coverage_state
            if not diagnostics
            else "failed"
        ),
    )


def _physical_source_descriptor(source: FactSource) -> tuple[str, str, str, str] | None:
    if (
        type(source.source_ref) is not str
        or not source.source_ref
        or type(source.extractor_id) is not str
        or not source.extractor_id
        or type(source.extractor_version) is not str
        or not source.extractor_version
    ):
        return None
    return (
        source.kind,
        source.source_ref,
        source.extractor_id,
        source.extractor_version,
    )


def _checkpoint_owner_descriptors(
    checkpoints: tuple[PhysicalCheckpoint, ...],
) -> tuple[tuple[str, tuple[str, str, str, str]], ...]:
    """Return only direct successful checkpoint owners.

    A checkpoint's nested metadata is audit context, never an owner grant.
    Composed evidence resolves each child against these direct descriptors.
    """

    owners: list[tuple[str, tuple[str, str, str, str]]] = []
    for checkpoint in checkpoints:
        direct = _physical_source_descriptor(checkpoint.source)
        if direct is not None:
            owners.append((checkpoint.id, direct))
    return tuple(owners)


def _canonical_composed_physical_source(source: FactSource) -> bool:
    if source.kind != "composed_physical":
        return True
    field_sources = source.details.get("field_sources")
    if not isinstance(field_sources, Mapping) or not field_sources:
        return False
    for field_name, child in field_sources.items():
        if (
            type(field_name) is not str
            or not field_name
            or field_name.strip() != field_name
        ):
            return False
        if not isinstance(child, Mapping):
            return False
        descriptor = (
            child.get("kind"),
            child.get("source_ref"),
            child.get("extractor_id"),
            child.get("extractor_version"),
        )
        if not all(
            type(value) is str and value and value.strip() == value
            for value in descriptor
        ):
            return False
    try:
        expected_ref = f"composed_physical:{content_digest(field_sources)}"
    except (TypeError, ValueError):
        return False
    return source.source_ref == expected_ref


def _physical_source_owner_ids(
    source: FactSource,
    checkpoints: tuple[PhysicalCheckpoint, ...],
) -> frozenset[str]:
    owners = _checkpoint_owner_descriptors(checkpoints)
    if not _canonical_composed_physical_source(source):
        return frozenset()
    direct = _physical_source_descriptor(source)
    direct_matches = {
        checkpoint_id
        for checkpoint_id, descriptor in owners
        if direct is not None and descriptor == direct
    }
    if direct_matches:
        return frozenset(direct_matches)
    if source.kind != "composed_physical":
        return frozenset()
    field_sources = source.details.get("field_sources")
    if not isinstance(field_sources, Mapping) or not field_sources:
        return frozenset()
    matched: set[str] = set()
    for child in field_sources.values():
        if not isinstance(child, Mapping):
            return frozenset()
        descriptor = (
            child.get("kind"),
            child.get("source_ref"),
            child.get("extractor_id"),
            child.get("extractor_version"),
        )
        child_matches = {
            checkpoint_id
            for checkpoint_id, owner_descriptor in owners
            if descriptor == owner_descriptor
        }
        if not child_matches:
            return frozenset()
        matched.update(child_matches)
    return frozenset(matched)


def _thread_group_members(group: PhysicalThreadGroup) -> frozenset[int]:
    return frozenset(
        thread for start, end in group.thread_ranges for thread in range(start, end + 1)
    )


def _leaf_thread_group_ids(
    groups: tuple[PhysicalThreadGroup, ...],
) -> set[str]:
    obligations: set[str] = {item.id for item in groups}
    by_kernel: dict[str, list[PhysicalThreadGroup]] = {}
    for group in groups:
        by_kernel.setdefault(group.compiled_kernel_id, []).append(group)
    for kernel_groups in by_kernel.values():
        members = {group.id: _thread_group_members(group) for group in kernel_groups}
        for parent in kernel_groups:
            parent_members = members[parent.id]
            descendants = tuple(
                child
                for child in kernel_groups
                if child.id != parent.id and members[child.id] < parent_members
            )
            direct_children = tuple(
                child
                for child in descendants
                if not any(
                    child.id != middle.id
                    and members[child.id] < members[middle.id] < parent_members
                    for middle in descendants
                )
            )
            child_members = [members[child.id] for child in direct_children]
            disjoint = all(
                not left & right
                for index, left in enumerate(child_members)
                for right in child_members[index + 1 :]
            )
            if (
                direct_children
                and disjoint
                and frozenset().union(*child_members) == parent_members
            ):
                obligations.discard(parent.id)
    return obligations


def physical_group_coverage_signature(
    group: PhysicalInstructionGroup | PhysicalControlGroup | PhysicalUnknownGroup,
) -> str | None:
    """Derive the census signature from typed group fields, never source details."""

    if type(group) is PhysicalInstructionGroup:
        if len(group.instruction_fingerprints) != 1:
            return None
        return f"instruction:{group.kind}:{group.instruction_fingerprints[0]}"
    if type(group) is PhysicalControlGroup:
        return f"control:{group.kind}"
    if type(group) is PhysicalUnknownGroup:
        kind_hint = group.kind_hint or "unknown"
        return f"unknown:{kind_hint}:{group.reason}"
    return None


def _semantic_transport_direction(
    tree: KernelPlan, operation: SemanticOperationFact
) -> PhysicalTransportDirection:
    accesses = {item.id: item for item in tree.accesses}
    buffers = {item.id: item for item in tree.buffers}
    reads = tuple(
        accesses[item]
        for item in operation.access_ids
        if item in accesses and accesses[item].access_kind in {"read", "read_write"}
    )
    writes = tuple(
        accesses[item]
        for item in operation.access_ids
        if item in accesses and accesses[item].access_kind in {"write", "read_write"}
    )
    if len(reads) != 1 or len(writes) != 1 or reads[0].id == writes[0].id:
        return "unknown"
    source = buffers.get(reads[0].buffer_id)
    target = buffers.get(writes[-1].buffer_id)
    if source is None or target is None:
        return "unknown"
    shared = {"shared", "dynamic_shared"}
    register = {"fragment", "register", "local"}
    scopes = (source.scope, target.scope)
    return {
        ("global", "shared"): "global_to_shared",
        ("global", "dynamic_shared"): "global_to_shared",
        ("shared", "global"): "shared_to_global",
        ("dynamic_shared", "global"): "shared_to_global",
        **{
            (left, right): "shared_to_register" for left in shared for right in register
        },
        **{
            (left, right): "register_to_shared" for left in register for right in shared
        },
        **{("global", right): "global_to_register" for right in register},
        **{(left, "global"): "register_to_global" for left in register},
        **{(left, right): "shared_to_shared" for left in shared for right in shared},
    }.get(scopes, "unknown")


def _transport_contract_gaps(bundle: AnalysisPlanBundle) -> tuple[str, ...]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return ()
    operations = {item.id: item for item in bundle.semantic.operations}
    accesses = {item.id for item in bundle.semantic.accesses}
    groups = {item.id: item for item in overlay.instruction_groups}
    gaps: set[str] = set()
    for transport in overlay.transports:
        copy_ops = tuple(
            operations[item]
            for item in transport.semantic_fact_ids
            if item in operations and operations[item].kind == "copy"
        )
        if len(copy_ops) != 1:
            gaps.add("transport_copy_operation")
            continue
        operation = copy_ops[0]
        if (
            set(transport.semantic_fact_ids)
            != {
                operation.id,
                *operation.access_ids,
            }
            or not set(operation.access_ids) <= accesses
        ):
            gaps.add("transport_semantic_endpoints")
        expected_direction = _semantic_transport_direction(bundle.semantic, operation)
        operation_accesses = {
            item.id: item
            for item in bundle.semantic.accesses
            if item.id in operation.access_ids
        }
        read_ids = {
            item.id
            for item in operation_accesses.values()
            if item.access_kind in {"read", "read_write"}
        }
        write_ids = {
            item.id
            for item in operation_accesses.values()
            if item.access_kind in {"write", "read_write"}
        }
        if len(read_ids) != 1 or len(write_ids) != 1 or read_ids == write_ids:
            gaps.add("transport_access_cardinality")
        if expected_direction == "unknown" or transport.direction != expected_direction:
            gaps.add("transport_direction")
        referenced_groups = tuple(
            groups.get(group_id) for group_id in transport.physical_group_ids
        )
        if not referenced_groups or any(group is None for group in referenced_groups):
            gaps.add("transport_instruction_group")
            continue
        fingerprint = transport.instruction_fingerprint
        if (
            type(fingerprint) is not str
            or not fingerprint
            or not all(
                fingerprint in group.instruction_fingerprints
                for group in referenced_groups
                if group is not None
            )
        ):
            gaps.add("transport_fingerprint")
            continue
        compatible_kind = (
            (
                transport.transport == "tma"
                and fingerprint in {"tma.load", "tma.store"}
                and all(
                    group is not None and group.kind == "tma"
                    for group in referenced_groups
                )
            )
            or (
                transport.transport == "cp_async"
                and fingerprint == "cp_async.global_to_shared"
                and all(
                    group is not None and group.kind == "load_store"
                    for group in referenced_groups
                )
            )
            or (
                transport.transport == "vector_ldst"
                and fingerprint.startswith("vector_ldst:")
                and all(
                    group is not None and group.kind == "load_store"
                    for group in referenced_groups
                )
            )
            or (
                transport.transport == "scalar_ldst"
                and fingerprint == "scalar_ldst"
                and all(
                    group is not None and group.kind == "load_store"
                    for group in referenced_groups
                )
            )
        )
        if not compatible_kind:
            gaps.add("transport_fingerprint_kind")
        if transport.transport in {"tma", "cp_async"} and (
            (fingerprint.endswith("load") or transport.transport == "cp_async")
            and transport.direction != "global_to_shared"
            or fingerprint.endswith("store")
            and transport.direction != "shared_to_global"
        ):
            gaps.add("transport_instruction_direction")
    return tuple(sorted(gaps))


def _reduction_contract_gaps(bundle: AnalysisPlanBundle) -> tuple[str, ...]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return ()
    operations = {item.id: item for item in bundle.semantic.operations}
    groups = {item.id: item for item in overlay.instruction_groups}
    threads = {item.id: item for item in overlay.thread_groups}
    gaps: set[str] = set()
    for reduction in overlay.reductions:
        operation = operations.get(reduction.operation_id)
        if operation is None or operation.kind != "reduction":
            gaps.add("reduction_operation_kind")
            continue
        physical_groups = tuple(
            groups.get(item) for item in reduction.physical_group_ids
        )
        participants = tuple(
            threads.get(item) for item in reduction.participant_thread_group_ids
        )
        if any(item is None for item in physical_groups):
            gaps.add("reduction_instruction_group")
            continue
        if any(item is None for item in participants):
            gaps.add("reduction_participants")
            continue
        fingerprints = tuple(
            fingerprint
            for group in physical_groups
            if group is not None
            for fingerprint in group.instruction_fingerprints
        )
        if reduction.topology == "cta_allreduce":
            matches = tuple(
                re.search(
                    r"^allreduce\.(?P<kind>[^.]+)\.width\d+\.offset(?P<offset>\d+)\.participants(?P<count>\d+)$",
                    fingerprint,
                )
                for fingerprint in fingerprints
            )
            matches = tuple(item for item in matches if item is not None)
            if (
                len(physical_groups) != 1
                or len(fingerprints) != 1
                or len(matches) != 1
                or any(
                    group is not None and group.kind != "cuda_core"
                    for group in physical_groups
                )
            ):
                gaps.add("reduction_fingerprint_kind")
                continue
            match = matches[0]
            expected_range = (
                int(match.group("offset")),
                int(match.group("offset")) + int(match.group("count")) - 1,
            )
            participant_member_sets = tuple(
                _thread_group_members(participant)
                for participant in participants
                if participant is not None
            )
            participant_ranges_disjoint = all(
                not left & right
                for index, left in enumerate(participant_member_sets)
                for right in participant_member_sets[index + 1 :]
            )
            expected_members = frozenset(
                range(expected_range[0], expected_range[1] + 1)
            )
            if (
                not participant_member_sets
                or not participant_ranges_disjoint
                or frozenset().union(*participant_member_sets) != expected_members
            ):
                gaps.add("reduction_participant_range")
            reduction_kernel_id = physical_groups[0].compiled_kernel_id
            if any(
                participant is not None
                and participant.compiled_kernel_id != reduction_kernel_id
                for participant in participants
            ):
                gaps.add("reduction_participant_kernel")
            payload = operation.primitive_payload
            reduction_kinds = (
                ()
                if payload is None
                else tuple(
                    str(argument.literal).lower()
                    for argument in payload.arguments
                    if argument.role == "reduction_kind"
                    and argument.literal is not None
                )
            )
            if (
                len(reduction_kinds) != 1
                or reduction_kinds[0] != match.group("kind").lower()
            ):
                gaps.add("reduction_operation_fingerprint")
        elif reduction.topology == "warp_shuffle":
            if not fingerprints or not all("shuffle" in item for item in fingerprints):
                gaps.add("reduction_fingerprint_kind")
        elif reduction.topology == "shared_tree":
            if not physical_groups or not all(
                group is not None and group.kind == "shared_memory"
                for group in physical_groups
            ):
                gaps.add("reduction_fingerprint_kind")
        elif reduction.topology == "multi_stage":
            if len(physical_groups) < 2:
                gaps.add("reduction_fingerprint_kind")
    return tuple(sorted(gaps))


def _occurrence_coverage_gaps(bundle: AnalysisPlanBundle) -> tuple[str, ...]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return ()
    groups = {
        item.id: item
        for item in (
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.unknown_groups,
        )
    }
    generated_checkpoints = {
        item.id: item
        for item in overlay.checkpoints
        if item.source.kind == "generated_cuda"
    }
    coverages_by_checkpoint: dict[str, list[PhysicalOccurrenceCoverage]] = {}
    gaps: set[str] = set()
    for coverage in overlay.occurrence_coverages:
        coverages_by_checkpoint.setdefault(coverage.checkpoint_id, []).append(coverage)
        checkpoint = generated_checkpoints.get(coverage.checkpoint_id)
        if checkpoint is None or _physical_source_descriptor(
            coverage.source
        ) != _physical_source_descriptor(checkpoint.source):
            gaps.add("occurrence_coverage_owner")
        declared = dict(coverage.evidence_occurrence_counts)
        if sum(declared.values()) != coverage.observed_executable_occurrences:
            gaps.add("occurrence_coverage_total")
        declared_signatures = dict(coverage.observed_signature_counts)
        if (
            sum(declared_signatures.values())
            != coverage.observed_executable_occurrences
        ):
            gaps.add("occurrence_coverage_signature_total")
        evidence_signatures: Counter[str] = Counter()
        for evidence_id, count in declared.items():
            group = groups.get(evidence_id)
            source_count = (
                None
                if group is None
                else group.source.details.get("source_occurrences")
            )
            if (
                group is None
                or type(source_count) is not int
                or source_count <= 0
                or source_count != count
            ):
                gaps.add("occurrence_coverage_count")
                continue
            signature = physical_group_coverage_signature(group)
            if signature is None:
                gaps.add("occurrence_coverage_signature")
                continue
            evidence_signatures[signature] += count
        if dict(evidence_signatures) != declared_signatures:
            gaps.add("occurrence_coverage_signature_partition")
        owned_groups = {
            group.id
            for group in groups.values()
            if coverage.checkpoint_id
            in _physical_source_owner_ids(group.source, overlay.checkpoints)
        }
        if set(declared) != owned_groups:
            gaps.add("occurrence_coverage_partition")
    if any(
        len(coverages_by_checkpoint.get(item, ())) != 1
        for item in generated_checkpoints
    ):
        gaps.add("occurrence_coverage")
    if set(coverages_by_checkpoint) - set(generated_checkpoints):
        gaps.add("occurrence_coverage_owner")
    return tuple(sorted(gaps))


def physical_overlay_completeness_gaps(
    bundle: AnalysisPlanBundle,
) -> tuple[str, ...]:
    """Centrally derive completeness; checkpoint extractors cannot self-certify it."""

    overlay = bundle.physical_overlay
    if overlay is None:
        return ("physical_overlay",)
    gaps: set[str] = set()
    if not overlay.checkpoints:
        gaps.add("checkpoints")
    if not overlay.compiled_kernels:
        gaps.add("compiled_kernels")
    if not overlay.launches:
        gaps.add("launches")
    if not overlay.thread_groups:
        gaps.add("thread_groups")
    schedulable = set(overlay.schedulable_group_ids())
    if not schedulable:
        gaps.add("schedulable_groups")
    if not overlay.occupancy:
        gaps.add("occupancy")
    if not overlay.memory_allocations:
        gaps.add("memory_allocations")
    if overlay.unknown_groups:
        gaps.add("unknown_groups")
    if any(item.kind == "unknown" for item in overlay.binding_candidates):
        gaps.add("unknown_bindings")
    if any(
        item.transport == "unknown" or item.direction == "unknown"
        for item in overlay.transports
    ):
        gaps.add("unknown_transports")
    if any(item.topology == "unknown" for item in overlay.reductions):
        gaps.add("unknown_reductions")
    if any(item.uncovered_semantic_region_ids for item in overlay.checkpoints):
        gaps.add("checkpoint_coverage")
    if any(item.severity in {"warning", "error"} for item in overlay.diagnostics):
        gaps.add("diagnostics")
    gaps.update(_occurrence_coverage_gaps(bundle))
    gaps.update(_transport_contract_gaps(bundle))
    gaps.update(_reduction_contract_gaps(bundle))

    owned_physical_evidence = (
        *overlay.occurrence_coverages,
        *overlay.launches,
        *overlay.instruction_groups,
        *overlay.control_groups,
        *overlay.thread_groups,
        *overlay.lane_mappings,
        *overlay.transports,
        *overlay.reductions,
        *overlay.memory_allocations,
        *overlay.register_policies,
        *overlay.occupancy,
        *overlay.binding_candidates,
        *overlay.unknown_groups,
    )
    if any(
        not _physical_source_owner_ids(item.source, overlay.checkpoints)
        for item in owned_physical_evidence
    ):
        gaps.add("physical_provenance")

    action_ids = {item.id for item in bundle.candidate_actions}
    bound_action_ids = {
        semantic_id
        for binding in overlay.binding_candidates
        if binding.scope == "action" and binding.kind != "unknown"
        for semantic_id in binding.semantic_fact_ids
    }
    if action_ids - bound_action_ids:
        gaps.add("candidate_actions")
    actor_bindings = tuple(
        binding
        for binding in overlay.binding_candidates
        if binding.scope == "actor" and binding.kind != "unknown"
    )
    declared_actor_ids = {
        actor_id
        for action in bundle.candidate_actions
        for actor_id in action.candidate_actor_ids
    }
    bound_actor_ids = {
        semantic_id
        for binding in actor_bindings
        for semantic_id in binding.semantic_fact_ids
    }
    if declared_actor_ids - bound_actor_ids:
        gaps.add("actor_binding")
    bound_thread_group_ids = {
        physical_id
        for binding in actor_bindings
        for physical_id in binding.physical_group_ids
    }
    if _leaf_thread_group_ids(overlay.thread_groups) - bound_thread_group_ids:
        gaps.add("thread_group_actor_binding")

    consumed_groups = {
        group_id
        for binding in overlay.binding_candidates
        for group_id in binding.physical_group_ids
    }
    consumed_groups.update(
        group_id
        for transport in overlay.transports
        for group_id in transport.physical_group_ids
    )
    consumed_groups.update(
        group_id
        for reduction in overlay.reductions
        for group_id in reduction.physical_group_ids
    )
    if schedulable - consumed_groups:
        gaps.add("schedulable_group_consumption")

    copy_operation_ids = {
        operation.id
        for operation in bundle.semantic.operations
        if operation.kind == "copy"
    }
    transported_semantic_ids = {
        semantic_id
        for transport in overlay.transports
        if transport.transport != "unknown" and transport.direction != "unknown"
        for semantic_id in transport.semantic_fact_ids
    }
    if copy_operation_ids - transported_semantic_ids:
        gaps.add("transport_topology")
    reduction_operation_ids = {
        operation.id
        for operation in bundle.semantic.operations
        if operation.kind == "reduction"
    }
    resolved_reduction_ids = {
        reduction.operation_id
        for reduction in overlay.reductions
        if reduction.topology != "unknown"
    }
    if reduction_operation_ids - resolved_reduction_ids:
        gaps.add("reduction_topology")
    if any(
        item.resident_ctas_per_sm is None
        or type(item.resident_ctas_per_sm) is not int
        or item.resident_ctas_per_sm <= 0
        or "unknown" in item.limiting_resources
        for item in overlay.occupancy
    ):
        gaps.add("occupancy_unknown")
    runtime_checkpoint_ids = {
        checkpoint.id
        for checkpoint in overlay.checkpoints
        if checkpoint.source.kind == "runtime_query"
    }
    if any(
        item.source.kind != "runtime_query"
        or not (
            _physical_source_owner_ids(item.source, overlay.checkpoints)
            & runtime_checkpoint_ids
        )
        for item in overlay.occupancy
    ):
        gaps.add("occupancy_provenance")
    if any(
        str(item.size_bytes).lower() == "unknown" or item.scope == "unknown"
        for item in overlay.memory_allocations
    ):
        gaps.add("memory_allocation_unknown")
    if any(
        str(item.registers_per_thread).lower() == "unknown" or item.policy == "unknown"
        for item in overlay.register_policies
    ):
        gaps.add("register_policy_unknown")
    return tuple(sorted(gaps))


def _validate_resolution_references(bundle: AnalysisPlanBundle) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    tree = bundle.semantic
    semantic_facts = {item.id for item in tree.all_facts()}
    regions = {item.id for item in tree.regions}
    operations = {item.id for item in tree.operations}
    accesses = {item.id for item in tree.accesses}
    controls = {item.id for item in tree.controls}
    derived = {item.id for item in bundle.derived_evidence}
    actions = {item.id for item in bundle.candidate_actions}
    grouping_evidence = {item.id for item in bundle.phase_grouping_evidence}
    hints = {item.id for item in bundle.accepted_hints.hints}
    overlay = bundle.physical_overlay
    physical = set(overlay.all_evidence_ids()) if overlay is not None else set()
    candidate_bindings = (
        {item.id for item in overlay.binding_candidates}
        if overlay is not None
        else set()
    )
    raw_physical = physical - candidate_bindings
    owned_ids: list[str] = [
        *(item.id for item in tree.all_facts()),
        *(item.id for item in bundle.derived_evidence),
        *(item.id for item in bundle.candidate_actions),
        *(item.id for item in bundle.phase_grouping_evidence),
        *(item.id for item in bundle.accepted_hints.hints),
    ]
    if overlay is not None:
        owned_ids.extend(overlay.all_evidence_ids())
    if bundle.compiled_constraints is not None:
        owned_ids.append(bundle.compiled_constraints.id)
    if bundle.resolved_schedule is not None:
        resolved_objects = bundle.resolved_schedule
        owned_ids.extend(
            (
                *(item.id for item in resolved_objects.execution_regions),
                *(item.id for item in resolved_objects.periodic_annotations),
                *(item.id for item in resolved_objects.phases),
                *(item.id for item in resolved_objects.actors),
                *(item.id for item in resolved_objects.dependencies),
                *(item.id for item in resolved_objects.states),
                *(item.id for item in resolved_objects.carries),
                *(item.id for item in resolved_objects.pipeline_buffers),
                *(item.id for item in resolved_objects.resource_orders),
                *(item.id for item in resolved_objects.compiled_constraint_witnesses),
                *(item.id for item in resolved_objects.bindings),
            )
        )
    if duplicates := _duplicate_ids(tuple(owned_ids)):
        diagnostics.append(
            _error(
                "VNEXT_GLOBAL_ID_COLLISION",
                "owning facts and resolved artifacts require globally unique ids",
                ids=duplicates,
            )
        )

    def semantic_targets_for_scope(scope: BindingScope) -> set[str]:
        return {
            "action": actions,
            "access": accesses,
            "control": controls,
            "actor": regions,
            "region": regions,
        }[scope]

    def physical_targets_for_scope(scope: BindingScope) -> set[str]:
        if overlay is None:
            return set()
        instruction_groups = {item.id for item in overlay.instruction_groups}
        control_groups = {item.id for item in overlay.control_groups}
        thread_groups = {item.id for item in overlay.thread_groups}
        unknown_groups = set(overlay.unknown_group_ids)
        return {
            "action": instruction_groups | control_groups | unknown_groups,
            "access": instruction_groups | unknown_groups,
            "control": control_groups | unknown_groups,
            "actor": thread_groups,
            "region": instruction_groups
            | control_groups
            | thread_groups
            | unknown_groups,
        }[scope]

    def check(owner: str, label: str, values: tuple[str, ...], known: set[str]) -> None:
        if unknown := tuple(sorted(set(values) - known)):
            diagnostics.append(
                _error(
                    "VNEXT_DANGLING_RESOLUTION_REFERENCE",
                    f"{label} references unknown facts",
                    owner_id=owner,
                    reference_kind=label,
                    fact_ids=unknown,
                )
            )

    for label, values in (
        ("derived", tuple(item.id for item in bundle.derived_evidence)),
        ("candidate_action", tuple(item.id for item in bundle.candidate_actions)),
        (
            "phase_grouping_evidence",
            tuple(item.id for item in bundle.phase_grouping_evidence),
        ),
    ):
        if duplicate := _duplicate_ids(values):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_INTERMEDIATE_ID",
                    f"{label} ids are not unique",
                    kind=label,
                    ids=duplicate,
                )
            )
    for evidence in bundle.derived_evidence:
        check(evidence.id, "derived_input", evidence.input_fact_ids, semantic_facts)
        if not 0.0 <= evidence.confidence <= 1.0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_DERIVED_CONFIDENCE",
                    "derived evidence confidence must be in [0, 1]",
                    evidence_id=evidence.id,
                )
            )
        payload = evidence.payload
        if type(payload) is LogicalMultiplicityEvidence:
            check(
                evidence.id, "multiplicity_operation", payload.operation_ids, operations
            )
            check(
                evidence.id,
                "multiplicity_axis",
                payload.axis_ids,
                {item.id for item in tree.axes},
            )
        elif type(payload) is AccessCanonicalizationEvidence:
            check(evidence.id, "canonical_access", (payload.access_id,), accesses)
            check(
                evidence.id,
                "canonical_buffer",
                (payload.canonical_buffer_id,),
                {item.id for item in tree.buffers},
            )
            check(
                evidence.id,
                "canonical_index",
                payload.canonical_index_expr_ids,
                {item.id for item in tree.expressions},
            )
        elif type(payload) is ContractionDomainEvidence:
            check(
                evidence.id,
                "contraction_operation",
                (payload.operation_id,),
                operations,
            )
            check(
                evidence.id,
                "contraction_access",
                (*payload.operand_access_ids, *payload.result_access_ids),
                accesses,
            )
            check(
                evidence.id,
                "contraction_axis",
                (
                    *payload.batch_axis_ids,
                    *payload.free_axis_ids,
                    *payload.reduction_axis_ids,
                ),
                {item.id for item in tree.axes},
            )
        elif type(payload) is ActorIntentEvidence:
            check(evidence.id, "actor_intent_region", (payload.region_id,), regions)
            check(evidence.id, "actor_intent_control", (payload.control_id,), controls)
            check(
                evidence.id,
                "actor_intent_mode_expression",
                (payload.mode_expr_id,),
                {item.id for item in tree.expressions},
            )
        elif type(payload) is MmaLoweringPolicyEvidence:
            check(
                evidence.id,
                "mma_policy_operation",
                (payload.operation_id,),
                operations,
            )
            check(
                evidence.id,
                "mma_policy_thread_axis",
                payload.thread_axis_ids,
                {item.id for item in tree.axes},
            )
        elif type(payload) is DependencyDerivationEvidence:
            check(
                evidence.id,
                "derived_dependency_fact",
                (*payload.source_fact_ids, *payload.target_fact_ids),
                semantic_facts,
            )
        elif type(payload) is CompletionDerivationEvidence:
            check(
                evidence.id,
                "derived_completion_fact",
                payload.target_fact_ids,
                semantic_facts,
            )
        elif type(payload) is StateDerivationEvidence:
            check(
                evidence.id,
                "derived_state_access",
                payload.state_access_ids,
                accesses,
            )
            check(
                evidence.id,
                "derived_state_loop",
                payload.semantic_loop_ids,
                {item.id for item in tree.loops},
            )
        payload_fact_ids = _derived_payload_fact_ids(payload)
        declared_input_ids = set(evidence.input_fact_ids)
        if missing := tuple(sorted(payload_fact_ids - declared_input_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_PAYLOAD_INPUT_MISMATCH",
                    "typed derived payload references must be declared as input facts",
                    evidence_id=evidence.id,
                    fact_ids=missing,
                )
            )
        if type(payload) is not UnknownDerivedEvidence and (
            unused := tuple(sorted(declared_input_ids - payload_fact_ids))
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_UNUSED_INPUT",
                    "typed derived inputs must equal the facts explicitly named by the payload",
                    evidence_id=evidence.id,
                    fact_ids=unused,
                )
            )
    for action in bundle.candidate_actions:
        if not action.producer_id or not action.producer_version:
            diagnostics.append(
                _error(
                    "VNEXT_UNSOURCED_CANDIDATE_ACTION",
                    "candidate schedule action requires analyzer identity and version",
                    action_id=action.id,
                )
            )
        check(action.id, "action_region", action.semantic_region_ids, regions)
        check(action.id, "action_operation", action.operation_ids, operations)
        check(action.id, "action_access", action.access_ids, accesses)
        check(action.id, "action_control", action.control_ids, controls)
        check(action.id, "action_evidence", action.evidence_ids, derived)
        check(action.id, "candidate_actor", action.candidate_actor_ids, regions)
        if action.operation_ids or action.access_ids or action.control_ids:
            from .phase_projector import action_semantic_regions

            canonical_regions = action_semantic_regions(bundle, action)
            if action.semantic_region_ids != canonical_regions:
                diagnostics.append(
                    _error(
                        "VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH",
                        "candidate action semantic regions must equal its typed fact-owner projection",
                        action_id=action.id,
                        expected_region_ids=canonical_regions,
                        actual_region_ids=action.semantic_region_ids,
                    )
                )
        if (
            not action.operation_ids
            and not action.access_ids
            and not action.control_ids
        ):
            region_only_origins = tuple(
                item for item in tree.regions if item.id in action.semantic_region_ids
            )
            if not region_only_origins or any(
                item.kind not in {"native", "unknown"} for item in region_only_origins
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_NONEXECUTABLE_REGION_ONLY_ACTION",
                        "region-only action requires a native or opaque executable region",
                        action_id=action.id,
                    )
                )
    actions_by_id_for_grouping = {item.id: item for item in bundle.candidate_actions}
    regions_by_id_for_grouping = {item.id: item for item in tree.regions}
    domains_by_id_for_grouping = {item.id: item for item in tree.domains}
    operations_by_id_for_grouping = {item.id: item for item in tree.operations}
    derived_by_id_for_grouping = {item.id: item for item in bundle.derived_evidence}
    binding_candidates_by_id_for_grouping = (
        {item.id: item for item in overlay.binding_candidates}
        if overlay is not None
        else {}
    )

    def grouping_action_origins(action_id: str) -> set[str]:
        action = actions_by_id_for_grouping.get(action_id)
        if action is None:
            return set()
        return {
            *action.semantic_region_ids,
            *action.operation_ids,
            *action.access_ids,
            *action.control_ids,
        }

    def directed_reachable(
        adjacency: Mapping[str, set[str]], source_action: str, target_action: str
    ) -> bool:
        visited: set[str] = set()
        pending = [source_action]
        while pending:
            action_id = pending.pop()
            if action_id == target_action:
                return True
            if action_id in visited:
                continue
            visited.add(action_id)
            pending.extend(adjacency[action_id] - visited)
        return False

    def region_is_within(region_id: str, ancestor_id: str) -> bool:
        current_id: str | None = region_id
        visited: set[str] = set()
        while current_id is not None and current_id not in visited:
            if current_id == ancestor_id:
                return True
            visited.add(current_id)
            current = regions_by_id_for_grouping.get(current_id)
            current_id = None if current is None else current.parent_id
        return False

    def grouping_iteration_facts(action_id: str) -> set[str]:
        action = actions_by_id_for_grouping.get(action_id)
        if action is None:
            return set()
        result: set[str] = set()
        for operation_id in action.operation_ids:
            operation = operations_by_id_for_grouping.get(operation_id)
            if operation is None or operation.domain_id is None:
                continue
            domain = domains_by_id_for_grouping.get(operation.domain_id)
            if domain is not None:
                result.update(domain.axis_ids)
        for loop in tree.loops:
            if any(
                region_is_within(region_id, loop.region_id)
                for region_id in action.semantic_region_ids
            ):
                result.add(loop.id)
                if loop.axis_id is not None:
                    result.add(loop.axis_id)
        return result

    for grouping in bundle.phase_grouping_evidence:
        check(grouping.id, "grouping_action", grouping.action_ids, actions)
        check(
            grouping.id,
            "grouping_semantic_fact",
            grouping.semantic_fact_ids,
            semantic_facts,
        )
        check(
            grouping.id,
            "grouping_derived_evidence",
            grouping.derived_evidence_ids,
            derived,
        )
        check(
            grouping.id,
            "grouping_physical_binding",
            grouping.physical_binding_ids,
            candidate_bindings,
        )
        if (
            grouping.source.kind
            not in {
                "semantic_tir",
                "enriched_fact",
                "compiled_fact",
                "user_assertion",
            }
            or not grouping.source.source_ref
            or not grouping.source.extractor_version
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_GROUPING_PROVENANCE",
                    "phase grouping evidence requires replayable analyzer/compiler provenance",
                    grouping_id=grouping.id,
                )
            )
        grouping_action_ids = set(grouping.action_ids)
        related_action_ids: set[str] = set()
        relation_valid = False
        if grouping.rationale in {"explicit_sequence", "producer_consumer_pipeline"}:
            relation_edges: set[tuple[str, str]] = set()
            allowed_kinds = (
                {"program_order", "control", "token", "barrier"}
                if grouping.rationale == "explicit_sequence"
                else {"read_after_write"}
            )
            for evidence_id in grouping.derived_evidence_ids:
                record = derived_by_id_for_grouping.get(evidence_id)
                payload = None if record is None else record.payload
                if (
                    type(payload) is not DependencyDerivationEvidence
                    or payload.dependency_kind not in allowed_kinds
                ):
                    continue
                source_actions = {
                    action_id
                    for action_id in grouping_action_ids
                    if set(payload.source_fact_ids) & grouping_action_origins(action_id)
                }
                target_actions = {
                    action_id
                    for action_id in grouping_action_ids
                    if set(payload.target_fact_ids) & grouping_action_origins(action_id)
                }
                for source_action in source_actions:
                    for target_action in target_actions:
                        if source_action != target_action:
                            relation_edges.add((source_action, target_action))
            if relation_edges:
                adjacency = {action_id: set() for action_id in grouping_action_ids}
                indegree = {action_id: 0 for action_id in grouping_action_ids}
                for source_action, target_action in relation_edges:
                    adjacency[source_action].add(target_action)
                    indegree[target_action] += 1

                if grouping.rationale == "explicit_sequence":
                    ordered_pairs = pairwise(grouping.action_ids)
                    relation_valid = all(
                        directed_reachable(adjacency, source_action, target_action)
                        for source_action, target_action in ordered_pairs
                    )
                    if relation_valid:
                        related_action_ids.update(grouping_action_ids)
                else:
                    roots = tuple(
                        action_id
                        for action_id, degree in indegree.items()
                        if degree == 0
                    )
                    if len(roots) == 1:
                        root = roots[0]
                        related_action_ids.update(
                            action_id
                            for action_id in grouping_action_ids
                            if directed_reachable(adjacency, root, action_id)
                        )
                        relation_valid = related_action_ids == grouping_action_ids
        elif grouping.rationale == "shared_iteration":
            iteration_support = set(grouping.semantic_fact_ids)
            action_iteration_sets = tuple(
                grouping_iteration_facts(action_id) for action_id in grouping_action_ids
            )
            common_iteration_facts = (
                set.intersection(*action_iteration_sets)
                if action_iteration_sets
                else set()
            )
            if iteration_support & common_iteration_facts:
                related_action_ids.update(grouping_action_ids)
                relation_valid = True
        elif grouping.rationale == "physical_fusion_candidate":
            cited_bindings = tuple(
                binding_candidates_by_id_for_grouping[item]
                for item in grouping.physical_binding_ids
                if item in binding_candidates_by_id_for_grouping
            )
            fusion_candidate = any(
                binding.kind == "candidate"
                and binding.confidence > 0.0
                and binding.scope == "action"
                and set(binding.semantic_fact_ids) == grouping_action_ids
                and len(binding.physical_group_ids) == 1
                for binding in cited_bindings
            )
            if fusion_candidate:
                related_action_ids.update(grouping_action_ids)
                relation_valid = True
        unsupported_actions = tuple(sorted(grouping_action_ids - related_action_ids))
        if not relation_valid or unsupported_actions:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PHASE_GROUPING_RELATION",
                    "grouping rationale requires typed relational proof connecting every action",
                    grouping_id=grouping.id,
                    action_ids=unsupported_actions,
                )
            )
    for hint in bundle.accepted_hints.hints:
        check(hint.id, "hint_target", hint.target_semantic_fact_ids, semantic_facts)
        check(hint.id, "hint_ordered_target", hint.ordered_target_ids, semantic_facts)
        if hint.source.kind not in {"semantic_tir", "user_assertion"}:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_HINT_PROVENANCE",
                    "accepted graph hint requires semantic or explicit user provenance",
                    hint_id=hint.id,
                    source_kind=hint.source.kind,
                )
            )
    if duplicate := _duplicate_ids(
        tuple(item.id for item in bundle.accepted_hints.hints)
    ):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_HINT_ID",
                "accepted graph hint ids are not unique",
                hint_ids=duplicate,
            )
        )
    if set(bundle.accepted_hints.rejected_hint_ids) & hints:
        diagnostics.append(
            _error(
                "VNEXT_HINT_ACCEPT_REJECT_OVERLAP",
                "a graph hint cannot be both accepted and rejected",
            )
        )
    if overlay is not None:
        if overlay.schema_version != VNEXT_SCHEMA_VERSION:
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_SCHEMA_MISMATCH",
                    "physical overlay schema version is not the frozen vNext schema",
                    actual=overlay.schema_version,
                    expected=VNEXT_SCHEMA_VERSION,
                )
            )
        all_evidence_occurrences = (
            *(item.id for item in overlay.checkpoints),
            *(item.id for item in overlay.occurrence_coverages),
            *(item.id for item in overlay.compiled_kernels),
            *(item.id for item in overlay.launches),
            *(item.id for item in overlay.instruction_groups),
            *(item.id for item in overlay.control_groups),
            *(item.id for item in overlay.thread_groups),
            *(item.id for item in overlay.lane_mappings),
            *(item.id for item in overlay.transports),
            *(item.id for item in overlay.reductions),
            *(item.id for item in overlay.memory_allocations),
            *(item.id for item in overlay.register_policies),
            *(item.id for item in overlay.occupancy),
            *(item.id for item in overlay.binding_candidates),
            *overlay.unknown_group_ids,
        )
        if duplicate := _duplicate_ids(all_evidence_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_PHYSICAL_EVIDENCE_ID",
                    "physical evidence ids must be globally unique",
                    evidence_ids=duplicate,
                )
            )
        all_physical_groups = set(overlay.all_group_ids())
        all_group_occurrences = (
            *(item.id for item in overlay.instruction_groups),
            *(item.id for item in overlay.control_groups),
            *(item.id for item in overlay.thread_groups),
            *overlay.unknown_group_ids,
        )
        if duplicate := _duplicate_ids(all_group_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_PHYSICAL_GROUP_ID",
                    "physical group ids must be unique across all group classes",
                    physical_group_ids=duplicate,
                )
            )
        for checkpoint in overlay.checkpoints:
            check(
                checkpoint.id,
                "checkpoint_semantic_region",
                (
                    *checkpoint.covered_semantic_region_ids,
                    *checkpoint.uncovered_semantic_region_ids,
                ),
                regions,
            )
            if overlap := tuple(
                sorted(
                    set(checkpoint.covered_semantic_region_ids)
                    & set(checkpoint.uncovered_semantic_region_ids)
                )
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_CHECKPOINT_COVERAGE_OVERLAP",
                        "checkpoint cannot mark one semantic region covered and uncovered",
                        checkpoint_id=checkpoint.id,
                        semantic_region_ids=overlap,
                    )
                )
        compiled_kernel_ids = {item.id for item in overlay.compiled_kernels}
        for kernel in overlay.compiled_kernels:
            identities = {
                field: value
                for field, value in (
                    ("source_identity", kernel.source_identity),
                    ("binary_identity", kernel.binary_identity),
                    (
                        "compiled_artifact_identity",
                        kernel.compiled_artifact_identity,
                    ),
                )
                if value is not None
            }
            expected_fields_by_source = {
                "generated_cuda": {"source_identity"},
                "binary_metadata": {
                    "binary_identity",
                    "compiled_artifact_identity",
                },
                "runtime_query": {"compiled_artifact_identity"},
            }
            expected_fields = expected_fields_by_source.get(kernel.source.kind)
            if expected_fields is not None and set(identities) != expected_fields:
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_IDENTITY_SOURCE_MISMATCH",
                        "compiled identity fields do not match their provenance kind",
                        compiled_kernel_id=kernel.id,
                        source_kind=kernel.source.kind,
                        identity_fields=tuple(sorted(identities)),
                    )
                )
            elif (
                kernel.source.kind == "generated_cuda"
                and kernel.source.source_ref
                != (f"generated_cuda:{kernel.source_identity}")
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_SOURCE_REF_MISMATCH",
                        "generated source reference does not match source identity",
                        compiled_kernel_id=kernel.id,
                    )
                )
            elif (
                kernel.source.kind == "binary_metadata"
                and kernel.source.source_ref
                != (f"binary_metadata:{kernel.binary_identity}")
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_SOURCE_REF_MISMATCH",
                        "binary source reference does not match binary identity",
                        compiled_kernel_id=kernel.id,
                    )
                )
            elif kernel.source.kind == "runtime_query" and (
                kernel.source.details.get("compiled_artifact_digest")
                != kernel.compiled_artifact_identity
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_SOURCE_REF_MISMATCH",
                        "runtime provenance does not match compiled-artifact identity",
                        compiled_kernel_id=kernel.id,
                    )
                )
            elif kernel.source.kind == "composed_physical":
                field_sources = kernel.source.details.get("field_sources")
                legal_composed_fields = {
                    frozenset({"source_identity", "compiled_artifact_identity"}),
                    frozenset(
                        {
                            "source_identity",
                            "binary_identity",
                            "compiled_artifact_identity",
                        }
                    ),
                }
                if (
                    not isinstance(field_sources, Mapping)
                    or set(field_sources) != set(identities)
                    or frozenset(identities) not in legal_composed_fields
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_COMPILED_KERNEL_COMPOSED_PROVENANCE_INCOMPLETE",
                            "mixed identities require one exact provenance per field",
                            compiled_kernel_id=kernel.id,
                        )
                    )
                else:
                    owner_checkpoint_ids: set[str] = set()
                    checkpoints_by_id = {
                        checkpoint.id: checkpoint for checkpoint in overlay.checkpoints
                    }
                    expected_composed_ref = (
                        f"composed_physical:{content_digest(field_sources)}"
                    )
                    if kernel.source.source_ref != expected_composed_ref:
                        diagnostics.append(
                            _error(
                                "VNEXT_COMPILED_KERNEL_COMPOSED_SOURCE_REF_MISMATCH",
                                "composed identity source reference must be derived from its exact field provenance",
                                compiled_kernel_id=kernel.id,
                            )
                        )
                    for field, identity in identities.items():
                        child = field_sources[field]
                        allowed_child_kinds = {
                            "source_identity": {"generated_cuda"},
                            "binary_identity": {"binary_metadata"},
                            "compiled_artifact_identity": {
                                "binary_metadata",
                                "runtime_query",
                            },
                        }[field]
                        if (
                            not isinstance(child, Mapping)
                            or child.get("identity") != identity
                            or child.get("kind") not in allowed_child_kinds
                            or type(child.get("checkpoint_id")) is not str
                            or not child.get("source_ref")
                            or not child.get("extractor_id")
                            or not child.get("extractor_version")
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_FIELD_INVALID",
                                    "composed identity provenance is incomplete or inconsistent",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                            continue
                        checkpoint_id = child["checkpoint_id"]
                        checkpoint = checkpoints_by_id.get(checkpoint_id)
                        child_descriptor = (
                            child.get("kind"),
                            child.get("source_ref"),
                            child.get("extractor_id"),
                            child.get("extractor_version"),
                        )
                        if (
                            checkpoint is None
                            or child_descriptor
                            != _physical_source_descriptor(checkpoint.source)
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_OWNER_MISMATCH",
                                    "composed identity field does not match its exact checkpoint owner",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                            continue
                        owner_checkpoint_ids.add(checkpoint_id)
                        expected_ref = (
                            f"generated_cuda:{identity}"
                            if field == "source_identity"
                            else f"binary_metadata:{identity}"
                            if field
                            in {
                                "binary_identity",
                                "compiled_artifact_identity",
                            }
                            and child.get("kind") == "binary_metadata"
                            else None
                        )
                        if (
                            expected_ref is not None
                            and child.get("source_ref") != expected_ref
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_IDENTITY_REF_MISMATCH",
                                    "composed identity value does not match its checkpoint source reference",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                        if child.get("kind") == "runtime_query" and (
                            checkpoint.source.details.get("compiled_artifact_digest")
                            != identity
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_IDENTITY_REF_MISMATCH",
                                    "runtime checkpoint does not own the composed artifact identity",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                    binary_child = field_sources.get("binary_identity")
                    compiled_child = field_sources.get("compiled_artifact_identity")
                    if kernel.binary_identity is not None:
                        if (
                            not isinstance(binary_child, Mapping)
                            or not isinstance(compiled_child, Mapping)
                            or binary_child.get("kind") != "binary_metadata"
                            or compiled_child.get("kind") != "binary_metadata"
                            or binary_child.get("checkpoint_id")
                            != compiled_child.get("checkpoint_id")
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_ROLE_MISMATCH",
                                    "binary and compiled-artifact identities must share one binary-metadata owner",
                                    compiled_kernel_id=kernel.id,
                                )
                            )
                    elif (
                        not isinstance(compiled_child, Mapping)
                        or compiled_child.get("kind") != "runtime_query"
                    ):
                        diagnostics.append(
                            _error(
                                "VNEXT_COMPILED_KERNEL_COMPOSED_ROLE_MISMATCH",
                                "source plus runtime identity composition requires a runtime-query artifact owner",
                                compiled_kernel_id=kernel.id,
                            )
                        )
                    if len(owner_checkpoint_ids) != 2:
                        diagnostics.append(
                            _error(
                                "VNEXT_COMPILED_KERNEL_COMPOSED_OWNER_COUNT_INVALID",
                                "composed identity requires exactly two distinct checkpoint owners",
                                compiled_kernel_id=kernel.id,
                            )
                        )
            elif expected_fields is None:
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_PROVENANCE_KIND_INVALID",
                        "compiled kernel identity requires generated/binary/runtime/composed provenance",
                        compiled_kernel_id=kernel.id,
                        source_kind=kernel.source.kind,
                    )
                )
            if (
                kernel.binary_identity is not None
                and kernel.compiled_artifact_identity != kernel.binary_identity
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_IDENTITY_CONFLICT",
                        "binary and compiled-artifact identities must agree",
                        compiled_kernel_id=kernel.id,
                    )
                )
            if not _physical_source_owner_ids(kernel.source, overlay.checkpoints):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_IDENTITY_OWNER_MISSING",
                        "compiled identity provenance must match successful checkpoint owners",
                        compiled_kernel_id=kernel.id,
                    )
                )
        physical_sources = (
            *overlay.checkpoints,
            *overlay.occurrence_coverages,
            *overlay.compiled_kernels,
            *overlay.launches,
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.thread_groups,
            *overlay.unknown_groups,
            *overlay.lane_mappings,
            *overlay.transports,
            *overlay.reductions,
            *overlay.memory_allocations,
            *overlay.register_policies,
            *overlay.occupancy,
            *overlay.binding_candidates,
        )
        allowed_physical_sources = {
            "composed_physical",
            "lowering_checkpoint",
            "generated_cuda",
            "binary_metadata",
            "runtime_query",
            "user_assertion",
        }
        for evidence in physical_sources:
            if evidence.source.kind not in allowed_physical_sources:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_PHYSICAL_PROVENANCE",
                        "physical evidence requires compiler/artifact/runtime-query provenance",
                        evidence_id=evidence.id,
                        source_kind=evidence.source.kind,
                    )
                )
            if not evidence.source.source_ref or not evidence.source.extractor_version:
                diagnostics.append(
                    _error(
                        "VNEXT_UNSOURCED_PHYSICAL_EVIDENCE",
                        "physical evidence requires source reference and extractor version",
                        evidence_id=evidence.id,
                    )
                )
            if not _canonical_composed_physical_source(evidence.source):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPOSED_PHYSICAL_SOURCE_INVALID",
                        "composed physical provenance must have canonical, structured field sources",
                        evidence_id=evidence.id,
                    )
                )
        checkpoint_owned_evidence = (
            *overlay.occurrence_coverages,
            *overlay.launches,
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.thread_groups,
            *overlay.unknown_groups,
            *overlay.lane_mappings,
            *overlay.transports,
            *overlay.reductions,
            *overlay.memory_allocations,
            *overlay.register_policies,
            *overlay.occupancy,
            *overlay.binding_candidates,
        )
        for evidence in checkpoint_owned_evidence:
            if not _physical_source_owner_ids(evidence.source, overlay.checkpoints):
                diagnostics.append(
                    _error(
                        "VNEXT_PHYSICAL_EVIDENCE_OWNER_MISSING",
                        "physical evidence provenance does not match a successful checkpoint owner",
                        evidence_id=evidence.id,
                    )
                )
        for gap in _occurrence_coverage_gaps(bundle):
            if gap == "occurrence_coverage" and overlay.coverage_state != "complete":
                continue
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_OCCURRENCE_COVERAGE_INVALID",
                    "physical executable occurrence coverage is incomplete or inconsistent",
                    gap=gap,
                )
            )
        for gap in _transport_contract_gaps(bundle):
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_TRANSPORT_EVIDENCE_INVALID",
                    "physical transport is not jointly proved by semantic endpoints and an instruction fingerprint",
                    gap=gap,
                )
            )
        for gap in _reduction_contract_gaps(bundle):
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_REDUCTION_EVIDENCE_INVALID",
                    "physical reduction topology is not proved by its operation, fingerprint, and participants",
                    gap=gap,
                )
            )
        for launch in overlay.launches:
            check(
                launch.id,
                "physical_launch_kernel",
                (launch.compiled_kernel_id,),
                compiled_kernel_ids,
            )
        for group in (
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.thread_groups,
        ):
            check(
                group.id,
                "physical_group_kernel",
                (group.compiled_kernel_id,),
                compiled_kernel_ids,
            )
        for group in overlay.unknown_groups:
            check(
                group.id,
                "unknown_group_kernel",
                (group.compiled_kernel_id,),
                compiled_kernel_ids,
            )
        for control_group in overlay.control_groups:
            check(
                control_group.id,
                "paired_physical_control",
                control_group.paired_group_ids,
                all_physical_groups,
            )
        thread_group_ids = {item.id for item in overlay.thread_groups}
        semantic_axis_ids = {item.id for item in tree.axes}
        for lane in overlay.lane_mappings:
            check(
                lane.id,
                "lane_thread_group",
                (lane.thread_group_id,),
                thread_group_ids,
            )
            lane_axis_ids = tuple(axis_id for axis_id, _ in lane.lanes_per_axis)
            check(lane.id, "lane_semantic_axis", lane_axis_ids, semantic_axis_ids)
            if duplicates := _duplicate_ids(lane_axis_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_DUPLICATE_LANE_AXIS",
                        "one physical lane mapping cannot repeat a semantic axis",
                        lane_mapping_id=lane.id,
                        axis_ids=duplicates,
                    )
                )
            if invalid := tuple(
                axis_id
                for axis_id, lane_count in lane.lanes_per_axis
                if not axis_id or axis_id != axis_id.strip() or lane_count <= 0
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_LANE_AXIS_MAPPING",
                        "lane axis ids must be normalized and lane counts positive",
                        lane_mapping_id=lane.id,
                        axis_ids=invalid,
                    )
                )
            if lane.vector_width <= 0:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_VECTOR_WIDTH",
                        "physical lane vector width must be positive",
                        lane_mapping_id=lane.id,
                    )
                )
        for transport in overlay.transports:
            check(
                transport.id,
                "transport_semantic",
                transport.semantic_fact_ids,
                semantic_facts,
            )
            check(
                transport.id,
                "transport_physical",
                transport.physical_group_ids,
                all_physical_groups,
            )
        for reduction in overlay.reductions:
            check(
                reduction.id,
                "reduction_operation",
                (reduction.operation_id,),
                operations,
            )
            check(
                reduction.id,
                "reduction_physical",
                reduction.physical_group_ids,
                all_physical_groups,
            )
            check(
                reduction.id,
                "reduction_thread_group",
                reduction.participant_thread_group_ids,
                thread_group_ids,
            )
        allocation_ids = {item.id for item in overlay.memory_allocations}
        buffers = {item.id for item in tree.buffers}
        for allocation in overlay.memory_allocations:
            check(
                allocation.id,
                "allocation_buffer",
                (() if allocation.buffer_id is None else (allocation.buffer_id,)),
                buffers,
            )
            check(
                allocation.id,
                "allocation_reuse",
                allocation.reused_with_allocation_ids,
                allocation_ids,
            )
        for policy in overlay.register_policies:
            check(
                policy.id,
                "register_policy_thread_group",
                (policy.thread_group_id,),
                thread_group_ids,
            )
        for occupancy in overlay.occupancy:
            check(
                occupancy.id,
                "occupancy_kernel",
                (occupancy.compiled_kernel_id,),
                compiled_kernel_ids,
            )
            if occupancy.resident_ctas_per_sm is not None and (
                type(occupancy.resident_ctas_per_sm) is not int
                or occupancy.resident_ctas_per_sm <= 0
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_OCCUPANCY_VALUE_INVALID",
                        "resident CTA occupancy must be a positive exact integer or unknown",
                        occupancy_id=occupancy.id,
                    )
                )
            runtime_owner_ids = {
                checkpoint.id
                for checkpoint in overlay.checkpoints
                if checkpoint.source.kind == "runtime_query"
            }
            occupancy_owner_ids = _physical_source_owner_ids(
                occupancy.source, overlay.checkpoints
            )
            kernel = next(
                (
                    item
                    for item in overlay.compiled_kernels
                    if item.id == occupancy.compiled_kernel_id
                ),
                None,
            )
            runtime_valid = (
                occupancy.source.kind == "runtime_query"
                and bool(occupancy_owner_ids & runtime_owner_ids)
                and kernel is not None
                and occupancy.source.details.get("compiled_artifact_digest")
                == kernel.compiled_artifact_identity
                and occupancy.source.details.get("compiled_kernel_name")
                == kernel.kernel_name
            )
            estimate = occupancy.source.details.get("estimate")
            estimate_valid = (
                occupancy.source.kind == "composed_physical"
                and occupancy.source.extractor_id
                == "adapter.compiled_resource_occupancy"
                and bool(occupancy_owner_ids)
                and isinstance(estimate, Mapping)
                and estimate.get("compiled_kernel_id") == occupancy.compiled_kernel_id
                and kernel is not None
                and occupancy.source.details.get("compiled_artifact_digest")
                == kernel.compiled_artifact_identity
                and occupancy.source.details.get("compiled_kernel_name")
                == kernel.kernel_name
            )
            if not runtime_valid and not estimate_valid:
                diagnostics.append(
                    _error(
                        "VNEXT_OCCUPANCY_RUNTIME_OWNER_INVALID",
                        "compiled occupancy requires a matching runtime query or an auditable compiled-resource estimate",
                        occupancy_id=occupancy.id,
                    )
                )
        for binding in overlay.binding_candidates:
            if binding.kind not in {"candidate", "unknown"}:
                diagnostics.append(
                    _error(
                        "VNEXT_ACCEPTED_BINDING_IN_OVERLAY",
                        "physical overlay may contain only candidate/unknown bindings",
                        binding_id=binding.id,
                        binding_kind=binding.kind,
                    )
                )
            check(
                binding.id,
                "binding_semantic",
                binding.semantic_fact_ids,
                semantic_targets_for_scope(binding.scope),
            )
            check(
                binding.id,
                "binding_physical",
                binding.physical_group_ids,
                physical_targets_for_scope(binding.scope),
            )
            check(
                binding.id,
                "binding_candidate_evidence",
                binding.evidence_ids,
                semantic_facts | derived | raw_physical,
            )
            if not binding.evidence_ids:
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_CANDIDATE_WITHOUT_EVIDENCE",
                        "physical binding candidate requires input evidence",
                        binding_id=binding.id,
                    )
                )
        completeness_gaps = physical_overlay_completeness_gaps(bundle)
        if overlay.coverage_state == "complete" and completeness_gaps:
            diagnostics.append(
                _error(
                    "VNEXT_FALSE_COMPLETE_PHYSICAL_COVERAGE",
                    "physical coverage cannot be complete with missing/unconsumed evidence",
                    gaps=completeness_gaps,
                )
            )
    constraints = bundle.compiled_constraints
    semantic_dependency_ids = {item.id for item in tree.explicit_dependencies}
    physical_group_ids = set(overlay.all_group_ids()) if overlay is not None else set()
    thread_group_ids = (
        {item.id for item in overlay.thread_groups} if overlay is not None else set()
    )
    if constraints is not None:
        if overlay is None or any(
            not _physical_source_owner_ids(source, overlay.checkpoints)
            for source in constraints.sources
        ):
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONSTRAINT_SOURCE_OWNER_MISSING",
                    "compiled constraint provenance must match a successful direct checkpoint owner",
                )
            )
        check(
            "compiled_constraints",
            "compiled_order_input",
            constraints.ordered_input_ids,
            actions | physical_group_ids,
        )
        check(
            "compiled_constraints",
            "compiled_best_effort_input",
            constraints.best_effort_input_ids,
            actions | physical_group_ids,
        )
        check(
            "compiled_constraints",
            "compiled_semantic_dependency",
            constraints.semantic_dependency_ids,
            semantic_dependency_ids,
        )
        check(
            "compiled_constraints",
            "compiled_control",
            constraints.control_fact_ids,
            controls,
        )
        for action_id, thread_group_id in constraints.action_thread_group_assignments:
            check(
                "compiled_constraints",
                "compiled_assignment_action",
                (action_id,),
                actions,
            )
            check(
                "compiled_constraints",
                "compiled_assignment_thread_group",
                (thread_group_id,),
                thread_group_ids,
            )
    resolved = bundle.resolved_schedule
    if resolved is None:
        if bundle.realized_trace is not None:
            diagnostics.append(
                _error(
                    "VNEXT_TRACE_WITHOUT_RESOLVED_GRAPH",
                    "runtime trace phase references require a resolved schedule graph",
                )
            )
        return diagnostics
    if resolved.coverage_state == "complete" and (
        tree.coverage_state != "complete"
        or overlay is None
        or overlay.coverage_state != "complete"
    ):
        diagnostics.append(
            _error(
                "VNEXT_COMPLETE_RESOLUTION_REQUIRES_COMPLETE_INPUTS",
                "complete resolution requires complete semantic and physical inputs",
                semantic_coverage=tree.coverage_state,
                physical_coverage=(
                    "absent" if overlay is None else overlay.coverage_state
                ),
            )
        )
    if resolved.coverage_state == "complete" and (
        resolved.unresolved_action_ids
        or resolved.unresolved_grouping_evidence_ids
        or resolved.unknown_physical_group_ids
        or resolved.unresolved_thread_group_ids
        or resolved.unresolved_binding_candidate_ids
        or resolved.unresolved_carry_fact_ids
        or resolved.unresolved_dependency_evidence_ids
        or resolved.unresolved_graph_hint_ids
        or resolved.unresolved_periodic_loop_ids
        or resolved.unresolved_state_evidence_ids
        or resolved.unresolved_compiled_constraint_ids
        or bundle.unresolved_semantic_fact_ids
        or any(
            item.requested_completion_semantics == "unknown"
            for item in bundle.candidate_actions
        )
        or any(item.payload.status == "unknown" for item in bundle.derived_evidence)
        or any(item.rationale == "unknown" for item in bundle.phase_grouping_evidence)
    ):
        diagnostics.append(
            _error(
                "VNEXT_FALSE_COMPLETE_RESOLVED_COVERAGE",
                "resolved coverage cannot be complete with unresolved semantic/physical facts",
            )
        )
    if resolved.schema_version != VNEXT_SCHEMA_VERSION:
        diagnostics.append(
            _error(
                "VNEXT_RESOLVED_SCHEMA_MISMATCH",
                "resolved graph schema version is not frozen vNext schema",
            )
        )
    if not resolved.resolver_id or not resolved.resolver_version:
        diagnostics.append(
            _error(
                "VNEXT_UNSOURCED_RESOLVED_GRAPH",
                "resolved graph requires resolver identity and version",
            )
        )
    phase_ids = {item.id for item in resolved.phases}
    actor_ids = {item.id for item in resolved.actors}
    actors_by_id = {item.id: item for item in resolved.actors}
    semantic_regions_by_id = {item.id: item for item in tree.regions}
    execution_regions_by_id_for_topology = {
        item.id: item for item in resolved.execution_regions
    }
    semantic_region_owners: dict[str, list[ResolvedExecutionRegion]] = {
        region_id: [] for region_id in semantic_regions_by_id
    }
    for execution_region in resolved.execution_regions:
        for semantic_region_id in execution_region.semantic_region_ids:
            if semantic_region_id in semantic_region_owners:
                semantic_region_owners[semantic_region_id].append(execution_region)
    invalid_semantic_region_coverage = {
        region_id: tuple(item.id for item in owners)
        for region_id, owners in semantic_region_owners.items()
        if len(owners) != 1
    }
    if invalid_semantic_region_coverage:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_REGION_EXECUTION_COVERAGE",
                "every semantic region must have exactly one execution-region owner",
                region_owners=tuple(sorted(invalid_semantic_region_coverage.items())),
            )
        )
    expected_execution_kind = {
        "kernel": "kernel",
        "sequence": "sequence",
        "loop": "loop",
        "pipelined_loop": "periodic_loop",
        "persistent_loop": "persistent_loop",
        "branch": "branch",
        "actor": "actor",
        "native": "native",
        "operation": "operation",
        "unknown": "unknown",
    }
    unique_semantic_owner = {
        region_id: owners[0]
        for region_id, owners in semantic_region_owners.items()
        if len(owners) == 1
    }
    for semantic_region_id, execution_region in unique_semantic_owner.items():
        semantic_region = semantic_regions_by_id[semantic_region_id]
        if (
            len(execution_region.semantic_region_ids) != 1
            or execution_region.kind != expected_execution_kind[semantic_region.kind]
        ):
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_EXECUTION_REGION_MISMATCH",
                    "semantic-backed execution region must preserve one region and its kind",
                    semantic_region_id=semantic_region_id,
                    execution_region_id=execution_region.id,
                )
            )
        expected_parent_id = (
            None
            if semantic_region.parent_id is None
            or semantic_region.parent_id not in unique_semantic_owner
            else unique_semantic_owner[semantic_region.parent_id].id
        )
        if execution_region.parent_id != expected_parent_id:
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_EXECUTION_PARENT_MISMATCH",
                    "execution-region parent must preserve semantic parent topology",
                    semantic_region_id=semantic_region_id,
                    execution_region_id=execution_region.id,
                    expected_parent_id=expected_parent_id,
                )
            )
        expected_semantic_children = tuple(
            unique_semantic_owner[item].id
            for item in semantic_region.child_ids
            if item in unique_semantic_owner
        )
        actual_semantic_children = tuple(
            child_id
            for child_id in execution_region.child_ids
            if child_id in execution_regions_by_id_for_topology
            and execution_regions_by_id_for_topology[child_id].semantic_region_ids
        )
        if actual_semantic_children != expected_semantic_children:
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_EXECUTION_CHILDREN_MISMATCH",
                    "execution-region children must preserve semantic child topology",
                    semantic_region_id=semantic_region_id,
                    execution_region_id=execution_region.id,
                )
            )
    root_owner = unique_semantic_owner.get(tree.root_region_id)
    if root_owner is not None and resolved.root_execution_region_id != root_owner.id:
        diagnostics.append(
            _error(
                "VNEXT_ROOT_EXECUTION_REGION_MISMATCH",
                "root execution region must own the semantic root",
                expected_region_id=root_owner.id,
                actual_region_id=resolved.root_execution_region_id,
            )
        )
    for execution_region in resolved.execution_regions:
        if execution_region.semantic_region_ids:
            continue
        if (
            execution_region.kind != "physical_only"
            or root_owner is None
            or execution_region.parent_id != root_owner.id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PHYSICAL_ONLY_REGION",
                    "semantic-free execution regions must be physical-only children of root",
                    execution_region_id=execution_region.id,
                )
            )
    from .region_projector import project_execution_region_ownership

    expected_region_ownership = project_execution_region_ownership(
        bundle, resolved.phases
    )

    def region_ownership_signature(item: object) -> tuple[object, ...]:
        semantic_region_ids = getattr(item, "semantic_region_ids", None)
        semantic_region_id = (
            item.semantic_region_id
            if semantic_region_ids is None
            else (semantic_region_ids[0] if len(semantic_region_ids) == 1 else None)
        )
        return (
            semantic_region_id,
            tuple(item.phase_ids),
            tuple(item.physical_group_ids),
        )

    expected_region_ownership_counts = Counter(
        region_ownership_signature(item) for item in expected_region_ownership
    )
    actual_region_ownership_counts = Counter(
        region_ownership_signature(item) for item in resolved.execution_regions
    )
    if expected_region_ownership_counts != actual_region_ownership_counts:
        diagnostics.append(
            _error(
                "VNEXT_EXECUTION_REGION_OWNERSHIP_MISMATCH",
                "execution regions must equal the shared phase/physical ownership projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_region_ownership_counts
                        - actual_region_ownership_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_region_ownership_counts
                        - expected_region_ownership_counts
                    ).items()
                ),
            )
        )
    from .periodic_projector import project_periodic_regions

    periodic_projection = project_periodic_regions(bundle, resolved.phases)
    expected_periodic = periodic_projection.annotations
    execution_region_by_id = {item.id: item for item in resolved.execution_regions}

    def periodic_signature(item: object) -> tuple[object, ...]:
        resolved_region_id = getattr(item, "resolved_region_id", None)
        semantic_region_id = getattr(item, "semantic_region_id", None)
        if resolved_region_id is not None:
            owner = execution_region_by_id.get(resolved_region_id)
            semantic_region_id = (
                owner.semantic_region_ids[0]
                if owner is not None and len(owner.semantic_region_ids) == 1
                else None
            )
        return (
            semantic_region_id,
            tuple(item.semantic_loop_ids),
            item.iterations,
            item.iterations_expr_id,
            item.stages,
            item.boundary_anchor_phase_id,
            tuple(item.selection_evidence_ids),
        )

    expected_periodic_counts = Counter(
        periodic_signature(item) for item in expected_periodic
    )
    actual_periodic_counts = Counter(
        periodic_signature(item) for item in resolved.periodic_annotations
    )
    if expected_periodic_counts != actual_periodic_counts:
        diagnostics.append(
            _error(
                "VNEXT_PERIODIC_PROJECTION_MISMATCH",
                "periodic annotations must equal the shared semantic-loop projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_periodic_counts - actual_periodic_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_periodic_counts - expected_periodic_counts
                    ).items()
                ),
            )
        )
    expected_periodic_regions = {item.semantic_region_id for item in expected_periodic}
    actual_periodic_regions = {
        region.semantic_region_ids[0]
        for region in resolved.execution_regions
        if region.periodic_annotation_id is not None
        and len(region.semantic_region_ids) == 1
    }
    if expected_periodic_regions != actual_periodic_regions:
        diagnostics.append(
            _error(
                "VNEXT_PERIODIC_BACKLINK_PROJECTION_MISMATCH",
                "execution-region periodic backlinks must equal the shared projection",
                expected_regions=tuple(sorted(expected_periodic_regions)),
                actual_regions=tuple(sorted(actual_periodic_regions)),
            )
        )
    if set(resolved.unresolved_periodic_loop_ids) != set(
        periodic_projection.unresolved_loop_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_PERIODIC_PROJECTION_MISMATCH",
                "unresolved periodic loops must equal the shared projection",
                expected_ids=periodic_projection.unresolved_loop_ids,
                actual_ids=resolved.unresolved_periodic_loop_ids,
            )
        )
    bindings = {item.id for item in resolved.bindings}
    if collisions := tuple(sorted(candidate_bindings & bindings)):
        diagnostics.append(
            _error(
                "VNEXT_BINDING_ID_LAYER_COLLISION",
                "overlay candidates and accepted bindings require distinct IDs",
                binding_ids=collisions,
            )
        )
    compiled_constraint_ids = () if constraints is None else (constraints.id,)
    evidence_ids = (
        semantic_facts
        | derived
        | grouping_evidence
        | physical
        | candidate_bindings
        | hints
        | set(compiled_constraint_ids)
    )
    for label, values in (
        ("phase", tuple(item.id for item in resolved.phases)),
        ("actor", tuple(item.id for item in resolved.actors)),
        ("dependency", tuple(item.id for item in resolved.dependencies)),
        ("state", tuple(item.id for item in resolved.states)),
        ("carry", tuple(item.id for item in resolved.carries)),
        ("pipeline_buffer", tuple(item.id for item in resolved.pipeline_buffers)),
        ("resource_order", tuple(item.id for item in resolved.resource_orders)),
        (
            "compiled_constraint_witness",
            tuple(item.id for item in resolved.compiled_constraint_witnesses),
        ),
        ("binding", tuple(item.id for item in resolved.bindings)),
    ):
        if duplicate := _duplicate_ids(values):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_RESOLVED_ID",
                    f"resolved {label} ids are not unique",
                    kind=label,
                    ids=duplicate,
                )
            )
    for actor in resolved.actors:
        check(actor.id, "actor_binding", actor.binding_ids, bindings)
        for binding_id in actor.binding_ids:
            binding = next(
                (item for item in resolved.bindings if item.id == binding_id), None
            )
            if binding is not None and binding.scope != "actor":
                diagnostics.append(
                    _error(
                        "VNEXT_ACTOR_BINDING_SCOPE_MISMATCH",
                        "resolved actor may consume only actor-scope bindings",
                        actor_id=actor.id,
                        binding_id=binding_id,
                    )
                )
    actions_by_id = {item.id: item for item in bundle.candidate_actions}
    bindings_by_id = {item.id: item for item in resolved.bindings}
    action_thread_assignments = (
        {} if constraints is None else dict(constraints.action_thread_group_assignments)
    )
    from .actor_projector import project_phase_actor_bindings

    actor_binding_projection = {
        item.phase_id: item
        for item in project_phase_actor_bindings(
            bundle,
            resolved.phases,
            tuple(item for item in resolved.bindings if item.scope == "actor"),
        )
    }
    from .phase_projector import project_phase_origins

    phase_origin_projection = {
        item.phase_id: item.semantic_region_ids
        for item in project_phase_origins(bundle, resolved.phases)
    }
    for phase in resolved.phases:
        check(phase.id, "phase_actor", (phase.actor_id,), actor_ids)
        check(phase.id, "phase_region", phase.semantic_region_ids, regions)
        check(phase.id, "phase_action", phase.candidate_action_ids, actions)
        check(
            phase.id,
            "phase_physical",
            phase.physical_group_ids,
            set(overlay.schedulable_group_ids()) if overlay is not None else set(),
        )
        check(phase.id, "phase_binding", phase.binding_ids, bindings)
        check(
            phase.id,
            "phase_grouping_evidence",
            phase.grouping_evidence_ids,
            grouping_evidence,
        )
        if phase.semantic_region_ids != phase_origin_projection[phase.id]:
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_SEMANTIC_ORIGIN_MISMATCH",
                    "phase semantic regions must equal its candidate-action projection",
                    phase_id=phase.id,
                    expected_region_ids=phase_origin_projection[phase.id],
                    actual_region_ids=phase.semantic_region_ids,
                )
            )
        selected_actor = actors_by_id.get(phase.actor_id)
        selected_actor_bindings = tuple(
            bindings_by_id[item]
            for item in (() if selected_actor is None else selected_actor.binding_ids)
            if item in bindings_by_id and bindings_by_id[item].scope == "actor"
        )
        expected_actor = actor_binding_projection[phase.id]
        selected_actor_binding_ids = {item.id for item in selected_actor_bindings}
        # Historical source-only bundles can leave phases generic. A claimed
        # source actor, however, must match the shared semantic proof exactly;
        # it is not a fabricated semantic-to-physical binding.
        historical_unassigned = (
            expected_actor.source_actor_id is not None
            and phase.actor_id == "actor:generic"
            and selected_actor is not None and selected_actor.role == "generic"
            and not selected_actor_binding_ids
        )
        proved_source_actor = (
            expected_actor.source_actor_id is not None
            and phase.actor_id == expected_actor.source_actor_id
            and not selected_actor_binding_ids
        )
        if (selected_actor is not None and selected_actor.role != expected_actor.role
                and not historical_unassigned):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_ACTOR_ROLE_MISMATCH",
                    "phase actor role must equal the shared actor projection",
                    phase_id=phase.id,
                    actor_id=selected_actor.id,
                    expected_role=expected_actor.role,
                    actual_role=selected_actor.role,
                )
            )
        if expected_actor.binding_id is not None and selected_actor_binding_ids != {
            expected_actor.binding_id
        }:
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_ACTOR_PROJECTION_MISMATCH",
                    "phase actor must preserve the unique binding selected by the shared projector",
                    phase_id=phase.id,
                    expected_binding_id=expected_actor.binding_id,
                    actual_binding_ids=tuple(sorted(selected_actor_binding_ids)),
                )
            )
        if expected_actor.binding_id is None and selected_actor_binding_ids:
            diagnostics.append(
                _error(
                    "VNEXT_NONCANONICAL_PHASE_ACTOR",
                    "phase without a unique applicable actor binding must use the generic actor",
                    phase_id=phase.id,
                    actual_binding_ids=tuple(sorted(selected_actor_binding_ids)),
                )
            )
        if expected_actor.ambiguous:
            if resolved.coverage_state == "complete":
                diagnostics.append(
                    _error(
                        "VNEXT_FALSE_COMPLETE_ACTOR_PROJECTION",
                        "ambiguous phase actor projection requires partial coverage",
                        phase_id=phase.id,
                        binding_ids=expected_actor.applicable_binding_ids,
                    )
                )
            if "VNEXT_PHASE_ACTOR_AMBIGUOUS" not in {
                item.code for item in resolved.diagnostics
            }:
                diagnostics.append(
                    _error(
                        "VNEXT_ACTOR_DIAGNOSTIC_DROPPED",
                        "actor ambiguity must remain explicit in resolved diagnostics",
                        phase_id=phase.id,
                    )
                )
        if selected_actor_bindings:
            actor_semantic_regions = {
                item
                for binding in selected_actor_bindings
                for item in binding.semantic_fact_ids
                if item in regions
            }
            actor_physical_groups = {
                item
                for binding in selected_actor_bindings
                for item in binding.physical_group_ids
            }
            semantic_covers = bool(phase.semantic_region_ids) and all(
                any(
                    actor_region
                    in semantic_region_ancestors(tree.regions, phase_region)
                    for actor_region in actor_semantic_regions
                )
                for phase_region in phase.semantic_region_ids
            )
            assignment_covers = bool(phase.candidate_action_ids) and all(
                action_thread_assignments.get(action_id) in actor_physical_groups
                for action_id in phase.candidate_action_ids
            )
            explicit_covers = bool(phase.candidate_action_ids) and all(
                bool(
                    set(actions_by_id[action_id].candidate_actor_ids).intersection(
                        actor_semantic_regions
                    )
                )
                for action_id in phase.candidate_action_ids
                if action_id in actions_by_id
            )
            if not (semantic_covers or assignment_covers or explicit_covers):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_ACTOR_OWNERSHIP_MISMATCH",
                        "phase actor must cover every semantic origin or every explicit action assignment",
                        phase_id=phase.id,
                        actor_id=phase.actor_id,
                    )
                )
        elif (selected_actor is not None and selected_actor.role != "generic"
              and not proved_source_actor):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_ACTOR_WITHOUT_BINDING",
                    "non-generic phase actor requires an accepted binding or exact source-domain proof",
                    phase_id=phase.id,
                    actor_id=phase.actor_id,
                )
            )
        for binding_id in phase.binding_ids:
            binding = bindings_by_id.get(binding_id)
            if binding is not None and binding.scope == "actor":
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_BINDING_SCOPE_MISMATCH",
                        "resolved phase cannot consume an actor-scope binding",
                        phase_id=phase.id,
                        binding_id=binding_id,
                    )
                )
        phase_bindings = tuple(
            bindings_by_id[item]
            for item in phase.binding_ids
            if item in bindings_by_id and bindings_by_id[item].scope != "actor"
        )
        phase_groupings = tuple(
            item
            for item in bundle.phase_grouping_evidence
            if item.id in phase.grouping_evidence_ids
        )
        if any(
            set(item.action_ids) != set(phase.candidate_action_ids)
            for item in phase_groupings
        ):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_GROUPING_ENDPOINT_MISMATCH",
                    "phase grouping evidence must describe exactly the phase actions",
                    phase_id=phase.id,
                )
            )
        if len(phase.candidate_action_ids) > 1:
            fused_binding = any(
                item.scope == "action"
                and item.kind == "fused"
                and item.confidence > 0.0
                and set(item.semantic_fact_ids) == set(phase.candidate_action_ids)
                for item in phase_bindings
            )
            if not phase_groupings and not fused_binding:
                diagnostics.append(
                    _error(
                        "VNEXT_MULTI_ACTION_PHASE_WITHOUT_GROUPING_EVIDENCE",
                        "multi-action phase requires grouping evidence or fused physical binding",
                        phase_id=phase.id,
                        action_ids=phase.candidate_action_ids,
                    )
                )
        if phase.candidate_action_ids and phase.physical_group_ids:
            action_binding_semantic = {
                item
                for binding in phase_bindings
                if binding.scope == "action"
                for item in binding.semantic_fact_ids
            }
            bound_physical = {
                item
                for binding in phase_bindings
                for item in binding.physical_group_ids
            }
            if missing := tuple(
                sorted(set(phase.candidate_action_ids) - action_binding_semantic)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_ACTION_WITHOUT_PHYSICAL_BINDING",
                        "each semantic action in a physical phase requires an action binding",
                        phase_id=phase.id,
                        action_ids=missing,
                    )
                )
            if missing := tuple(sorted(set(phase.physical_group_ids) - bound_physical)):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_PHYSICAL_WITHOUT_SEMANTIC_BINDING",
                        "each physical group in a semantic phase requires a phase binding",
                        phase_id=phase.id,
                        physical_group_ids=missing,
                    )
                )
        phase_action_objects = tuple(
            actions_by_id[item]
            for item in phase.candidate_action_ids
            if item in actions_by_id
        )
        allowed_phase_semantics = {
            "action": set(phase.candidate_action_ids),
            "access": {
                item for action in phase_action_objects for item in action.access_ids
            },
            "control": {
                item for action in phase_action_objects for item in action.control_ids
            },
            "region": set(phase.semantic_region_ids),
        }
        for binding in phase_bindings:
            if binding.scope in allowed_phase_semantics and not set(
                binding.semantic_fact_ids
            ).issubset(allowed_phase_semantics[binding.scope]):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_BINDING_SEMANTIC_MISMATCH",
                        "phase binding semantic endpoints must belong to the phase",
                        phase_id=phase.id,
                        binding_id=binding.id,
                    )
                )
            phase_physical_ids = set(phase.physical_group_ids)
            binding_physical_ids = set(binding.physical_group_ids)
            physical_relation_valid = (
                bool(phase_physical_ids)
                and phase_physical_ids.issubset(binding_physical_ids)
                if binding.kind == "split"
                else binding_physical_ids.issubset(phase_physical_ids)
            )
            if not physical_relation_valid:
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_BINDING_PHYSICAL_MISMATCH",
                        "exact/fused binding endpoints must belong to one phase; "
                        "a split phase must own a non-empty endpoint subset",
                        phase_id=phase.id,
                        binding_id=binding.id,
                    )
                )
    for binding in resolved.bindings:
        if binding.kind not in {"exact", "split", "fused"}:
            diagnostics.append(
                _error(
                    "VNEXT_UNACCEPTED_BINDING_IN_RESOLVED_GRAPH",
                    "resolved graph may contain only accepted exact/split/fused bindings",
                    binding_id=binding.id,
                    binding_kind=binding.kind,
                )
            )
        elif binding.confidence <= 0.0:
            diagnostics.append(
                _error(
                    "VNEXT_NONPOSITIVE_ACCEPTED_BINDING_CONFIDENCE",
                    "accepted exact/split/fused binding requires positive confidence",
                    binding_id=binding.id,
                )
            )
        expected_kind = (
            "exact"
            if len(binding.semantic_fact_ids) == len(binding.physical_group_ids) == 1
            else "split"
            if len(binding.semantic_fact_ids) == 1
            and len(binding.physical_group_ids) > 1
            else "fused"
            if len(binding.semantic_fact_ids) > 1
            and len(binding.physical_group_ids) == 1
            else None
        )
        if binding.kind != expected_kind:
            diagnostics.append(
                _error(
                    "VNEXT_BINDING_KIND_ENDPOINT_ARITY_MISMATCH",
                    "accepted binding kind must match its independently proven endpoint arity",
                    binding_id=binding.id,
                    binding_kind=binding.kind,
                    expected_kind=expected_kind,
                )
            )
        check(
            binding.id,
            "resolved_binding_semantic",
            binding.semantic_fact_ids,
            semantic_targets_for_scope(binding.scope),
        )
        check(
            binding.id,
            "resolved_binding_physical",
            binding.physical_group_ids,
            physical_targets_for_scope(binding.scope),
        )
        check(
            binding.id,
            "resolved_binding_evidence",
            binding.evidence_ids,
            evidence_ids,
        )
        if not 0.0 <= binding.confidence <= 1.0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_BINDING_CONFIDENCE",
                    "resolved binding confidence must be in [0, 1]",
                    binding_id=binding.id,
                )
            )
        if binding.source.kind != "compiled_fact" or not binding.evidence_ids:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PHYSICAL_PROVENANCE",
                    "resolved binding requires resolver provenance and input evidence",
                    binding_id=binding.id,
                    source_kind=binding.source.kind,
                )
            )
        cited_candidate_ids = set(binding.evidence_ids) & candidate_bindings
        if not cited_candidate_ids:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_BINDING_WITHOUT_CANDIDATE",
                    "accepted binding must cite at least one overlay binding candidate",
                    binding_id=binding.id,
                )
            )
        elif overlay is not None:
            candidates_by_id = {item.id: item for item in overlay.binding_candidates}
            cited = tuple(candidates_by_id[item] for item in cited_candidate_ids)
            if any(
                item.kind != "candidate" or item.confidence <= 0.0 for item in cited
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_ACCEPTED_BINDING_FROM_UNKNOWN_CANDIDATE",
                        "accepted binding may cite only positive binding candidates",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
            semantic_union = {
                fact_id for item in cited for fact_id in item.semantic_fact_ids
            }
            physical_union = {
                fact_id for item in cited for fact_id in item.physical_group_ids
            }
            if any(item.scope != binding.scope for item in cited):
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_CANDIDATE_SCOPE_MISMATCH",
                        "accepted binding scope must match every cited candidate",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
            if semantic_union != set(
                binding.semantic_fact_ids
            ) or physical_union != set(binding.physical_group_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_CANDIDATE_ENDPOINT_MISMATCH",
                        "accepted binding endpoints must equal the union of cited candidates",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
            if not any(
                set(item.semantic_fact_ids) == set(binding.semantic_fact_ids)
                and set(item.physical_group_ids) == set(binding.physical_group_ids)
                for item in cited
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_JOINT_WITNESS_MISSING",
                        "accepted binding requires one candidate that independently proves its full relation",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
    physical_groups = (
        set(overlay.schedulable_group_ids()) if overlay is not None else set()
    )
    for region in resolved.execution_regions:
        check(
            region.id,
            "resolved_region_physical",
            region.physical_group_ids,
            physical_groups,
        )
    phases_by_id = {item.id: item for item in resolved.phases}
    explicit_dependencies_by_id = {item.id: item for item in tree.explicit_dependencies}
    derived_dependencies_by_id = {
        item.id: item.payload
        for item in bundle.derived_evidence
        if type(item.payload) is DependencyDerivationEvidence
    }
    accesses_by_id = {item.id: item for item in tree.accesses}
    buffers_by_id = {item.id: item for item in tree.buffers}
    from .branch_partition import infer_warp_specialized_partitions

    thread_partitions = infer_warp_specialized_partitions(tree)

    def access_thread_owners(region_ids: tuple[str, ...]) -> set[str]:
        return {
            p.actor_key for region_id in region_ids for p in thread_partitions
            if p.region_id in semantic_region_ancestors(tree.regions, region_id)
        }
    candidate_action_order = {
        item.id: index for index, item in enumerate(bundle.candidate_actions)
    }
    candidate_actions_by_access: dict[str, tuple[object, ...]] = {
        access.id: tuple(
            action
            for action in bundle.candidate_actions
            if access.id in action.access_ids
        )
        for access in tree.accesses
    }
    from .access_relations import AccessRelationIndex, AccessUseIndex

    access_uses = AccessUseIndex(tree)
    access_region_ids = {a.id: access_uses.regions(a.id) for a in tree.accesses}
    access_relations = AccessRelationIndex(tree, access_uses)
    controls_by_id = {item.id: item for item in tree.controls}
    physical_controls_by_id = (
        {item.id: item for item in overlay.control_groups}
        if overlay is not None
        else {}
    )

    def phase_semantic_ids(phase_id: str) -> set[str]:
        phase = phases_by_id.get(phase_id)
        if phase is None:
            return set()
        # Ownership is intentionally narrower than PhaseFactView relevance:
        # referenced buffers/expressions and enclosing context are not owners.
        from .phase_facts import direct_phase_semantic_ids

        return set(direct_phase_semantic_ids(bundle, phase))

    def access_dependency_is_proven(dependency: ResolvedDependency) -> bool:
        if dependency.kind == "loop_carried":
            return False
        evidence_accesses = tuple(
            accesses_by_id[item]
            for item in dependency.evidence_ids
            if item in accesses_by_id
        )
        if not evidence_accesses:
            return False
        source_ids = phase_semantic_ids(dependency.source_phase_id)
        target_ids = phase_semantic_ids(dependency.target_phase_id)
        source_accesses = tuple(
            item for item in evidence_accesses if item.id in source_ids
        )
        target_accesses = tuple(
            item for item in evidence_accesses if item.id in target_ids
        )
        if not source_accesses or not target_accesses:
            return False
        source_modes: set[str]
        target_modes: set[str]
        if dependency.kind == "read_after_write":
            source_modes = {"write", "read_write", "atomic"}
            target_modes = {"read", "read_write", "atomic"}
        elif dependency.kind == "write_after_read":
            source_modes = {"read", "read_write", "atomic"}
            target_modes = {"write", "read_write", "atomic"}
        elif dependency.kind == "write_after_write":
            source_modes = target_modes = {"write", "read_write", "atomic"}
        else:
            return False

        def access_order_is_proven(source: object, target: object) -> bool:
            source_regions = access_region_ids[source.id]
            target_regions = access_region_ids[target.id]
            buffer = buffers_by_id.get(source.buffer_id)
            source_owners = access_thread_owners(source_regions)
            target_owners = access_thread_owners(target_regions)
            if (
                buffer is not None
                and buffer.scope in {"shared", "dynamic_shared", "tensor_memory"}
                and source.access_kind in {"write", "read_write", "atomic"}
                and target.access_kind in {"read", "read_write", "atomic"}
                and len(source_owners) == len(target_owners) == 1
                and source_owners != target_owners
            ):
                return True
            if len(source_regions) == 1 and len(target_regions) == 1:
                if semantic_region_precedes(
                    tree.regions, source_regions[0], target_regions[0]
                ):
                    return True
                source_ancestors = semantic_region_ancestors(
                    tree.regions, source_regions[0]
                )
                target_ancestors = semantic_region_ancestors(
                    tree.regions, target_regions[0]
                )
                if (
                    source_regions[0] in target_ancestors
                    or target_regions[0] in source_ancestors
                ):
                    preorder = semantic_region_preorder(
                        tree.regions, tree.root_region_id
                    )
                    source_index = preorder.get(source_regions[0])
                    target_index = preorder.get(target_regions[0])
                    if (
                        source_index is not None
                        and target_index is not None
                        and source_index != target_index
                    ):
                        return source_index < target_index
                return False
            # Some access facts are deliberately shared by several semantic
            # operations, so they have no unique region owner.  Candidate
            # actions retain the exact imperative TIR visitor order and their
            # direct phase ownership.  This is the same fallback proof used by
            # dependency_projector; keeping it here makes the postcondition
            # validate the projector's single source of truth.
            source_actions = tuple(
                action
                for action in candidate_actions_by_access[source.id]
                if action.id
                in (() if source_phase is None else source_phase.candidate_action_ids)
            )
            target_actions = tuple(
                action
                for action in candidate_actions_by_access[target.id]
                if action.id
                in (() if target_phase is None else target_phase.candidate_action_ids)
            )
            return any(
                candidate_action_order[left.id] < candidate_action_order[right.id]
                for left in source_actions
                for right in target_actions
            )

        return any(
            source.buffer_id == target.buffer_id
            and access_relations.compare(source.id, target.id).relation != "disjoint"
            and source.access_kind in source_modes
            and target.access_kind in target_modes
            and access_order_is_proven(source, target)
            for source in source_accesses
            for target in target_accesses
        )

    semantic_control_kinds = {
        "barrier": {"barrier", "control"},
        "sync": {"barrier", "control"},
        "token": {"token", "control"},
        "commit": {"token", "control", "program_order"},
        "wait": {"token", "control", "program_order"},
        "fence": {"control", "program_order"},
        "conditional_branch": {"control", "program_order"},
        "persistent_break": {"control", "program_order"},
        "loop_control": {"control", "program_order"},
        "unknown_control": set(),
    }
    physical_control_kinds = {
        "barrier": {"barrier", "control"},
        "sync": {"barrier", "control"},
        "token": {"token", "control"},
        "commit": {"token", "control", "program_order"},
        "wait": {"token", "control", "program_order"},
        "fence": {"control", "program_order"},
        "branch": {"control", "program_order"},
        "loop": {"control", "program_order"},
    }
    execution_regions_by_id = {item.id: item for item in resolved.execution_regions}
    phase_region_owner = {
        phase_id: region.id
        for region in resolved.execution_regions
        for phase_id in region.phase_ids
    }

    def region_subtree_phase_ids(region_id: str) -> set[str]:
        result: set[str] = set()
        pending = [region_id]
        visited: set[str] = set()
        while pending:
            current_id = pending.pop()
            if current_id in visited:
                continue
            visited.add(current_id)
            current = execution_regions_by_id.get(current_id)
            if current is None:
                continue
            result.update(current.phase_ids)
            pending.extend(current.child_ids)
        return result

    def region_subtree_physical_groups(region_id: str) -> set[str]:
        return {
            physical_id
            for phase_id in region_subtree_phase_ids(region_id)
            for physical_id in (
                ()
                if phases_by_id.get(phase_id) is None
                else phases_by_id[phase_id].physical_group_ids
            )
        }

    semantic_loop_region_ids = {item.region_id for item in tree.loops}
    physical_loop_group_ids = {
        item.id for item in physical_controls_by_id.values() if item.kind == "loop"
    }
    verified_loop_region_ids = {
        region.id
        for region in resolved.execution_regions
        if region.kind in {"loop", "periodic_loop", "persistent_loop"}
        and (
            set(region.semantic_region_ids) & semantic_loop_region_ids
            or (
                set(region.physical_group_ids)
                & physical_loop_group_ids
                & region_subtree_physical_groups(region.id)
            )
        )
    }
    for region in resolved.execution_regions:
        if (
            region.kind in {"loop", "periodic_loop", "persistent_loop"}
            and region.id not in verified_loop_region_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION",
                    "resolved loop region requires a semantic-loop region or compiled loop-control origin",
                    region_id=region.id,
                )
            )

    def enclosing_loop_regions(phase_id: str) -> set[str]:
        result: set[str] = set()
        current_id = phase_region_owner.get(phase_id)
        visited: set[str] = set()
        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            region = execution_regions_by_id.get(current_id)
            if region is None:
                break
            if region.id in verified_loop_region_ids:
                result.add(region.id)
            current_id = region.parent_id
        return result

    for dependency in resolved.dependencies:
        check(
            dependency.id,
            "dependency_phase",
            (dependency.source_phase_id, dependency.target_phase_id),
            phase_ids,
        )
        check(
            dependency.id, "dependency_evidence", dependency.evidence_ids, evidence_ids
        )
        source_semantics = phase_semantic_ids(dependency.source_phase_id)
        target_semantics = phase_semantic_ids(dependency.target_phase_id)
        source_phase = phases_by_id.get(dependency.source_phase_id)
        target_phase = phases_by_id.get(dependency.target_phase_id)
        source_physical = set(
            () if source_phase is None else source_phase.physical_group_ids
        )
        target_physical = set(
            () if target_phase is None else target_phase.physical_group_ids
        )
        proof_ids = set(
            explicit_dependencies_by_id
            | derived_dependencies_by_id
            | accesses_by_id
            | controls_by_id
            | physical_controls_by_id
        )
        invalid_proof_ids = set(dependency.evidence_ids) - proof_ids
        proof_valid = False
        for evidence_id in dependency.evidence_ids:
            explicit = explicit_dependencies_by_id.get(evidence_id)
            if explicit is not None and (
                explicit.kind == dependency.kind
                and explicit.iteration_distance == dependency.iteration_distance
                and explicit.source_fact_id in source_semantics
                and explicit.target_fact_id in target_semantics
            ):
                proof_valid = True
            derived_dependency = derived_dependencies_by_id.get(evidence_id)
            if derived_dependency is not None and (
                derived_dependency.status == "exact"
                and derived_dependency.dependency_kind == dependency.kind
                and derived_dependency.iteration_distance
                == dependency.iteration_distance
                and set(derived_dependency.source_fact_ids).issubset(source_semantics)
                and set(derived_dependency.target_fact_ids).issubset(target_semantics)
            ):
                proof_valid = True
            control = controls_by_id.get(evidence_id)
            if control is not None and (
                dependency.kind in semantic_control_kinds[control.kind]
                and (
                    (
                        control.id in source_semantics
                        and bool(set(control.paired_control_ids) & target_semantics)
                    )
                    or (
                        control.id in target_semantics
                        and bool(set(control.paired_control_ids) & source_semantics)
                    )
                )
            ):
                proof_valid = True
            physical_control = physical_controls_by_id.get(evidence_id)
            if physical_control is not None and (
                dependency.kind in physical_control_kinds[physical_control.kind]
                and physical_control.id in source_physical
                and any(
                    paired in target_physical
                    for paired in physical_control.paired_group_ids
                )
            ):
                proof_valid = True
        proof_valid = proof_valid or access_dependency_is_proven(dependency)
        if dependency.kind == "loop_carried" and not (
            enclosing_loop_regions(dependency.source_phase_id)
            & enclosing_loop_regions(dependency.target_phase_id)
        ):
            proof_valid = False
        if invalid_proof_ids or not proof_valid:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_DEPENDENCY_PROOF",
                    "dependency evidence must prove kind, endpoints, phases, and distance",
                    dependency_id=dependency.id,
                    invalid_evidence_ids=tuple(sorted(invalid_proof_ids)),
                )
            )
    typed_dependency_evidence_ids = set(explicit_dependencies_by_id) | set(
        derived_dependencies_by_id
    )
    resolved_typed_dependency_evidence_ids = {
        evidence_id
        for dependency in resolved.dependencies
        for evidence_id in dependency.evidence_ids
        if evidence_id in typed_dependency_evidence_ids
    }
    unresolved_typed_dependency_evidence_ids = set(
        resolved.unresolved_dependency_evidence_ids
    )
    consumed_internal_dependency_evidence_ids = set(
        resolved.consumed_internal_dependency_evidence_ids
    )
    if overlap := tuple(
        sorted(
            resolved_typed_dependency_evidence_ids
            & unresolved_typed_dependency_evidence_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_DEPENDENCY_RESOLUTION_OVERLAP",
                "typed dependency evidence cannot be both resolved and unresolved",
                dependency_evidence_ids=overlap,
            )
        )
    if overlap := tuple(
        sorted(
            consumed_internal_dependency_evidence_ids
            & (
                resolved_typed_dependency_evidence_ids
                | unresolved_typed_dependency_evidence_ids
            )
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_INTERNAL_DEPENDENCY_RESOLUTION_OVERLAP",
                "internal dependency evidence cannot also be resolved or unresolved",
                dependency_evidence_ids=overlap,
            )
        )
    if missing := tuple(
        sorted(
            typed_dependency_evidence_ids
            - resolved_typed_dependency_evidence_ids
            - consumed_internal_dependency_evidence_ids
            - unresolved_typed_dependency_evidence_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_TYPED_DEPENDENCY",
                "every typed dependency must resolve to an edge or remain explicit",
                dependency_evidence_ids=missing,
            )
        )
    if extra := tuple(
        sorted(unresolved_typed_dependency_evidence_ids - typed_dependency_evidence_ids)
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_UNRESOLVED_DEPENDENCY",
                "unresolved dependency ids must reference typed dependency evidence",
                dependency_evidence_ids=extra,
            )
        )
    if extra := tuple(
        sorted(
            consumed_internal_dependency_evidence_ids - typed_dependency_evidence_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_INTERNAL_DEPENDENCY",
                "internal dependency ids must reference typed dependency evidence",
                dependency_evidence_ids=extra,
            )
        )
    for evidence_id in sorted(consumed_internal_dependency_evidence_ids):
        explicit = explicit_dependencies_by_id.get(evidence_id)
        derived_dependency = derived_dependencies_by_id.get(evidence_id)
        internal_proven = any(
            (
                explicit is not None
                and explicit.source_fact_id in phase_semantic_ids(phase_id)
                and explicit.target_fact_id in phase_semantic_ids(phase_id)
            )
            or (
                derived_dependency is not None
                and derived_dependency.status == "exact"
                and set(derived_dependency.source_fact_ids).issubset(
                    phase_semantic_ids(phase_id)
                )
                and set(derived_dependency.target_fact_ids).issubset(
                    phase_semantic_ids(phase_id)
                )
            )
            for phase_id in phase_ids
        )
        if not internal_proven:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_INTERNAL_DEPENDENCY_PROOF",
                    "internal dependency endpoints must share a direct phase owner",
                    dependency_evidence_id=evidence_id,
                )
            )
    # Re-run the one shared, pure dependency projector as a postcondition.
    # Existing-edge proof alone is insufficient: without this conservation
    # check a consumer could delete a required RAW/control edge and still
    # present a structurally valid, falsely complete graph.
    from .dependency_projector import project_dependencies, project_pipeline_buffers

    dependency_projection = project_dependencies(bundle, resolved.phases)
    required_dependencies = dependency_projection.dependencies
    required_dependency_diagnostics = dependency_projection.diagnostics
    required_internal_dependency_ids = (
        dependency_projection.consumed_internal_evidence_ids
    )
    required_unresolved_dependency_ids = dependency_projection.unresolved_evidence_ids

    def dependency_signature(item: object) -> tuple[object, ...]:
        return (
            item.source_phase_id,
            item.target_phase_id,
            item.kind,
            item.iteration_distance,
            tuple(sorted(item.evidence_ids)),
        )

    required_dependency_counts = Counter(
        dependency_signature(item) for item in required_dependencies
    )
    actual_dependency_counts = Counter(
        dependency_signature(item) for item in resolved.dependencies
    )
    missing_required_edges = tuple(
        (signature, count)
        for signature, count in (
            required_dependency_counts - actual_dependency_counts
        ).items()
    )
    if missing_required_edges:
        diagnostics.append(
            _error(
                "VNEXT_REQUIRED_DEPENDENCY_DROPPED",
                "resolved graph must conserve every dependency proven by the shared projector",
                dependency_edges=missing_required_edges,
            )
        )
    unexpected_dependency_edges = tuple(
        (signature, count)
        for signature, count in (
            actual_dependency_counts - required_dependency_counts
        ).items()
    )
    if unexpected_dependency_edges:
        diagnostics.append(
            _error(
                "VNEXT_NONCANONICAL_DEPENDENCY_SET",
                "resolved dependencies must equal the canonical shared projection",
                dependency_edges=unexpected_dependency_edges,
            )
        )
    if set(required_internal_dependency_ids) != set(
        resolved.consumed_internal_dependency_evidence_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_INTERNAL_DEPENDENCY_PROJECTION_MISMATCH",
                "internal dependency accounting must match the shared projector",
                expected_ids=required_internal_dependency_ids,
                actual_ids=resolved.consumed_internal_dependency_evidence_ids,
            )
        )
    if set(required_unresolved_dependency_ids) != set(
        resolved.unresolved_dependency_evidence_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_DEPENDENCY_PROJECTION_MISMATCH",
                "unresolved dependency accounting must match the shared projector",
                expected_ids=required_unresolved_dependency_ids,
                actual_ids=resolved.unresolved_dependency_evidence_ids,
            )
        )
    required_diagnostic_codes = {item.code for item in required_dependency_diagnostics}
    actual_diagnostic_codes = {item.code for item in resolved.diagnostics}
    if missing_codes := tuple(
        sorted(required_diagnostic_codes - actual_diagnostic_codes)
    ):
        diagnostics.append(
            _error(
                "VNEXT_DEPENDENCY_DIAGNOSTIC_DROPPED",
                "dependency projection diagnostics must remain auditable",
                diagnostic_codes=missing_codes,
            )
        )
    if resolved.coverage_state == "complete" and required_dependency_diagnostics:
        diagnostics.append(
            _error(
                "VNEXT_FALSE_COMPLETE_DEPENDENCY_PROJECTION",
                "resolved coverage cannot be complete while dependency projection has unresolved relations",
                diagnostic_codes=tuple(
                    sorted(item.code for item in required_dependency_diagnostics)
                ),
            )
        )
    zero_distance_adjacency: dict[str, set[str]] = {
        phase_id: set() for phase_id in phase_ids
    }
    zero_distance_indegree = {phase_id: 0 for phase_id in phase_ids}
    for dependency in resolved.dependencies:
        if (
            dependency.iteration_distance != 0
            or dependency.source_phase_id not in phase_ids
            or dependency.target_phase_id not in phase_ids
            or dependency.target_phase_id
            in zero_distance_adjacency[dependency.source_phase_id]
        ):
            continue
        zero_distance_adjacency[dependency.source_phase_id].add(
            dependency.target_phase_id
        )
        zero_distance_indegree[dependency.target_phase_id] += 1
    ready = [
        phase_id for phase_id, degree in zero_distance_indegree.items() if degree == 0
    ]
    visited_count = 0
    while ready:
        phase_id = ready.pop()
        visited_count += 1
        for target_id in zero_distance_adjacency[phase_id]:
            zero_distance_indegree[target_id] -= 1
            if zero_distance_indegree[target_id] == 0:
                ready.append(target_id)
    if visited_count != len(phase_ids):
        diagnostics.append(
            _error(
                "VNEXT_ZERO_DISTANCE_DEPENDENCY_CYCLE",
                "same-iteration resolved dependency graph must be acyclic",
                phase_ids=tuple(
                    sorted(
                        phase_id
                        for phase_id, degree in zero_distance_indegree.items()
                        if degree > 0
                    )
                ),
            )
        )
    execution_region_ids = {item.id for item in resolved.execution_regions}
    state_ids = {item.id for item in resolved.states}
    buffers = {item.id for item in tree.buffers}
    dependency_ids = {item.id for item in resolved.dependencies}
    dependencies_by_id = {item.id: item for item in resolved.dependencies}
    semantic_carries_by_id = {item.id: item for item in tree.carries}
    semantic_loops_by_id = {item.id: item for item in tree.loops}
    derived_states_by_id = {
        item.id: item.payload
        for item in bundle.derived_evidence
        if type(item.payload) is StateDerivationEvidence
    }
    for state in resolved.states:
        check(state.id, "state_region", (state.region_id,), execution_region_ids)
        check(state.id, "state_phase", state.phase_ids, phase_ids)
        check(state.id, "state_semantic", state.semantic_fact_ids, semantic_facts)
        check(state.id, "state_evidence", state.evidence_ids, evidence_ids)
        state_phase_semantics = {
            fact_id
            for phase_id in state.phase_ids
            for fact_id in phase_semantic_ids(phase_id)
        }
        if not set(state.semantic_fact_ids).issubset(state_phase_semantics):
            diagnostics.append(
                _error(
                    "VNEXT_STATE_PHASE_SEMANTIC_MISMATCH",
                    "resolved state facts must belong to its owning phases",
                    state_id=state.id,
                )
            )
        if not set(state.phase_ids).issubset(region_subtree_phase_ids(state.region_id)):
            diagnostics.append(
                _error(
                    "VNEXT_STATE_REGION_PHASE_MISMATCH",
                    "resolved state phases must belong to the state region subtree",
                    state_id=state.id,
                )
            )
        state_proven = False
        for evidence_id in state.evidence_ids:
            payload = derived_states_by_id.get(evidence_id)
            if (
                payload is not None
                and payload.status == "exact"
                and set(payload.state_access_ids) == set(state.semantic_fact_ids)
            ):
                common_state_loops = set.intersection(
                    *(enclosing_loop_regions(phase_id) for phase_id in state.phase_ids)
                )
                loop_binding_valid = all(
                    semantic_loop_id in semantic_loops_by_id
                    and any(
                        semantic_loops_by_id[semantic_loop_id].region_id
                        in execution_regions_by_id[region_id].semantic_region_ids
                        for region_id in common_state_loops
                    )
                    for semantic_loop_id in payload.semantic_loop_ids
                )
                if loop_binding_valid:
                    state_proven = True
            semantic_carry = semantic_carries_by_id.get(evidence_id)
            if semantic_carry is not None and set(
                semantic_carry.state_access_ids
            ) == set(state.semantic_fact_ids):
                semantic_loop = semantic_loops_by_id.get(semantic_carry.loop_id)
                common_state_loops = set.intersection(
                    *(enclosing_loop_regions(phase_id) for phase_id in state.phase_ids)
                )
                if semantic_loop is not None and any(
                    semantic_loop.region_id
                    in execution_regions_by_id[region_id].semantic_region_ids
                    for region_id in common_state_loops
                ):
                    state_proven = True
        if not state_proven:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_STATE_PROOF",
                    "resolved state requires typed state-derivation or semantic-carry proof",
                    state_id=state.id,
                )
            )
    from .state_projector import project_derived_states

    state_projection = project_derived_states(bundle, resolved.phases)
    resolved_derived_state_ids = {
        evidence_id
        for state in resolved.states
        for evidence_id in state.evidence_ids
        if evidence_id in derived_states_by_id
    }
    unresolved_derived_state_ids = set(resolved.unresolved_state_evidence_ids)
    if overlap := tuple(
        sorted(resolved_derived_state_ids & unresolved_derived_state_ids)
    ):
        diagnostics.append(
            _error(
                "VNEXT_STATE_EVIDENCE_RESOLUTION_OVERLAP",
                "derived state evidence cannot be both resolved and unresolved",
                evidence_ids=overlap,
            )
        )
    expected_resolved_state_ids = {item.evidence_id for item in state_projection.states}
    if resolved_derived_state_ids != expected_resolved_state_ids:
        diagnostics.append(
            _error(
                "VNEXT_DERIVED_STATE_PROJECTION_MISMATCH",
                "resolved derived-state evidence must equal the shared projection",
                expected_ids=tuple(sorted(expected_resolved_state_ids)),
                actual_ids=tuple(sorted(resolved_derived_state_ids)),
            )
        )
    if unresolved_derived_state_ids != set(state_projection.unresolved_evidence_ids):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_STATE_PROJECTION_MISMATCH",
                "unresolved state evidence must equal the shared projection",
                expected_ids=state_projection.unresolved_evidence_ids,
                actual_ids=resolved.unresolved_state_evidence_ids,
            )
        )
    for projected in state_projection.states:
        expected_region = unique_semantic_owner.get(projected.semantic_region_id)
        matches = tuple(
            state
            for state in resolved.states
            if projected.evidence_id in state.evidence_ids
            and expected_region is not None
            and state.region_id == expected_region.id
            and set(state.phase_ids) == set(projected.phase_ids)
            and set(state.semantic_fact_ids) == set(projected.semantic_fact_ids)
        )
        if len(matches) != 1:
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_STATE_ENDPOINT_MISMATCH",
                    "derived state evidence must map to one state with canonical region, phases, and accesses",
                    evidence_id=projected.evidence_id,
                )
            )
    for carry in resolved.carries:
        check(carry.id, "carry_state", (carry.state_id,), state_ids)
        check(
            carry.id,
            "carry_phase",
            (carry.source_phase_id, carry.target_phase_id),
            phase_ids,
        )
        check(
            carry.id,
            "carry_evidence",
            carry.evidence_ids,
            evidence_ids | dependency_ids,
        )
        if carry.iteration_distance <= 0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_RESOLVED_CARRY_DISTANCE",
                    "resolved carry iteration distance must be positive",
                    carry_id=carry.id,
                )
            )
        state = next(
            (item for item in resolved.states if item.id == carry.state_id), None
        )
        if state is None or not {
            carry.source_phase_id,
            carry.target_phase_id,
        }.issubset(set(state.phase_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_CARRY_STATE_PHASE_MISMATCH",
                    "carry endpoints must belong to the referenced state phases",
                    carry_id=carry.id,
                )
            )
        carry_proven = False
        for evidence_id in carry.evidence_ids:
            semantic_carry = semantic_carries_by_id.get(evidence_id)
            semantic_loop = (
                None
                if semantic_carry is None
                else semantic_loops_by_id.get(semantic_carry.loop_id)
            )
            common_loop_regions = enclosing_loop_regions(
                carry.source_phase_id
            ) & enclosing_loop_regions(carry.target_phase_id)
            matching_resolved_loop = semantic_loop is not None and any(
                semantic_loop.region_id
                in execution_regions_by_id[region_id].semantic_region_ids
                for region_id in common_loop_regions
            )
            accesses_inside_semantic_loop = (
                semantic_loop is not None
                and semantic_carry is not None
                and all(
                    access_id in access_region_ids
                    and len(access_region_ids[access_id]) == 1
                    and region_is_within(
                        access_region_ids[access_id][0], semantic_loop.region_id
                    )
                    for access_id in semantic_carry.state_access_ids
                )
            )
            source_write_buffers = {
                accesses_by_id[access_id].buffer_id
                for access_id in (
                    () if semantic_carry is None else semantic_carry.state_access_ids
                )
                if access_id in accesses_by_id
                and access_id in phase_semantic_ids(carry.source_phase_id)
                and accesses_by_id[access_id].access_kind
                in {"write", "read_write", "atomic"}
            }
            target_read_buffers = {
                accesses_by_id[access_id].buffer_id
                for access_id in (
                    () if semantic_carry is None else semantic_carry.state_access_ids
                )
                if access_id in accesses_by_id
                and access_id in phase_semantic_ids(carry.target_phase_id)
                and accesses_by_id[access_id].access_kind
                in {"read", "read_write", "atomic"}
            }
            endpoint_accesses_match = bool(source_write_buffers & target_read_buffers)
            endpoint_controls_match = (
                semantic_carry is not None
                and (
                    semantic_carry.source_control_id is None
                    or semantic_carry.source_control_id
                    in phase_semantic_ids(carry.source_phase_id)
                )
                and (
                    semantic_carry.target_control_id is None
                    or semantic_carry.target_control_id
                    in phase_semantic_ids(carry.target_phase_id)
                )
            )
            if (
                semantic_carry is not None
                and state is not None
                and semantic_carry.iteration_distance == carry.iteration_distance
                and set(semantic_carry.state_access_ids).issubset(
                    set(state.semantic_fact_ids)
                )
                and matching_resolved_loop
                and accesses_inside_semantic_loop
                and endpoint_accesses_match
                and endpoint_controls_match
            ):
                carry_proven = True
        if not (
            carry_proven
            and enclosing_loop_regions(carry.source_phase_id)
            & enclosing_loop_regions(carry.target_phase_id)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_PROOF",
                    "resolved carry requires matching typed semantic state-carry proof in a verified loop",
                    carry_id=carry.id,
                )
            )
    unresolved_carry_ids = set(resolved.unresolved_carry_fact_ids)
    semantic_carry_ids = set(semantic_carries_by_id)
    resolved_carry_ids = {
        evidence_id
        for carry in resolved.carries
        for evidence_id in carry.evidence_ids
        if evidence_id in semantic_carry_ids
    }
    if overlap := tuple(sorted(resolved_carry_ids & unresolved_carry_ids)):
        diagnostics.append(
            _error(
                "VNEXT_CARRY_RESOLUTION_OVERLAP",
                "semantic carry cannot be both resolved and unresolved",
                carry_fact_ids=overlap,
            )
        )
    if missing := tuple(
        sorted(semantic_carry_ids - resolved_carry_ids - unresolved_carry_ids)
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_SEMANTIC_CARRY",
                "every semantic carry must resolve to edges or remain explicit",
                carry_fact_ids=missing,
            )
        )
    if extra := tuple(sorted(unresolved_carry_ids - semantic_carry_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_UNRESOLVED_CARRY",
                "unresolved carry ids must reference semantic carry facts",
                carry_fact_ids=extra,
            )
        )
    for semantic_carry_id in sorted(resolved_carry_ids):
        semantic_carry = semantic_carries_by_id[semantic_carry_id]
        related = tuple(
            carry
            for carry in resolved.carries
            if semantic_carry_id in carry.evidence_ids
        )
        covered_source_access_ids = {
            access_id
            for carry in related
            for access_id in semantic_carry.source_write_access_ids
            if access_id in phase_semantic_ids(carry.source_phase_id)
        }
        covered_target_access_ids = {
            access_id
            for carry in related
            for access_id in semantic_carry.target_read_access_ids
            if access_id in phase_semantic_ids(carry.target_phase_id)
        }
        if covered_source_access_ids != set(
            semantic_carry.source_write_access_ids
        ) or covered_target_access_ids != set(semantic_carry.target_read_access_ids):
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_CARRY_ENDPOINTS_DROPPED",
                    "resolved carry edges must conserve every typed source and target endpoint",
                    carry_fact_id=semantic_carry_id,
                    covered_source_access_ids=tuple(sorted(covered_source_access_ids)),
                    covered_target_access_ids=tuple(sorted(covered_target_access_ids)),
                )
            )
    from .state_projector import project_semantic_carries

    semantic_carry_projection = project_semantic_carries(bundle, resolved.phases)
    semantic_carry_fact_ids = {item.id for item in tree.carries}

    def expected_semantic_state_signature(item: object) -> tuple[object, ...]:
        return (
            item.carry_fact_id,
            item.semantic_region_id,
            tuple(item.phase_ids),
            tuple(item.semantic_fact_ids),
        )

    def actual_semantic_state_signatures(
        item: object,
    ) -> tuple[tuple[object, ...], ...]:
        owner = execution_regions_by_id.get(item.region_id)
        semantic_region_id = (
            owner.semantic_region_ids[0]
            if owner is not None and len(owner.semantic_region_ids) == 1
            else None
        )
        carry_evidence_ids = tuple(
            evidence_id
            for evidence_id in item.evidence_ids
            if evidence_id in semantic_carry_fact_ids
        )
        return tuple(
            (
                evidence_id,
                semantic_region_id,
                tuple(item.phase_ids),
                tuple(item.semantic_fact_ids),
            )
            for evidence_id in carry_evidence_ids
        )

    expected_semantic_state_counts = Counter(
        expected_semantic_state_signature(item)
        for item in semantic_carry_projection.states
    )
    actual_semantic_state_counts = Counter(
        signature
        for state in resolved.states
        for signature in actual_semantic_state_signatures(state)
    )
    if expected_semantic_state_counts != actual_semantic_state_counts:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_STATE_PROJECTION_MISMATCH",
                "semantic-carry-backed states must equal the shared projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_semantic_state_counts - actual_semantic_state_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_semantic_state_counts - expected_semantic_state_counts
                    ).items()
                ),
            )
        )
    states_by_id = {item.id: item for item in resolved.states}

    def semantic_carry_signature(
        carry_fact_id: str,
        source_phase_id: str,
        target_phase_id: str,
        iteration_distance: int,
        state_matches: bool,
    ) -> tuple[object, ...]:
        return (
            carry_fact_id,
            source_phase_id,
            target_phase_id,
            iteration_distance,
            state_matches,
        )

    expected_semantic_carry_counts = Counter(
        semantic_carry_signature(
            item.carry_fact_id,
            item.source_phase_id,
            item.target_phase_id,
            item.iteration_distance,
            True,
        )
        for item in semantic_carry_projection.carries
    )
    actual_semantic_carry_counts = Counter(
        semantic_carry_signature(
            evidence_id,
            carry.source_phase_id,
            carry.target_phase_id,
            carry.iteration_distance,
            evidence_id
            in getattr(states_by_id.get(carry.state_id), "evidence_ids", ()),
        )
        for carry in resolved.carries
        for evidence_id in carry.evidence_ids
        if evidence_id in semantic_carry_fact_ids
    )
    if expected_semantic_carry_counts != actual_semantic_carry_counts:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_CARRY_PROJECTION_MISMATCH",
                "semantic carry edges must equal the shared endpoint projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_semantic_carry_counts - actual_semantic_carry_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_semantic_carry_counts - expected_semantic_carry_counts
                    ).items()
                ),
            )
        )
    for buffer in resolved.pipeline_buffers:
        check(
            buffer.id, "pipeline_buffer_semantic", buffer.semantic_buffer_ids, buffers
        )
        check(
            buffer.id,
            "pipeline_buffer_phase",
            (*buffer.producer_phase_ids, *buffer.consumer_phase_ids),
            phase_ids,
        )
        check(buffer.id, "pipeline_buffer_evidence", buffer.evidence_ids, evidence_ids)
        evidence_accesses = tuple(
            accesses_by_id[item]
            for item in buffer.evidence_ids
            if item in accesses_by_id
        )
        producer_proven = all(
            any(
                access.buffer_id == buffer_id
                and access.id in phase_semantic_ids(phase_id)
                and access.access_kind in {"write", "read_write", "atomic"}
                for access in evidence_accesses
            )
            for phase_id in buffer.producer_phase_ids
            for buffer_id in buffer.semantic_buffer_ids
        )
        consumer_proven = all(
            any(
                access.buffer_id == buffer_id
                and access.id in phase_semantic_ids(phase_id)
                and access.access_kind in {"read", "read_write", "atomic"}
                for access in evidence_accesses
            )
            for phase_id in buffer.consumer_phase_ids
            for buffer_id in buffer.semantic_buffer_ids
        )
        if not producer_proven or not consumer_proven:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PIPELINE_BUFFER_PROOF",
                    "pipeline buffer evidence must prove producer writes and consumer reads",
                    pipeline_buffer_id=buffer.id,
                )
            )
    required_pipeline_buffers = project_pipeline_buffers(
        bundle, resolved.phases, resolved.dependencies
    )

    def pipeline_signature(item: object) -> tuple[object, ...]:
        return (
            tuple(sorted(item.semantic_buffer_ids)),
            tuple(sorted(item.producer_phase_ids)),
            tuple(sorted(item.consumer_phase_ids)),
            item.capacity,
            tuple(sorted(item.evidence_ids)),
        )

    required_pipeline_counts = Counter(
        pipeline_signature(item) for item in required_pipeline_buffers
    )
    actual_pipeline_counts = Counter(
        pipeline_signature(item) for item in resolved.pipeline_buffers
    )
    missing_pipeline_buffers = tuple(
        (signature, count)
        for signature, count in (
            required_pipeline_counts - actual_pipeline_counts
        ).items()
    )
    if missing_pipeline_buffers:
        diagnostics.append(
            _error(
                "VNEXT_REQUIRED_PIPELINE_BUFFER_DROPPED",
                "resolved graph must conserve every pipeline buffer proven by shared RAW projection",
                pipeline_buffers=missing_pipeline_buffers,
            )
        )
    unexpected_pipeline_buffers = tuple(
        (signature, count)
        for signature, count in (
            actual_pipeline_counts - required_pipeline_counts
        ).items()
    )
    if unexpected_pipeline_buffers:
        diagnostics.append(
            _error(
                "VNEXT_NONCANONICAL_PIPELINE_BUFFER_SET",
                "resolved pipeline buffers must equal the canonical shared projection",
                pipeline_buffers=unexpected_pipeline_buffers,
            )
        )
    for order in resolved.resource_orders:
        check(order.id, "resource_order_phase", order.phase_ids, phase_ids)
        check(order.id, "resource_order_evidence", order.evidence_ids, evidence_ids)
    from .hint_projector import project_graph_hints

    hint_projection = project_graph_hints(bundle, resolved.phases)

    def resource_order_signature(item: object) -> tuple[object, ...]:
        return (
            item.resource,
            tuple(item.phase_ids),
            item.policy,
            tuple(
                sorted(
                    (item.hint_id,) if hasattr(item, "hint_id") else item.evidence_ids
                )
            ),
        )

    required_resource_order_counts = Counter(
        resource_order_signature(item) for item in hint_projection.resource_orders
    )
    actual_resource_order_counts = Counter(
        resource_order_signature(item) for item in resolved.resource_orders
    )
    if required_resource_order_counts != actual_resource_order_counts:
        diagnostics.append(
            _error(
                "VNEXT_RESOURCE_ORDER_PROJECTION_MISMATCH",
                "resolved resource orders must equal the accepted-hint projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        required_resource_order_counts - actual_resource_order_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_resource_order_counts - required_resource_order_counts
                    ).items()
                ),
            )
        )
    if set(resolved.unresolved_graph_hint_ids) != set(
        hint_projection.unresolved_hint_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_GRAPH_HINT_PROJECTION_MISMATCH",
                "unresolved graph hints must equal the shared hint projection",
                expected_ids=hint_projection.unresolved_hint_ids,
                actual_ids=resolved.unresolved_graph_hint_ids,
            )
        )
    periodic_hint_evidence = {
        evidence_id
        for annotation in resolved.periodic_annotations
        for evidence_id in annotation.selection_evidence_ids
    }
    if missing := tuple(
        sorted(set(hint_projection.consumed_periodic_hint_ids) - periodic_hint_evidence)
    ):
        diagnostics.append(
            _error(
                "VNEXT_PERIODIC_HINT_DROPPED",
                "resolved periodic annotations must conserve applicable periodic hints",
                hint_ids=missing,
            )
        )
    phase_binding_owners = {
        binding_id: phase.id
        for phase in resolved.phases
        for binding_id in phase.binding_ids
    }
    actor_binding_owners = {
        binding_id: actor.id
        for actor in resolved.actors
        for binding_id in actor.binding_ids
    }
    phase_actor_ids = {phase.id: phase.actor_id for phase in resolved.phases}
    for witness in resolved.compiled_constraint_witnesses:
        check(
            witness.id,
            "compiled_witness_constraint",
            (witness.compiled_constraint_id,),
            set(compiled_constraint_ids),
        )
        check(witness.id, "compiled_witness_phase", witness.phase_ids, phase_ids)
        check(
            witness.id,
            "compiled_witness_dependency",
            witness.supporting_dependency_ids,
            dependency_ids,
        )
        check(
            witness.id,
            "compiled_witness_binding",
            witness.supporting_binding_ids,
            bindings,
        )
        witness_phase_ids = set(witness.phase_ids)
        for dependency_id in witness.supporting_dependency_ids:
            dependency = dependencies_by_id.get(dependency_id)
            if dependency is not None and not {
                dependency.source_phase_id,
                dependency.target_phase_id,
            }.issubset(witness_phase_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_WITNESS_DEPENDENCY_MISMATCH",
                        "witness dependencies must connect witness phases",
                        witness_id=witness.id,
                        dependency_id=dependency_id,
                    )
                )
        witness_actor_ids = {
            phase_actor_ids[item]
            for item in witness_phase_ids
            if item in phase_actor_ids
        }
        for binding_id in witness.supporting_binding_ids:
            if (
                phase_binding_owners.get(binding_id) not in witness_phase_ids
                and actor_binding_owners.get(binding_id) not in witness_actor_ids
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_WITNESS_BINDING_MISMATCH",
                        "witness bindings must belong to witness phases or actors",
                        witness_id=witness.id,
                        binding_id=binding_id,
                    )
                )
    if constraints is not None:
        constraint_witnesses = tuple(
            item
            for item in resolved.compiled_constraint_witnesses
            if constraints.id == item.compiled_constraint_id
        )
        unresolved_constraint = (
            constraints.id in resolved.unresolved_compiled_constraint_ids
        )
        if constraint_witnesses and unresolved_constraint:
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONSTRAINT_RESOLUTION_OVERLAP",
                    "compiled constraint cannot be both witnessed and unresolved",
                    constraint_id=constraints.id,
                )
            )
        if len(constraint_witnesses) != 1 and not unresolved_constraint:
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONSTRAINT_NOT_RESOLVED",
                    "compiled schedule constraints require exactly one resolved witness",
                    constraint_id=constraints.id,
                    witness_count=len(constraint_witnesses),
                )
            )
        if len(constraint_witnesses) == 1:
            witness = constraint_witnesses[0]
            constrained_inputs = set(
                constraints.ordered_input_ids or constraints.best_effort_input_ids
            )
            assigned_thread_groups = {
                thread_group_id
                for _, thread_group_id in constraints.action_thread_group_assignments
            }
            relevant_binding_support = any(
                binding_id in bindings_by_id
                and bool(
                    constrained_inputs.intersection(
                        {
                            *bindings_by_id[binding_id].semantic_fact_ids,
                            *bindings_by_id[binding_id].physical_group_ids,
                        }
                    )
                    or assigned_thread_groups.intersection(
                        bindings_by_id[binding_id].physical_group_ids
                    )
                )
                for binding_id in witness.supporting_binding_ids
            )
            direct_physical_support = bool(constrained_inputs) and all(
                input_id in physical_group_ids
                and sum(
                    input_id in phase.physical_group_ids for phase in resolved.phases
                )
                == 1
                for input_id in constrained_inputs
            )
            if (
                not witness.supporting_dependency_ids
                and not relevant_binding_support
                and not direct_physical_support
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_WITNESS_UNRELATED_SUPPORT",
                        "compiled witness support must trace to constrained inputs "
                        "through dependencies, bindings, or direct physical phase ownership",
                        constraint_id=constraints.id,
                        witness_id=witness.id,
                    )
                )
        if constraints.order_policy == "fixed" and not unresolved_constraint:
            ordered_phases: list[str] = []
            for input_id in constraints.ordered_input_ids:
                owners = tuple(
                    phase.id
                    for phase in resolved.phases
                    if input_id in phase.candidate_action_ids
                    or input_id in phase.physical_group_ids
                )
                if len(owners) != 1:
                    diagnostics.append(
                        _error(
                            "VNEXT_COMPILED_INPUT_PHASE_AMBIGUOUS",
                            "each fixed compiled input must map to exactly one phase",
                            constraint_id=constraints.id,
                            input_id=input_id,
                            phase_ids=owners,
                        )
                    )
                    continue
                if not ordered_phases or ordered_phases[-1] != owners[0]:
                    ordered_phases.append(owners[0])
            if len(constraint_witnesses) == 1 and (
                constraint_witnesses[0].outcome != "preserved"
                or constraint_witnesses[0].phase_ids != tuple(ordered_phases)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_FIXED_ORDER_NOT_PRESERVED",
                        "resolved witness must preserve fixed compiled input order",
                        constraint_id=constraints.id,
                        expected_phase_ids=tuple(ordered_phases),
                    )
                )
        elif len(constraint_witnesses) == 1 and not unresolved_constraint:
            expected_phase_ids = {
                phase.id
                for phase in resolved.phases
                for input_id in constraints.best_effort_input_ids
                if input_id in phase.candidate_action_ids
                or input_id in phase.physical_group_ids
            }
            mapped_input_ids = {
                input_id
                for phase in resolved.phases
                for input_id in constraints.best_effort_input_ids
                if input_id in phase.candidate_action_ids
                or input_id in phase.physical_group_ids
            }
            if mapped_input_ids != set(constraints.best_effort_input_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_INPUT_PHASE_AMBIGUOUS",
                        "each best-effort input must map to a resolved phase",
                        constraint_id=constraints.id,
                    )
                )
            if (
                constraint_witnesses[0].outcome != "selected"
                or set(constraint_witnesses[0].phase_ids) != expected_phase_ids
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_BEST_EFFORT_POLICY_MISMATCH",
                        "best-effort witness must select exactly the constrained phases",
                        constraint_id=constraints.id,
                        expected_phase_ids=tuple(sorted(expected_phase_ids)),
                    )
                )
        dependency_evidence = {
            item
            for dependency in resolved.dependencies
            for item in dependency.evidence_ids
        }
        if not unresolved_constraint and (
            missing := tuple(
                sorted(set(constraints.semantic_dependency_ids) - dependency_evidence)
            )
        ):
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_DEPENDENCY_NOT_RESOLVED",
                    "compiled semantic dependencies must remain in resolved dependencies",
                    constraint_id=constraints.id,
                    dependency_ids=missing,
                )
            )
        bound_control_ids = {
            fact_id
            for binding in resolved.bindings
            if binding.scope == "control"
            for fact_id in binding.semantic_fact_ids
        }
        if not unresolved_constraint and (
            missing := tuple(
                sorted(
                    set(constraints.control_fact_ids)
                    - (dependency_evidence | bound_control_ids)
                )
            )
        ):
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONTROL_NOT_RESOLVED",
                    "compiled control constraints must remain in dependencies or bindings",
                    constraint_id=constraints.id,
                    control_ids=missing,
                )
            )
        actors_by_id = {item.id: item for item in resolved.actors}
        for action_id, thread_group_id in constraints.action_thread_group_assignments:
            action_phases = tuple(
                phase
                for phase in resolved.phases
                if action_id in phase.candidate_action_ids
            )
            assigned_thread_groups: set[str] = set()
            for phase in action_phases:
                actor = actors_by_id.get(phase.actor_id)
                if actor is None:
                    continue
                assigned_thread_groups.update(
                    group_id
                    for binding_id in actor.binding_ids
                    if binding_id in bindings_by_id
                    and bindings_by_id[binding_id].scope == "actor"
                    for group_id in bindings_by_id[binding_id].physical_group_ids
                )
            assignment_preserved = thread_group_id in assigned_thread_groups
            if not assignment_preserved:
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_THREAD_ASSIGNMENT_NOT_RESOLVED",
                        "compiled action/thread assignment must bind the owning phase actor",
                        constraint_id=constraints.id,
                        action_id=action_id,
                        thread_group_id=thread_group_id,
                    )
                )
    known_compiled_constraint_ids = set() if constraints is None else {constraints.id}
    if extra := tuple(
        sorted(
            set(resolved.unresolved_compiled_constraint_ids)
            - known_compiled_constraint_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_UNRESOLVED_COMPILED_CONSTRAINT",
                "unresolved compiled constraint ids must reference input constraints",
                constraint_ids=extra,
            )
        )
    for periodic in resolved.periodic_annotations:
        check(
            periodic.id,
            "periodic_semantic_loop",
            periodic.semantic_loop_ids,
            {item.id for item in tree.loops},
        )
        check(
            periodic.id,
            "periodic_iterations_expression",
            (
                ()
                if periodic.iterations_expr_id is None
                else (periodic.iterations_expr_id,)
            ),
            {item.id for item in tree.expressions},
        )
        check(
            periodic.id,
            "periodic_boundary_anchor",
            (
                ()
                if periodic.boundary_anchor_phase_id is None
                else (periodic.boundary_anchor_phase_id,)
            ),
            phase_ids,
        )
        check(
            periodic.id,
            "periodic_selection_evidence",
            periodic.selection_evidence_ids,
            evidence_ids,
        )
        periodic_region = next(
            (
                item
                for item in resolved.execution_regions
                if item.id == periodic.resolved_region_id
            ),
            None,
        )
        iteration_expression = next(
            (
                item
                for item in tree.expressions
                if item.id == periodic.iterations_expr_id
            ),
            None,
        )
        if iteration_expression is not None and not (
            iteration_expression.root_kind == "value"
            and iteration_expression.dtype.lower().startswith(("int", "uint"))
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PERIODIC_ITERATION_EXPRESSION",
                    "periodic iteration count must be an integer value expression",
                    annotation_id=periodic.id,
                    expression_id=iteration_expression.id,
                )
            )
        if resolved.coverage_state == "complete" and (
            not periodic.semantic_loop_ids
            or periodic.stages is None
            or periodic.boundary_anchor_phase_id is None
            or not periodic.selection_evidence_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_PERIODIC_ANNOTATION",
                    "complete periodic resolution requires semantic loop, stages, anchor, and evidence",
                    annotation_id=periodic.id,
                )
            )
        semantic_loops = tuple(
            item for item in tree.loops if item.id in periodic.semantic_loop_ids
        )
        if semantic_loops:
            loop_kinds = {item.loop_kind for item in semantic_loops}
            if loop_kinds == {"persistent"}:
                if (
                    periodic.iterations is not None
                    or periodic.iterations_expr_id is not None
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                            "persistent periodic annotation must keep its dynamic execution domain",
                            annotation_id=periodic.id,
                        )
                    )
            elif periodic.iterations is None and periodic.iterations_expr_id is None:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                        "finite/pipelined periodic annotation requires the authoritative iteration count",
                        annotation_id=periodic.id,
                    )
                )
            elif periodic.iterations is not None:
                loop_counts = tuple(item.trip_count for item in semantic_loops)
                if any(item is None for item in loop_counts) or any(
                    item != periodic.iterations for item in loop_counts
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                            "periodic iterations must equal every authoritative semantic loop count",
                            annotation_id=periodic.id,
                        )
                    )
            elif periodic.iterations_expr_id is not None:
                loop_count_exprs = tuple(
                    item.trip_count_expr_id for item in semantic_loops
                )
                if any(item is None for item in loop_count_exprs) or any(
                    item != periodic.iterations_expr_id for item in loop_count_exprs
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                            "periodic iteration expression must equal every semantic loop expression",
                            annotation_id=periodic.id,
                        )
                    )
            if any(
                item.pipeline_stages is not None
                and item.pipeline_stages != periodic.stages
                for item in semantic_loops
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_STAGE_SEMANTIC_MISMATCH",
                        "periodic stages must equal every authoritative semantic loop stage count",
                        annotation_id=periodic.id,
                    )
                )
        anchor_inside = False
        if (
            periodic.boundary_anchor_phase_id is not None
            and periodic_region is not None
        ):
            anchor_region = next(
                (
                    item
                    for item in resolved.execution_regions
                    if periodic.boundary_anchor_phase_id in item.phase_ids
                ),
                None,
            )
            current = anchor_region
            while current is not None:
                if current.id == periodic_region.id:
                    anchor_inside = True
                    break
                current = next(
                    (
                        item
                        for item in resolved.execution_regions
                        if item.id == current.parent_id
                    ),
                    None,
                )
        if (
            periodic.boundary_anchor_phase_id is not None
            and periodic_region is not None
            and not anchor_inside
        ):
            diagnostics.append(
                _error(
                    "VNEXT_PERIODIC_ANCHOR_OUTSIDE_REGION",
                    "periodic boundary anchor must belong to the annotated region",
                    annotation_id=periodic.id,
                    phase_id=periodic.boundary_anchor_phase_id,
                )
            )
    if bundle.realized_trace is not None:
        observed_phase_ids = tuple(
            item[0] for item in bundle.realized_trace.observed_interleaving
        )
        check(
            "realized_trace",
            "trace_phase",
            observed_phase_ids,
            phase_ids,
        )
        if (
            bundle.realized_trace.coverage_state == "complete"
            and set(observed_phase_ids) != phase_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_FALSE_COMPLETE_REALIZED_TRACE",
                    "complete realized trace must observe every resolved phase",
                    observed_phase_ids=tuple(sorted(set(observed_phase_ids))),
                    resolved_phase_ids=tuple(sorted(phase_ids)),
                )
            )
    return diagnostics


def validate_graph_completeness(bundle: AnalysisPlanBundle) -> PostconditionReport:
    """Conserve semantic actions and physical execution groups in resolution."""

    diagnostics: list[Diagnostic] = []
    resolved = bundle.resolved_schedule
    executable_fact_ids = {
        *(item.id for item in bundle.semantic.operations),
        *(item.id for item in bundle.semantic.controls),
        *(item.id for item in bundle.semantic.regions if item.kind == "unknown"),
    }
    opaque_executable_ids = {
        fact_id
        for disposition in bundle.semantic.dispositions
        if disposition.state == "opaque_executable"
        for fact_id in disposition.fact_ids
        if fact_id in executable_fact_ids
    }
    semantic_schedulable_ids = {
        *(item.id for item in bundle.semantic.operations),
        *(item.id for item in bundle.semantic.controls),
        *(item.id for item in bundle.semantic.accesses),
        *opaque_executable_ids,
    }
    candidate_semantic_occurrences = tuple(
        fact_id
        for action in bundle.candidate_actions
        for fact_id in (
            *action.operation_ids,
            *action.control_ids,
            *action.access_ids,
            *(
                item
                for item in action.semantic_region_ids
                if item in opaque_executable_ids
            ),
        )
    )
    candidate_semantic_ids = set(candidate_semantic_occurrences)
    if duplicates := _duplicate_ids(candidate_semantic_occurrences):
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_FACT_IN_MULTIPLE_ACTIONS",
                "one executable semantic fact cannot belong to multiple candidate actions",
                fact_ids=duplicates,
            )
        )
    unresolved_semantic_ids = set(bundle.unresolved_semantic_fact_ids)
    if overlap := tuple(sorted(candidate_semantic_ids & unresolved_semantic_ids)):
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_ACTION_CLASSIFICATION_OVERLAP",
                "semantic facts cannot be both candidate-backed and unresolved",
                fact_ids=overlap,
            )
        )
    accounted_semantic_ids = candidate_semantic_ids | unresolved_semantic_ids
    if missing := tuple(sorted(semantic_schedulable_ids - accounted_semantic_ids)):
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_FACT_WITHOUT_ACTION",
                "semantic operation/control/access has no candidate action or unresolved record",
                fact_ids=missing,
            )
        )
    if extra := tuple(sorted(accounted_semantic_ids - semantic_schedulable_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_SEMANTIC_ACTION_FACT",
                "candidate/unresolved classification references non-schedulable facts",
                fact_ids=extra,
            )
        )
    if resolved is None:
        diagnostics.extend(_validate_resolution_references(bundle))
        return PostconditionReport(
            not diagnostics,
            tuple(diagnostics),
            "partial" if not diagnostics else "failed",
        )
    action_ids = {item.id for item in bundle.candidate_actions}
    consumed_actions = set(resolved.consumed_action_ids)
    unresolved_actions = set(resolved.unresolved_action_ids)
    if overlap := tuple(sorted(consumed_actions & unresolved_actions)):
        diagnostics.append(
            _error(
                "VNEXT_ACTION_RESOLUTION_OVERLAP",
                "actions cannot be both consumed and unresolved",
                action_ids=overlap,
            )
        )
    accounted_actions = consumed_actions | unresolved_actions
    if missing := tuple(sorted(action_ids - accounted_actions)):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_ACTION",
                "candidate schedule actions disappeared during resolution",
                action_ids=missing,
            )
        )
    if extra := tuple(sorted(accounted_actions - action_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_ACCOUNTED_ACTION",
                "resolved graph accounts for unknown candidate actions",
                action_ids=extra,
            )
        )
    phase_actions = {
        item for phase in resolved.phases for item in phase.candidate_action_ids
    }
    if mismatch := tuple(sorted(consumed_actions ^ phase_actions)):
        diagnostics.append(
            _error(
                "VNEXT_PHASE_ACTION_COVERAGE_MISMATCH",
                "consumed actions must appear in at least one resolved phase",
                action_ids=mismatch,
            )
        )
    duplicate_phase_actions = _duplicate_ids(
        tuple(item for phase in resolved.phases for item in phase.candidate_action_ids)
    )
    bindings_by_id = {item.id: item for item in resolved.bindings}

    def action_has_valid_split_partition(action_id: str) -> bool:
        owners = tuple(
            phase
            for phase in resolved.phases
            if action_id in phase.candidate_action_ids
        )
        if len(owners) < 2:
            return False
        shared_split_ids = set.intersection(
            *(
                {
                    binding_id
                    for binding_id in phase.binding_ids
                    if binding_id in bindings_by_id
                    and bindings_by_id[binding_id].scope == "action"
                    and bindings_by_id[binding_id].kind == "split"
                    and bindings_by_id[binding_id].semantic_fact_ids == (action_id,)
                }
                for phase in owners
            )
        )
        if len(shared_split_ids) != 1:
            return False
        binding = bindings_by_id[next(iter(shared_split_ids))]
        endpoint_sets = tuple(
            set(phase.physical_group_ids) & set(binding.physical_group_ids)
            for phase in owners
        )
        return (
            all(endpoint_sets)
            and not any(
                left & right
                for index, left in enumerate(endpoint_sets)
                for right in endpoint_sets[index + 1 :]
            )
            and set().union(*endpoint_sets) == set(binding.physical_group_ids)
        )

    invalid_duplicate_actions = tuple(
        action_id
        for action_id in duplicate_phase_actions
        if not action_has_valid_split_partition(action_id)
    )
    if invalid_duplicate_actions:
        diagnostics.append(
            _error(
                "VNEXT_ACTION_CONSUMED_MULTIPLE_TIMES",
                "candidate action may span multiple phases only through one exact split partition",
                action_ids=invalid_duplicate_actions,
            )
        )
    grouping_ids = {item.id for item in bundle.phase_grouping_evidence}
    consumed_groupings = set(resolved.consumed_grouping_evidence_ids)
    unresolved_groupings = set(resolved.unresolved_grouping_evidence_ids)
    if overlap := tuple(sorted(consumed_groupings & unresolved_groupings)):
        diagnostics.append(
            _error(
                "VNEXT_GROUPING_EVIDENCE_RESOLUTION_OVERLAP",
                "phase grouping evidence cannot be both consumed and unresolved",
                grouping_evidence_ids=overlap,
            )
        )
    accounted_groupings = consumed_groupings | unresolved_groupings
    if missing := tuple(sorted(grouping_ids - accounted_groupings)):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_GROUPING_EVIDENCE",
                "phase grouping evidence must be consumed or explicitly unresolved",
                grouping_evidence_ids=missing,
            )
        )
    if extra := tuple(sorted(accounted_groupings - grouping_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_ACCOUNTED_GROUPING_EVIDENCE",
                "resolved graph accounts for unknown phase grouping evidence",
                grouping_evidence_ids=extra,
            )
        )
    phase_grouping_occurrences = tuple(
        item for phase in resolved.phases for item in phase.grouping_evidence_ids
    )
    if mismatch := tuple(sorted(consumed_groupings ^ set(phase_grouping_occurrences))):
        diagnostics.append(
            _error(
                "VNEXT_PHASE_GROUPING_COVERAGE_MISMATCH",
                "consumed grouping evidence must appear in exactly one phase",
                grouping_evidence_ids=mismatch,
            )
        )
    if duplicates := _duplicate_ids(phase_grouping_occurrences):
        diagnostics.append(
            _error(
                "VNEXT_GROUPING_EVIDENCE_CONSUMED_MULTIPLE_TIMES",
                "phase grouping evidence cannot belong to multiple phases",
                grouping_evidence_ids=duplicates,
            )
        )
    overlay = bundle.physical_overlay
    if overlay is not None:
        candidate_binding_ids = {item.id for item in overlay.binding_candidates}
        accepted_candidate_refs = {
            evidence_id
            for binding in resolved.bindings
            for evidence_id in binding.evidence_ids
            if evidence_id in candidate_binding_ids
        }
        accepted_candidate_occurrences = tuple(
            evidence_id
            for binding in resolved.bindings
            for evidence_id in binding.evidence_ids
            if evidence_id in candidate_binding_ids
        )
        if duplicates := _duplicate_ids(accepted_candidate_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_BINDING_CANDIDATE_CONSUMED_MULTIPLE_TIMES",
                    "each binding candidate must be consumed by exactly one accepted binding",
                    binding_ids=duplicates,
                )
            )
        unresolved_candidate_bindings = set(resolved.unresolved_binding_candidate_ids)
        if overlap := tuple(
            sorted(accepted_candidate_refs & unresolved_candidate_bindings)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_BINDING_CANDIDATE_RESOLUTION_OVERLAP",
                    "binding candidate cannot be both accepted and unresolved",
                    binding_ids=overlap,
                )
            )
        accounted_candidate_bindings = (
            accepted_candidate_refs | unresolved_candidate_bindings
        )
        if missing := tuple(
            sorted(candidate_binding_ids - accounted_candidate_bindings)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_UNACCOUNTED_BINDING_CANDIDATE",
                    "overlay binding candidates must be accepted or explicitly unresolved",
                    binding_ids=missing,
                )
            )
        if extra := tuple(sorted(accounted_candidate_bindings - candidate_binding_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_ACCOUNTED_BINDING_CANDIDATE",
                    "resolved graph accounts for unknown binding candidates",
                    binding_ids=extra,
                )
            )
        resolved_binding_occurrences = tuple(
            binding_id for actor in resolved.actors for binding_id in actor.binding_ids
        ) + tuple(
            binding_id for phase in resolved.phases for binding_id in phase.binding_ids
        )
        resolved_binding_ids = {item.id for item in resolved.bindings}
        if missing := tuple(
            sorted(resolved_binding_ids - set(resolved_binding_occurrences))
        ):
            diagnostics.append(
                _error(
                    "VNEXT_UNCONSUMED_RESOLVED_BINDING",
                    "accepted bindings must be consumed by an actor or phase",
                    binding_ids=missing,
                )
            )
        duplicate_bindings = _duplicate_ids(resolved_binding_occurrences)
        invalid_duplicate_bindings: list[str] = []
        for binding_id in duplicate_bindings:
            binding = next(
                (item for item in resolved.bindings if item.id == binding_id), None
            )
            phase_owners = tuple(
                phase for phase in resolved.phases if binding_id in phase.binding_ids
            )
            actor_owners = tuple(
                actor for actor in resolved.actors if binding_id in actor.binding_ids
            )
            endpoint_sets = tuple(
                set(phase.physical_group_ids)
                & set(() if binding is None else binding.physical_group_ids)
                for phase in phase_owners
            )
            valid_split_partition = (
                binding is not None
                and binding.kind == "split"
                and binding.scope != "actor"
                and len(phase_owners) >= 2
                and not actor_owners
                and all(endpoint_sets)
                and not any(
                    left & right
                    for index, left in enumerate(endpoint_sets)
                    for right in endpoint_sets[index + 1 :]
                )
                and set().union(*endpoint_sets) == set(binding.physical_group_ids)
            )
            if not valid_split_partition:
                invalid_duplicate_bindings.append(binding_id)
        if invalid_duplicate_bindings:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_BINDING_CONSUMED_MULTIPLE_TIMES",
                    "only a non-actor split binding may have multiple phase owners, "
                    "and those owners must exactly partition its physical endpoints",
                    binding_ids=tuple(invalid_duplicate_bindings),
                )
            )
        physical_ids = set(overlay.schedulable_group_ids())
        consumed_physical = set(resolved.consumed_physical_group_ids)
        unknown_physical = set(resolved.unknown_physical_group_ids)
        if overlap := tuple(sorted(consumed_physical & unknown_physical)):
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_RESOLUTION_OVERLAP",
                    "physical groups cannot be both consumed and unknown",
                    physical_group_ids=overlap,
                )
            )
        accounted_physical = consumed_physical | unknown_physical
        if missing := tuple(sorted(physical_ids - accounted_physical)):
            diagnostics.append(
                _error(
                    "VNEXT_UNACCOUNTED_PHYSICAL_GROUP",
                    "physical execution/control groups disappeared during resolution",
                    physical_group_ids=missing,
                )
            )
        if extra := tuple(sorted(accounted_physical - physical_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_ACCOUNTED_PHYSICAL_GROUP",
                    "resolved graph accounts for unknown physical groups",
                    physical_group_ids=extra,
                )
            )
        phase_physical = {
            item for phase in resolved.phases for item in phase.physical_group_ids
        }
        if mismatch := tuple(sorted(consumed_physical ^ phase_physical)):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_PHYSICAL_COVERAGE_MISMATCH",
                    "consumed physical groups must appear in a resolved phase",
                    physical_group_ids=mismatch,
                )
            )
        duplicate_phase_physical = _duplicate_ids(
            tuple(
                item for phase in resolved.phases for item in phase.physical_group_ids
            )
        )
        if duplicate_phase_physical:
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_GROUP_CONSUMED_MULTIPLE_TIMES",
                    "physical group appears in multiple resolved phases",
                    physical_group_ids=duplicate_phase_physical,
                )
            )
        thread_group_ids = {item.id for item in overlay.thread_groups}
        bindings_by_id = {item.id: item for item in resolved.bindings}
        actor_binding_occurrences = tuple(
            binding_id for actor in resolved.actors for binding_id in actor.binding_ids
        )
        if duplicates := _duplicate_ids(actor_binding_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_ACTOR_BINDING_CONSUMED_MULTIPLE_TIMES",
                    "accepted actor binding cannot belong to multiple actors",
                    binding_ids=duplicates,
                )
            )
        bound_thread_groups = {
            group_id
            for binding_id in actor_binding_occurrences
            if binding_id in bindings_by_id
            and bindings_by_id[binding_id].scope == "actor"
            for group_id in bindings_by_id[binding_id].physical_group_ids
            if group_id in thread_group_ids
        }
        unresolved_thread_groups = set(resolved.unresolved_thread_group_ids)
        if overlap := tuple(sorted(bound_thread_groups & unresolved_thread_groups)):
            diagnostics.append(
                _error(
                    "VNEXT_THREAD_GROUP_RESOLUTION_OVERLAP",
                    "thread group cannot be both actor-bound and unresolved",
                    thread_group_ids=overlap,
                )
            )
        accounted_thread_groups = bound_thread_groups | unresolved_thread_groups
        if missing := tuple(sorted(thread_group_ids - accounted_thread_groups)):
            diagnostics.append(
                _error(
                    "VNEXT_UNACCOUNTED_THREAD_GROUP",
                    "physical thread groups require actor binding or explicit unresolved state",
                    thread_group_ids=missing,
                )
            )
        if extra := tuple(sorted(accounted_thread_groups - thread_group_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_ACCOUNTED_THREAD_GROUP",
                    "resolved graph accounts for unknown thread groups",
                    thread_group_ids=extra,
                )
            )
    diagnostics.extend(_validate_resolution_references(bundle))
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        resolved.coverage_state if not diagnostics else "failed",
    )


def validate_vnext_bundle(bundle: AnalysisPlanBundle) -> PostconditionReport:
    type_errors = _collect_type_errors(bundle, AnalysisPlanBundle, "bundle")
    if type_errors:
        diagnostic = _error(
            "VNEXT_PARENT_FIELD_TYPE_MISMATCH",
            "bundle fields do not match their frozen dataclass annotations",
            field_paths=tuple(sorted(set(type_errors))),
        )
        return PostconditionReport(False, (diagnostic,), "failed")
    invalid_identity_paths = _invalid_identity_paths(bundle, "bundle")
    identity_report = PostconditionReport(
        not invalid_identity_paths,
        (
            ()
            if not invalid_identity_paths
            else (
                _error(
                    "VNEXT_INVALID_IDENTITY",
                    "contract identities must be non-empty and whitespace-normalized",
                    field_paths=invalid_identity_paths,
                ),
            )
        ),
        "complete" if not invalid_identity_paths else "failed",
    )
    reports = (
        identity_report,
        validate_kernel_plan_purity(bundle.semantic),
        validate_no_topology_duplication(bundle.semantic, bundle.resolved_schedule),
        validate_domain_layout_physical_separation(
            bundle.semantic, bundle.physical_overlay
        ),
        validate_graph_completeness(bundle),
    )
    embedded_diagnostics = (
        *bundle.semantic.diagnostics,
        *bundle.accepted_hints.diagnostics,
        *(
            ()
            if bundle.physical_overlay is None
            else bundle.physical_overlay.diagnostics
        ),
        *(
            ()
            if bundle.resolved_schedule is None
            else bundle.resolved_schedule.diagnostics
        ),
    )
    diagnostics = (
        *embedded_diagnostics,
        *(item for report in reports for item in report.diagnostics),
    )
    states = tuple(report.effective_coverage_state for report in reports)
    has_error = any(item.severity == "error" for item in diagnostics)
    if "failed" in states and not has_error:
        diagnostics = (
            *diagnostics,
            _error(
                "VNEXT_FAILED_INPUT_COVERAGE",
                "an input stage declared failed coverage without an error diagnostic",
            ),
        )
        has_error = True
    effective: CoverageState = (
        "failed"
        if has_error or "failed" in states
        else "partial"
        if "partial" in states
        else "complete"
    )
    return PostconditionReport(
        not has_error and effective != "failed", diagnostics, effective
    )


def require_valid_vnext_bundle(bundle: AnalysisPlanBundle) -> None:
    report = validate_vnext_bundle(bundle)
    if report.valid:
        return
    ordered = tuple(
        sorted(
            report.diagnostics,
            key=lambda diagnostic: diagnostic.severity != "error",
        )
    )
    message = "; ".join(
        (
            f"{diagnostic.code}: {diagnostic.message} "
            f"(details={dict(diagnostic.details)!r})"
            if diagnostic.severity == "error" and diagnostic.details
            else f"{diagnostic.code}: {diagnostic.message}"
        )
        for diagnostic in ordered
    )
    raise ValueError(f"invalid vNext plan bundle: {message}")


__all__ = [
    "VNEXT_SCHEMA_VERSION",
    "AcceptedGraphConstructionHints",
    "AccessCanonicalizationEvidence",
    "ActorIntentEvidence",
    "AnalysisPlanBundle",
    "BindingKind",
    "BufferAccessFact",
    "CallEffect",
    "CandidateScheduleAction",
    "CompiledScheduleConstraints",
    "CompletionDerivationEvidence",
    "CompletionSemantics",
    "ContractionDomainEvidence",
    "ControlFact",
    "DependencyDerivationEvidence",
    "DerivedEvidencePayload",
    "DerivedEvidenceRecord",
    "DerivedEvidenceStatus",
    "ExplicitDependencyFact",
    "ExpressionClass",
    "FloatLiteralFact",
    "GraphConstructionHint",
    "GraphHintKind",
    "GraphHintPolicy",
    "KernelPlan",
    "LayoutKind",
    "LayoutMappingFact",
    "LogicalDomainFact",
    "LogicalMultiplicityEvidence",
    "MmaLoweringPolicyEvidence",
    "OccurrenceDisposition",
    "PeriodicRegionAnnotation",
    "PhaseGroupingEvidence",
    "PhaseGroupingRationale",
    "PhysicalCheckpoint",
    "PhysicalCompiledKernelEvidence",
    "PhysicalControlGroup",
    "PhysicalControlKind",
    "PhysicalExecutionOverlay",
    "PhysicalInstructionGroup",
    "PhysicalInstructionKind",
    "PhysicalLaneMappingEvidence",
    "PhysicalLaunchEvidence",
    "PhysicalLimitingResource",
    "PhysicalMemoryAllocationEvidence",
    "PhysicalMemoryScope",
    "PhysicalOccupancyEvidence",
    "PhysicalOccurrenceCoverage",
    "PhysicalReductionEvidence",
    "PhysicalReductionTopology",
    "PhysicalRegisterPolicy",
    "PhysicalRegisterPolicyEvidence",
    "PhysicalThreadGroup",
    "PhysicalThreadKind",
    "PhysicalTransportDirection",
    "PhysicalTransportEvidence",
    "PhysicalTransportKind",
    "PhysicalUnknownGroup",
    "PostconditionReport",
    "PrimitiveArgument",
    "PrimitiveCallOccurrence",
    "PrimitiveCallPayload",
    "RealizedExecutionTrace",
    "ResolvedActor",
    "ResolvedActorRole",
    "ResolvedCarry",
    "ResolvedCompiledConstraintWitness",
    "ResolvedDependency",
    "ResolvedExecutionRegion",
    "ResolvedPhase",
    "ResolvedPipelineBuffer",
    "ResolvedRegionKind",
    "ResolvedResourceKind",
    "ResolvedResourceOrder",
    "ResolvedResourceOrderPolicy",
    "ResolvedScheduleGraph",
    "ResolvedState",
    "SemanticAnnotationFact",
    "SemanticAxisFact",
    "SemanticAxisKind",
    "SemanticBufferFact",
    "SemanticBufferScope",
    "SemanticControlKind",
    "SemanticDependencyKind",
    "SemanticLaunchFact",
    "SemanticLoopFact",
    "SemanticOperationFact",
    "SemanticOperationKind",
    "SemanticPhysicalBinding",
    "SemanticProgramTree",
    "VariableDefinitionFact",
    "SemanticRegionFact",
    "SemanticRegionKind",
    "SemanticStateCarryFact",
    "StateDerivationEvidence",
    "UnknownDerivedEvidence",
    "ValueExpressionFact",
    "physical_overlay_completeness_gaps",
    "require_valid_vnext_bundle",
    "validate_domain_layout_physical_separation",
    "validate_graph_completeness",
    "validate_kernel_plan_purity",
    "validate_no_topology_duplication",
    "validate_vnext_bundle",
]
