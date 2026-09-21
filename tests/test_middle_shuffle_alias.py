"""Exact lowered shuffle signature; no application-name routing."""

import pytest

from tilesight_for_tilelang.model.semantics.catalog.shuffle_calls import (
    shuffle_call_rule,
    shuffle_opcode_rule,
)
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface


@pytest.mark.parametrize("dtype", ["float32", "int32", "uint32"])
def test_five_argument_shuffle_uses_existing_semantics_and_cost(dtype):
    rule = shuffle_call_rule("tirx.tvm_warp_shuffle_up")
    surface = resolve_call_surface(
        rule.operator,
        result_dtype=dtype,
        argument_dtypes=("uint32", dtype, "int32", "int32", "int32"),
        argument_literals=(0xFFFFFFFF, None, None, 32, 32),
    )
    assert surface == rule.surface()
    assert surface.semantic_opcode == "cuda.shuffle.up"
    assert shuffle_opcode_rule(surface.semantic_opcode).operator == "tl.shfl_up_sync"
    member = rule.member(
        "call",
        "expr",
        ("mask", "value", "delta", "width", "warp_size"),
        0xFFFFFFFF,
        32,
        ("tx",),
    )
    assert member["value_expr_id"] == "value"
    assert member["source_expr_id"] == "delta"
    assert member["width_expr_id"] == "width"
    assert member["operand_expr_ids"][-1] == "warp_size"


@pytest.mark.parametrize(
    "literals",
    [
        (0xFFFFFFFF, None, 1, 32),
        (0xFFFFFFFF, None, 1, 32, 64),
        (0xFFFFFFFF, None, 1, 32, None),
        (0xFFFFFFFF, None, 1, 3, 32),
        (3, None, 1, 32, 32),
    ],
)
def test_bad_shuffle_signature_is_not_an_alias(literals):
    assert (
        resolve_call_surface(
            "tirx.tvm_warp_shuffle_up",
            result_dtype="int32",
            argument_dtypes=("uint32", "int32", "int32", "int32", "int32")[
                : len(literals)
            ],
            argument_literals=literals,
        )
        is None
    )
