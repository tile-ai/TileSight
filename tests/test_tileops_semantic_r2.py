from __future__ import annotations

import json
import math
import unittest

from tilesight_for_tilelang.models import FactSource
from tilesight_for_tilelang.semantic_callees import (
    call_surfaces,
    resolve_call_surface,
)
from tilesight_for_tilelang.semantic_literals import (
    LossyLiteralProjectionError,
    float_literal_from_raw_bits,
    float_literal_from_value,
    literal_runtime_value,
)
from tilesight_for_tilelang.serialization import to_jsonable
from tilesight_for_tilelang.vnext_codec import _decode, _encode, _type_registry
from tilesight_for_tilelang.vnext_schema import (
    FloatLiteralFact,
    PrimitiveCallOccurrence,
    ValueExpressionFact,
)


def _source() -> FactSource:
    return FactSource("semantic_tir", "test.r2", "1", source_ref="tir.body[0]")


class FloatLiteralFactTests(unittest.TestCase):
    def test_signed_zero_and_infinity_are_bit_exact(self) -> None:
        positive_zero = float_literal_from_raw_bits("float32", "00000000")
        negative_zero = float_literal_from_raw_bits("float32", "80000000")
        positive_inf = float_literal_from_raw_bits("float16", "7c00")
        negative_inf = float_literal_from_raw_bits("bfloat16", "ff80")

        self.assertEqual(positive_zero.category, "finite")
        self.assertEqual(negative_zero.category, "finite")
        self.assertEqual(math.copysign(1.0, literal_runtime_value(positive_zero)), 1.0)
        self.assertEqual(math.copysign(1.0, literal_runtime_value(negative_zero)), -1.0)
        self.assertEqual(positive_inf.category, "positive_infinity")
        self.assertEqual(negative_inf.category, "negative_infinity")

    def test_distinct_nan_payloads_survive_json_round_trip(self) -> None:
        values = (
            float_literal_from_raw_bits("float32", "7fc00001"),
            float_literal_from_raw_bits("float32", "7fc01234"),
        )
        payload = json.loads(json.dumps(to_jsonable(values), allow_nan=False))

        self.assertEqual([item["category"] for item in payload], ["nan", "nan"])
        self.assertEqual(
            [item["raw_bits_hex"] for item in payload],
            ["7fc00001", "7fc01234"],
        )

    def test_float_literal_survives_typed_codec_round_trip(self) -> None:
        value = float_literal_from_raw_bits("float32", "7fc01234")
        self.assertEqual(_decode(_encode(value), _type_registry()), value)

    def test_float8_e4m3fn_finite_values_are_bit_exact(self) -> None:
        one = float_literal_from_value(1.0, "float8_e4m3fn")
        maximum = float_literal_from_raw_bits("float8_e4m3fn", "7e")
        negative_zero = float_literal_from_value(-0.0, "float8_e4m3fn")
        self.assertEqual(one.raw_bits_hex, "38")
        self.assertEqual(literal_runtime_value(one), 1.0)
        self.assertEqual(literal_runtime_value(maximum), 448.0)
        self.assertEqual(negative_zero.raw_bits_hex, "80")
        self.assertEqual(math.copysign(1.0, literal_runtime_value(negative_zero)), -1.0)
        with self.assertRaises(ValueError):
            float_literal_from_value(float("inf"), "float8_e4m3fn")

    def test_float8_e4m3fn_nan_category_width_and_codec_are_fail_closed(self) -> None:
        nan = float_literal_from_raw_bits("float8_e4m3fn", "7f")
        negative_nan = float_literal_from_raw_bits("float8_e4m3fn", "ff")
        self.assertEqual(nan.category, "nan")
        self.assertEqual(negative_nan.category, "nan")
        self.assertEqual(_decode(_encode(nan), _type_registry()), nan)
        with self.assertRaises(ValueError):
            float_literal_from_raw_bits("float8_e4m3fn", "007f")

    def test_foreign_nan_without_raw_payload_is_marked_lossy(self) -> None:
        value = float_literal_from_value(float("nan"), "float32")
        self.assertEqual(value.category, "nan")
        self.assertEqual(value.literal_fidelity, "lossy")
        with self.assertRaises(LossyLiteralProjectionError):
            literal_runtime_value(value)
        self.assertTrue(math.isnan(literal_runtime_value(value, require_exact=False)))

    def test_value_expression_rejects_bare_non_finite_json_number(self) -> None:
        with self.assertRaises(TypeError):
            ValueExpressionFact(
                "expr:1",
                "stable:expr:1",
                _source(),
                ("occ:1",),
                "value",
                "floatimm",
                "float32",
                "literal",
                literal=float("inf"),  # type: ignore[arg-type]
            )

    def test_raw_bits_and_category_must_agree(self) -> None:
        with self.assertRaises(ValueError):
            FloatLiteralFact("float16", "finite", "7c00", "inf")


class CallSurfaceTests(unittest.TestCase):
    def test_multi_effect_surface_is_orthogonal_and_canonical(self) -> None:
        surface = resolve_call_surface("tl.tileop.tma_copy")
        self.assertIsNotNone(surface)
        assert surface is not None
        self.assertEqual(
            surface.effect_set,
            ("memory_read", "memory_write", "sync"),
        )
        fabs = resolve_call_surface("tirx.fabs")
        self.assertIsNotNone(fabs)
        assert fabs is not None
        self.assertEqual(fabs.effect_set, ("pure_arithmetic",))
        barrier = resolve_call_surface("tl.ptx_cp_async_barrier_noinc")
        self.assertIsNotNone(barrier)
        assert barrier is not None
        self.assertEqual(barrier.effect_set, ("control", "sync"))
        self.assertEqual(barrier.legacy_side_effect_status, "pure")
        self.assertEqual(
            resolve_call_surface("tirx.reinterpret").effect_set,  # type: ignore[union-attr]
            ("conversion",),
        )
        self.assertEqual(
            resolve_call_surface("tirx.bitwise_not").effect_set,  # type: ignore[union-attr]
            ("pure_arithmetic",),
        )
        self.assertEqual(
            resolve_call_surface("tl.access_ptr").effect_set,  # type: ignore[union-attr]
            ("pure_arithmetic",),
        )

    def test_external_resolution_requires_operator_and_callee(self) -> None:
        resolved = resolve_call_surface(
            "tirx.call_extern", "tl::tileops_tanh_approx_f32"
        )
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.semantic_opcode, "sfu.tanh.approx.f32")
        self.assertIsNone(resolve_call_surface("tirx.call_extern", "unknown"))
        self.assertIsNone(
            resolve_call_surface("tir.call_extern", "tl::tileops_tanh_approx_f32")
        )

    def test_registry_ids_and_keys_are_unique(self) -> None:
        surfaces = call_surfaces()
        self.assertEqual(len({item.surface_id for item in surfaces}), len(surfaces))
        self.assertEqual(len({item.key for item in surfaces}), len(surfaces))

    def test_unknown_call_is_explicitly_opaque(self) -> None:
        value = PrimitiveCallOccurrence(
            "call:1",
            "stable:call:1",
            _source(),
            ("occ:1",),
            None,
            "some.unknown.call",
            "some.unknown.call",
            effect_set=("opaque",),
            resolution="opaque",
        )
        self.assertEqual(value.effect_set, ("opaque",))

    def test_effect_order_cannot_depend_on_set_iteration(self) -> None:
        with self.assertRaises(ValueError):
            PrimitiveCallOccurrence(
                "call:1",
                "stable:call:1",
                _source(),
                ("occ:1",),
                "TL.CALL.TILEOP_TMA_COPY.V1",
                "tl.tileop.tma_copy",
                "tl.tileop.tma_copy",
                effect_set=("sync", "memory_read", "memory_write"),
                resolution="exact",
            )


class MmaPolicyProjectionTests(unittest.TestCase):
    def test_positive_partition_preserves_normal_gemm_warp_tile(self) -> None:
        from tilesight_for_tilelang.semantic_extractor import _positive_mma_warp_tile

        self.assertEqual(_positive_mma_warp_tile(128, 128, 32, 2, 2), (64, 64, 32))

    def test_nonpositive_partition_or_warp_tile_never_becomes_exact(self) -> None:
        from tilesight_for_tilelang.semantic_extractor import _positive_mma_warp_tile

        for arguments in ((128, 128, 32, 0, 2), (1, 128, 32, 2, 2)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                _positive_mma_warp_tile(*arguments)


if __name__ == "__main__":
    unittest.main()
