from __future__ import annotations

import unittest
from unittest.mock import patch

import tilesight_for_tilelang
from tilesight_for_tilelang import (
    AdapterProfileReport,
    Diagnostic,
    KernelEntry,
    NumericRequestResult,
    RequestMemoryAnalysis,
    profile,
    profile_primfunc,
    profile_tilelang_kernel,
    public_contracts,
)
from tilesight_for_tilelang.public_contracts import CacheModelAssumptions


class PrimFunc:
    pass


class Kernel:
    def __init__(self):
        self.calls = []

    def get_tir(self, **specialization):
        self.calls.append(specialization)
        return PrimFunc()


class PublicApiTest(unittest.TestCase):
    def test_package_root_exposes_only_v03_facade(self):
        self.assertEqual(
            set(tilesight_for_tilelang.__all__),
            {
                "AdapterProfileReport",
                "Diagnostic",
                "KernelEntry",
                "NumericRequestResult",
                "RequestMemoryAnalysis",
                "build_report_view_model",
                "profile",
                "profile_primfunc",
                "profile_tilelang_kernel",
                "render_report_html",
                "render_report_tables",
                "SourceTileSightProfile",
                "profile_source_file",
                "profile_source_primfunc",
            },
        )
        self.assertIs(tilesight_for_tilelang.profile, profile)
        self.assertIs(tilesight_for_tilelang.profile_primfunc, profile_primfunc)
        self.assertIs(
            tilesight_for_tilelang.profile_tilelang_kernel,
            profile_tilelang_kernel,
        )
        self.assertTrue(
            all(
                (
                    AdapterProfileReport,
                    Diagnostic,
                    KernelEntry,
                    NumericRequestResult,
                    RequestMemoryAnalysis,
                )
            )
        )

    def test_legacy_facade_is_not_resurrected(self):
        for name in ("analyze_primfunc", "ProfileOutcome"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(tilesight_for_tilelang, name))

    def test_nested_cache_model_contract_is_publicly_enumerated(self):
        self.assertIn("CacheModelAssumptions", public_contracts.__all__)
        self.assertIs(
            public_contracts.CacheModelAssumptions,
            CacheModelAssumptions,
        )

    @patch("tilesight_for_tilelang.vnext_api.profile_primfunc")
    def test_kernel_layer_materializes_tir_with_specialization(self, low_level):
        low_level.return_value = AdapterProfileReport(None, None, None, None)
        kernel = Kernel()
        profile_tilelang_kernel(
            kernel,
            specialization={"block": 128},
            gpu="h200",
        )
        self.assertEqual(kernel.calls, [{"block": 128}])
        self.assertIsInstance(low_level.call_args.args[0], PrimFunc)


if __name__ == "__main__":
    unittest.main()
