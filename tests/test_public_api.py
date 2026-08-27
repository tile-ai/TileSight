from __future__ import annotations

import unittest
import warnings
from unittest.mock import patch

import tilesight_for_tilelang
from tilesight_for_tilelang import (
    AdapterProfileReport,
    Diagnostic,
    KernelEntry,
    ProfileOutcome,
    profile,
    profile_primfunc,
    profile_tilelang_kernel,
)
from tilesight_for_tilelang.api import analyze_primfunc


class PrimFunc:
    pass


class Kernel:
    def __init__(self):
        self.calls = []

    def get_tir(self, **specialization):
        self.calls.append(specialization)
        return PrimFunc()


class PublicApiTest(unittest.TestCase):
    def test_package_root_exposes_only_stable_facade(self):
        self.assertEqual(
            set(tilesight_for_tilelang.__all__),
            {
                "AdapterProfileReport",
                "Diagnostic",
                "KernelEntry",
                "ProfileOutcome",
                "profile",
                "profile_primfunc",
                "profile_tilelang_kernel",
            },
        )
        self.assertIs(tilesight_for_tilelang.profile, profile)
        self.assertIs(tilesight_for_tilelang.profile_primfunc, profile_primfunc)
        self.assertIs(tilesight_for_tilelang.profile_tilelang_kernel, profile_tilelang_kernel)
        self.assertTrue(all((AdapterProfileReport, Diagnostic, KernelEntry, ProfileOutcome)))

    def test_legacy_package_root_export_warns_and_resolves(self):
        tilesight_for_tilelang.__dict__.pop("analyze_primfunc", None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = tilesight_for_tilelang.analyze_primfunc
        self.assertIs(resolved, analyze_primfunc)
        self.assertTrue(any("v0.3.0" in str(item.message) for item in caught))

    @patch("tilesight_for_tilelang.api.profile_primfunc")
    def test_kernel_layer_materializes_tir_with_specialization(self, low_level):
        low_level.return_value = AdapterProfileReport(None, None, None)
        kernel = Kernel()
        profile_tilelang_kernel(kernel, specialization={"block": 128})
        self.assertEqual(kernel.calls, [{"block": 128}])
        self.assertIsInstance(low_level.call_args.args[0], PrimFunc)

    @patch("tilesight_for_tilelang.api.profile_primfunc")
    def test_old_direct_primfunc_path_warns(self, low_level):
        low_level.return_value = AdapterProfileReport(None, None, None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            profile_tilelang_kernel(PrimFunc())
        self.assertTrue(any("v0.3.0" in str(item.message) for item in caught))


if __name__ == "__main__":
    unittest.main()
