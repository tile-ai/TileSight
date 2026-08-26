from __future__ import annotations

import unittest
import warnings
from unittest.mock import patch

from tilesight_for_tilelang.api import profile_tilelang_kernel
from tilesight_for_tilelang.models import AdapterProfileReport


class PrimFunc:
    pass


class Kernel:
    def __init__(self):
        self.calls = []

    def get_tir(self, **specialization):
        self.calls.append(specialization)
        return PrimFunc()


class PublicApiTest(unittest.TestCase):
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
