from __future__ import annotations

import unittest

from tilesight_for_tilelang.gpu_registry import DEFAULT_GPU_REGISTRY
from tilesight_for_tilelang.models import DeviceInfo


class RegistryTest(unittest.TestCase):

    def test_gpu_alias_and_device_validation(self):
        profile = DEFAULT_GPU_REGISTRY.resolve("H200-SXM")
        self.assertEqual(profile.compile_target, "sm_90a")
        diagnostics = DEFAULT_GPU_REGISTRY.validate_device(
            profile,
            DeviceInfo(0, "NVIDIA H200", (9, 0), 132, 141_000_000_000),
        )
        self.assertEqual(diagnostics, ())





if __name__ == "__main__":
    unittest.main()
