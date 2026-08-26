from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"_phase6_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Phase6SpecimenTest(unittest.TestCase):
    def test_three_specimens_are_import_safe_without_tilelang(self):
        paths = (
            ROOT / "examples" / "official_gemm_kernel.py",
            ROOT / "examples" / "elementwise_reduction_kernel.py",
            ROOT / "examples" / "softcap_attention_kernel.py",
        )
        for path in paths:
            with self.subTest(path=path.name):
                module = _load(path)
                self.assertTrue(callable(module.build_kernel))
                source = path.read_text(encoding="utf-8")
                self.assertNotIn("argparse", source)
                self.assertNotIn("CUPTI", source.upper())

    def test_specimen_factories_have_explicit_shape_contracts(self):
        gemm = _load(ROOT / "examples" / "official_gemm_kernel.py")
        elementwise = _load(ROOT / "examples" / "elementwise_reduction_kernel.py")
        attention = _load(ROOT / "examples" / "softcap_attention_kernel.py")
        self.assertEqual(tuple(inspect.signature(gemm.build_kernel).parameters), ("m", "n", "k"))
        self.assertIn("rows", inspect.signature(elementwise.build_kernel).parameters)
        self.assertIn("seq_kv", inspect.signature(attention.build_kernel).parameters)
        self.assertIn("softcap", inspect.signature(attention.build_kernel).parameters)


if __name__ == "__main__":
    unittest.main()
