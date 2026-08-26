from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExampleKernelContractTest(unittest.TestCase):
    def test_python_api_example_is_import_safe(self):
        module = _load(ROOT / "examples" / "python_api.py")
        self.assertTrue(callable(module.main))

    def test_three_specimens_are_import_safe_without_tilelang(self):
        paths = (
            ROOT / "examples" / "kernels" / "gemm.py",
            ROOT / "examples" / "kernels" / "elementwise_reduction.py",
            ROOT / "examples" / "kernels" / "softcap_attention.py",
        )
        for path in paths:
            with self.subTest(path=path.name):
                module = _load(path)
                self.assertTrue(callable(module.build_kernel))
                source = path.read_text(encoding="utf-8")
                self.assertNotIn("argparse", source)
                self.assertNotIn("CUPTI", source.upper())

    def test_specimen_factories_have_explicit_shape_contracts(self):
        gemm = _load(ROOT / "examples" / "kernels" / "gemm.py")
        elementwise = _load(ROOT / "examples" / "kernels" / "elementwise_reduction.py")
        attention = _load(ROOT / "examples" / "kernels" / "softcap_attention.py")
        self.assertEqual(tuple(inspect.signature(gemm.build_kernel).parameters), ("m", "n", "k"))
        self.assertIn("rows", inspect.signature(elementwise.build_kernel).parameters)
        self.assertIn("seq_kv", inspect.signature(attention.build_kernel).parameters)
        self.assertIn("softcap", inspect.signature(attention.build_kernel).parameters)


if __name__ == "__main__":
    unittest.main()
