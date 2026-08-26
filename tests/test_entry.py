from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from tilesight_for_tilelang.entry import EntryResolutionError, resolve_kernel_entry, select_primfunc
from tilesight_for_tilelang.models import KernelEntry


class PrimFunc:
    def __init__(self, name: str):
        self.attrs = {"global_symbol": name}

    def script(self):
        return f"primfunc {self.attrs['global_symbol']}"


class GlobalVar:
    def __init__(self, name: str):
        self.name_hint = name


class IRModule:
    def __init__(self, *names: str):
        self.functions = {GlobalVar(name): PrimFunc(name) for name in names}


class EntrySelectionTest(unittest.TestCase):
    def test_multi_primfunc_requires_explicit_name(self):
        module = IRModule("one", "two")
        with self.assertRaises(EntryResolutionError) as caught:
            select_primfunc(module, None)
        self.assertEqual(caught.exception.diagnostic.code, "ENTRY_PRIMFUNC_NAME_REQUIRED")
        selected, name, source = select_primfunc(module, "two")
        self.assertEqual(selected.attrs["global_symbol"], "two")
        self.assertEqual((name, source), ("two", "named"))

    def test_singleton_selection_is_recorded_as_implicit(self):
        _, name, source = select_primfunc(IRModule("main"), None)
        self.assertEqual((name, source), ("main", "implicit_singleton"))

    def test_file_loader_only_resolves_named_symbol_and_separates_args(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.py"
            path.write_text(
                "class PrimFunc:\n"
                "    def __init__(self, name): self.attrs = {'global_symbol': name}\n"
                "    def script(self): return 'tir:' + self.attrs['global_symbol']\n"
                "class GlobalVar:\n"
                "    def __init__(self, name): self.name_hint = name\n"
                "class IRModule:\n"
                "    def __init__(self, name): self.functions = {GlobalVar(name): PrimFunc(name)}\n"
                "class Kernel:\n"
                "    def __init__(self, prefix): self.prefix = prefix\n"
                "    def get_tir(self, *, block): return IRModule(self.prefix + str(block))\n"
                "def make(*, prefix): return Kernel(prefix)\n",
                encoding="utf-8",
            )
            entry = KernelEntry(
                file=str(path),
                function="make",
                factory_args={"prefix": "gemm_"},
                specialization={"block": 128},
            )
            resolved = resolve_kernel_entry(entry)
            self.assertEqual(resolved.artifact.prim_func_name, "gemm_128")
            self.assertEqual(resolved.artifact.selection, "implicit_singleton")

    def test_factory_argument_error_has_stable_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.py"
            path.write_text("def make(*, required): return required\n", encoding="utf-8")
            with self.assertRaises(EntryResolutionError) as caught:
                resolve_kernel_entry(KernelEntry(str(path), "make"))
            self.assertEqual(caught.exception.diagnostic.code, "ENTRY_ARGUMENT_MISSING")

    def test_source_root_supports_package_relative_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "kernels"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "helper.py").write_text("NAME = 'relative'\n", encoding="utf-8")
            path = package / "kernel.py"
            path.write_text(
                "from .helper import NAME\n"
                "class PrimFunc:\n"
                "    attrs = {'global_symbol': NAME}\n"
                "    def script(self): return NAME\n"
                "value = PrimFunc()\n",
                encoding="utf-8",
            )
            resolved = resolve_kernel_entry(
                KernelEntry(str(path), "value", source_root=str(root))
            )
            self.assertEqual(resolved.artifact.prim_func_name, "relative")


if __name__ == "__main__":
    unittest.main()
