from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tilesight_for_tilelang.compiler import (
    TileLangCompiler,
    _cuobjdump_resource_attributes,
    _host_dynamic_smem,
    _ptxas_resource_attributes,
)


class PrimFunc:
    def script(self):
        return "fake tir"


class Compiled:
    n_regs = 240
    n_spills = 0
    n_max_threads = 256

    def get_kernel_source(self, *, kernel_only):
        self.kernel_only = kernel_only
        return "__global__ void kernel() {}"

    def export_library(self, path):
        Path(path).write_bytes(b"binary")


class CompilerTest(unittest.TestCase):
    def test_compiler_metadata_parsers(self):
        host = """
        (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)49152);
        TVMFFIFunctionCall(kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result);
        """
        self.assertEqual(_host_dynamic_smem(host, 3), 49152)
        attributes = _ptxas_resource_attributes(
            "0 bytes spill stores, 0 bytes spill loads\n"
            "Used 240 registers, used 4 barriers, 1024 bytes smem"
        )
        self.assertEqual(attributes["n_regs"], 240)
        self.assertEqual(attributes["static_smem_bytes"], 1024)
        exact = _cuobjdump_resource_attributes(
            "Resource usage:\n"
            " Common:\n"
            "  GLOBAL:0\n"
            " Function _main_kernel:\n"
            "  REG:168 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:576\n"
        )
        self.assertEqual(
            exact,
            {
                "n_regs": 168,
                "static_smem_bytes": 1024,
                "resource_function_name": "_main_kernel",
                "resource_metadata_source": "cuobjdump_dump_resource_usage",
            },
        )

    def test_cuobjdump_parser_rejects_multi_function_resource_output(self):
        output = (
            "Function first:\n REG:32 STACK:0 SHARED:0 LOCAL:0\n"
            "Function second:\n REG:64 STACK:0 SHARED:1024 LOCAL:0\n"
        )
        self.assertEqual(_cuobjdump_resource_attributes(output), {})

    def test_compile_persist_and_verified_cache_hit(self):
        calls = []

        def compile_fake(prim_func, **options):
            calls.append(options)
            return Compiled()

        fake_tilelang = SimpleNamespace(__version__="0.test", compile=compile_fake)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"tilelang": fake_tilelang}):
            cache = Path(directory) / "cache"
            artifacts = Path(directory) / "artifacts"
            compiler = TileLangCompiler(cache_dir=cache)
            first = compiler.compile(PrimFunc(), target_arch="sm_90a", artifact_dir=artifacts)
            self.assertIsNotNone(first.artifact)
            self.assertFalse(first.artifact.cache_hit)
            self.assertEqual(first.artifact.function_attributes["n_regs"], 240)
            self.assertIsNotNone(first.artifact.binary_hash)
            self.assertEqual(first.artifact.binary_provenance, "tilelang_export_library")
            self.assertTrue(Path(first.artifact.binary_path).is_file())
            second = compiler.compile(PrimFunc(), target_arch="sm_90a", artifact_dir=artifacts)
            self.assertTrue(second.artifact.cache_hit)
            self.assertEqual(len(calls), 1)

    def test_corrupt_source_is_rejected(self):
        fake_tilelang = SimpleNamespace(__version__="0.test", compile=lambda *args, **kwargs: Compiled())
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"tilelang": fake_tilelang}):
            compiler = TileLangCompiler(cache_dir=directory)
            compiler.compile(PrimFunc(), target_arch="sm_90a")
            cache_directory = next(Path(directory).iterdir())
            (cache_directory / "device_source.cu").write_text("tampered", encoding="utf-8")
            second = compiler.compile(PrimFunc(), target_arch="sm_90a")
            self.assertFalse(second.artifact.cache_hit)
            self.assertTrue(any(item.code == "COMPILATION_CACHE_CORRUPT" for item in second.diagnostics))

    def test_artifact_request_recompiles_source_only_cache_entry(self):
        calls = []

        def compile_fake(*args, **kwargs):
            calls.append(kwargs)
            return Compiled()

        fake_tilelang = SimpleNamespace(__version__="0.test", compile=compile_fake)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"tilelang": fake_tilelang}):
            compiler = TileLangCompiler(cache_dir=Path(directory) / "cache")
            source_only = compiler.compile(PrimFunc(), target_arch="sm_90a")
            self.assertEqual(source_only.artifact.binary_storage, "none")
            persistent = compiler.compile(
                PrimFunc(),
                target_arch="sm_90a",
                artifact_dir=Path(directory) / "artifacts",
            )
            self.assertEqual(len(calls), 2)
            self.assertEqual(persistent.artifact.binary_storage, "external")
            self.assertTrue(any(item.code == "COMPILATION_CACHE_ARTIFACT_MISS" for item in persistent.diagnostics))


if __name__ == "__main__":
    unittest.main()
