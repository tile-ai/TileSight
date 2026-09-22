"""Tools-only accidental compile guard; no compiler process is launched."""
import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from tools.tileops_cases.model_guard import ModelOnlyGuard, ModelOnlyCompileForbidden


@contextmanager
def fake_compiler():
    names = ('tilelang', 'tilelang.jit', 'tilelang.jit.kernel', 'tilelang.engine',
             'tilelang.engine.lower', 'tilelang.contrib', 'tilelang.contrib.nvcc',
             'tilelang.backend', 'tilelang.backend.device_codegen', 'torch', 'torch.cuda')
    modules = {name: types.ModuleType(name) for name in names}
    def pure(*args, **kwargs):
        return 'ir'
    def compile_fn(*args, **kwargs):
        return 'compiled'
    class JITImpl:
        def get_tir(self):
            return 'ir'
        def compile(self):
            return 'compiled'
        def __call__(self):
            return 'cached-kernel'  # deliberately never calls compile
    class JITKernel:
        def __call__(self):
            return 'executed'
    class DeviceCodegen:
        def lower(self):
            return 'codegen'
    modules['tilelang.jit'].JITImpl = JITImpl
    modules['tilelang.jit'].compile = compile_fn
    modules['tilelang'].compile = compile_fn
    modules['tilelang.jit.kernel'].JITKernel = JITKernel
    modules['tilelang.backend.device_codegen'].DeviceCodegen = DeviceCodegen
    modules['tilelang.engine.lower'].lower_to_host_device_ir = pure
    for name in ('lower', 'device_codegen', 'device_codegen_without_compile', 'host_codegen'):
        setattr(modules['tilelang.engine.lower'], name, lambda: 'codegen')
    modules['tilelang.contrib.nvcc'].compile_cuda = lambda: 'cubin'
    modules['torch.cuda']._lazy_init = lambda: 'gpu'
    with patch.dict(sys.modules, modules):
        yield modules


class ModelGuardTests(unittest.TestCase):
    def test_ir_and_git_allowed_and_all_patches_restored(self):
        popen = subprocess.Popen.__init__
        system = os.system
        with fake_compiler() as modules:
            jit = modules['tilelang.jit'].JITImpl()
            original_compile = modules['tilelang'].compile
            original_call = type(jit).__call__
            with ModelOnlyGuard():
                self.assertEqual(jit.get_tir(), 'ir')
                self.assertEqual(modules['tilelang.engine.lower'].lower_to_host_device_ir(), 'ir')
                self.assertIn('git version', subprocess.check_output(['git', '--version'], text=True))
            self.assertIs(type(jit).__call__, original_call)
            self.assertIs(modules['tilelang'].compile, original_compile)
            self.assertEqual(jit(), 'cached-kernel')
        self.assertIs(subprocess.Popen.__init__, popen)
        self.assertIs(os.system, system)

    def test_compile_cache_call_codegen_and_gpu_blocked(self):
        with fake_compiler() as modules:
            jit = modules['tilelang.jit'].JITImpl()
            kernel = modules['tilelang.jit.kernel'].JITKernel()
            codegen = modules['tilelang.backend.device_codegen'].DeviceCodegen()
            calls = [jit.compile, lambda: jit(), lambda: kernel(),
                     lambda: modules['tilelang'].compile(),
                     lambda: modules['tilelang.engine.lower'].lower(),
                     lambda: modules['tilelang.engine.lower'].device_codegen_without_compile(),
                     lambda: modules['tilelang.contrib.nvcc'].compile_cuda(),
                     lambda: codegen.lower(), lambda: modules['torch.cuda']._lazy_init()]
            # Resolve methods *inside* guard, as worker sources are imported there.
            calls[0] = lambda: jit.compile()
            for call in calls:
                with self.subTest(call=call), self.assertRaises(ModelOnlyCompileForbidden):
                    with ModelOnlyGuard():
                        call()

    def test_swallowed_violation_is_sticky_and_restores(self):
        with fake_compiler() as modules:
            with self.assertRaises(ModelOnlyCompileForbidden) as caught:
                with ModelOnlyGuard():
                    try:
                        modules['tilelang'].compile()
                    except RuntimeError:
                        pass
            self.assertEqual(caught.exception.payload()['code'], 'MODEL_ONLY_COMPILE_FORBIDDEN')
            self.assertEqual(modules['tilelang'].compile(), 'compiled')

    def test_external_compilers_blocked_before_process_launch(self):
        commands = [['nvcc', '--version'], ['/usr/local/cuda/bin/ptxas', 'x.ptx'],
                    ['sh', '-c', 'nvcc --version'], 'echo allowed; ptxas x.ptx',
                    [r'C:\CUDA\bin\nvcc.exe', 'x.cu']]
        with fake_compiler():
            for command in commands:
                with self.subTest(command=command), patch.object(subprocess.Popen, '__init__') as launch:
                    with self.assertRaises(ModelOnlyCompileForbidden):
                        with ModelOnlyGuard():
                            subprocess.Popen(command)
                    launch.assert_not_called()
            with patch.object(os, 'system') as launch:
                with self.assertRaises(ModelOnlyCompileForbidden):
                    with ModelOnlyGuard():
                        os.system('ptxas x.ptx')
                launch.assert_not_called()

    def test_setup_failure_restores_process_guard(self):
        original = subprocess.Popen.__init__
        with patch('tools.tileops_cases.model_guard.importlib.import_module', side_effect=ImportError('missing')):
            with self.assertRaises(ImportError):
                with ModelOnlyGuard():
                    pass
        self.assertIs(subprocess.Popen.__init__, original)

    def test_batch_does_not_adopt_retained_complete_profile_after_rejection(self):
        from tools.tileops_cases import batch, ncu
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            args = argparse.Namespace(model_only=True, tilesight_source_root='unused', timeout=1)
            def rejected(*unused):
                ncu.write(output / 'model' / 'profile.json', {'status': 'complete'})
                ncu.write(output / 'model' / 'result.json', {'status': 'failed'})
                return {'status': 'failed', 'returncode': 1}
            with patch.object(batch, 'execute', side_effect=rejected):
                row = batch.run_case({'id': 'case', 'op': 'op', 'kernel': {}}, args, output, {})
            self.assertEqual(row['stages']['model']['status'], 'failed')
            self.assertNotIn('model_seconds', row)

    @unittest.skipUnless(importlib.util.find_spec('tilelang'), 'TileLang not installed')
    def test_real_get_tir_and_ir_lowering_remain_allowed(self):
        import tilelang
        import tilelang.language as T
        with ModelOnlyGuard():
            @tilelang.jit
            def builder():
                @T.prim_func
                def kernel(A: T.Tensor((32,), 'float32'), B: T.Tensor((32,), 'float32')):
                    with T.Kernel(1, threads=32):
                        for i in T.Parallel(32):
                            B[i] = A[i]
                return kernel
            prim = builder.get_tir()
            lowering = importlib.import_module('tilelang.engine.lower')
            target = tilelang.tvm.target.Target({'kind': 'cuda', 'arch': 'sm_90'})
            with target:
                result = lowering.lower_to_host_device_ir(prim, target=target)
            self.assertEqual(len(result), 5)


if __name__ == '__main__':
    unittest.main()
