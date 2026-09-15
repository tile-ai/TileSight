"""CPU contracts for the explicit source suite; no TileOps/GPU import required."""
from __future__ import annotations

import copy
import functools
import inspect
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.tileops_cases import core, run


class FakeJit:
    def __init__(self):
        self.signature = inspect.signature(lambda block=4: None)
        self.calls = []

    def get_tir(self, **kwargs):
        self.calls.append(kwargs)
        return ('prim', kwargs)

    def __call__(self, *args, **kwargs):
        raise AssertionError('model must never compile via JIT __call__')

    def compile(self, *args, **kwargs):
        raise AssertionError('model must never compile')


class ExplicitTileOpsCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite, cls.snapshot = core.load_suite()

    def test_real_snapshot_and_registered_cases(self):
        self.assertEqual(len(self.snapshot['files']), 317)
        self.assertGreaterEqual(len(self.suite['cases']), 243)
        self.assertEqual(self.snapshot['commit'], 'ec7637d9bc886aceb861a4c99782ac9b42c614cf')
        self.assertTrue(all(c['selection'].startswith('explicit_') for c in self.suite['cases']))

    def test_list_check_requires_no_tileops_import(self):
        code = "from tools.tileops_cases.core import load_suite; import sys; load_suite(); assert not any(k == 'tileops' or k.startswith('tileops.') for k in sys.modules)"
        subprocess.run([sys.executable, '-c', code], check=True, cwd=core.ROOT.parents[1])

    def test_original_source_is_present(self):
        self.assertIn('src/tileops/utils/__init__.py', self.snapshot['files'])
        self.assertIn('src/tileops/manifest/gemm.yaml', self.snapshot['files'])
        self.assertIn('LICENSE', self.snapshot['files'])
        self.assertTrue(any(p.endswith('.h') for p in self.snapshot['files']))

    def test_snapshot_disables_git_line_ending_conversion(self):
        result = subprocess.check_output([
            'git', 'check-attr', 'text', '--',
            'tools/tileops_cases/sources/src/tileops/utils/__init__.py'],
            cwd=core.ROOT.parents[1], text=True)
        self.assertTrue(result.strip().endswith(': text: unset'))

    def test_direct_jit_only_get_tir(self):
        jit = FakeJit()
        case = {'builder': {'form': 'jit', 'arguments': {}, 'tir_arguments': {'block': 8}}}
        with patch.object(core, 'resolve_symbol', return_value=jit):
            actual, prim = core.build_source(case)
        self.assertIs(actual, jit)
        self.assertEqual(prim, ('prim', {'block': 8}))

    def test_lru_wrapped_jit_is_not_invoked(self):
        jit = FakeJit()
        wrapper = functools.lru_cache()(jit)
        self.assertIs(core.find_jit(wrapper), jit)

    def test_factory_is_called_once_then_get_tir(self):
        jit = FakeJit()
        factory_calls = []

        def factory(size):
            factory_calls.append(size)
            return jit

        case = {'builder': {'form': 'factory_to_jit', 'arguments': {'size': 9}, 'tir_arguments': {'block': 2}}}
        with patch.object(core, 'resolve_symbol', return_value=factory):
            core.build_source(case)
        self.assertEqual(factory_calls, [9])
        self.assertEqual(jit.calls, [{'block': 2}])

    def test_factory_form_cannot_call_jit(self):
        case = {'builder': {'form': 'factory_to_jit', 'arguments': {}, 'tir_arguments': {}}}
        with patch.object(core, 'resolve_symbol', return_value=FakeJit()):
            with self.assertRaisesRegex(TypeError, 'must not call a JIT'):
                core.build_source(case)

    def test_missing_or_extra_arguments_fail(self):
        case = {'builder': {'form': 'jit', 'arguments': {}, 'tir_arguments': {'unknown': 4}}}
        with patch.object(core, 'resolve_symbol', return_value=FakeJit()):
            with self.assertRaises(TypeError):
                core.build_source(case)

    def test_cross_checkout_is_rejected(self):
        module = types.ModuleType('tileops')
        module.__file__ = '/some/other/tileops/__init__.py'
        with patch.dict(sys.modules, {'tileops': module}):
            with self.assertRaisesRegex(RuntimeError, 'another TileOps'):
                core.prepare_imports()

    def test_source_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            core.inside(core.ROOT, '../outside')

    def test_duplicate_yaml_keys_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'bad.yaml'
            file.write_text('a: 1\na: 2\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                core.load_yaml(file)

    def test_input_value_matches_runtime_recipe(self):
        case = copy.deepcopy(self.suite['cases'][1])
        case['input_values']['seq_len_q'] = 4096
        with self.assertRaisesRegex(ValueError, 'disagree'):
            core.validate_case(case, self.snapshot)

    def test_unknown_shim_rejected(self):
        case = copy.deepcopy(self.suite['cases'][0])
        case['builder']['shim'] = 'execute_forward'
        with self.assertRaisesRegex(ValueError, 'unknown fixture shim'):
            core.validate_case(case, self.snapshot)

    def test_uniform_fixture_requires_finite_value(self):
        original = next(c for c in self.suite['cases'] if c['inputs'][0]['recipe'] == 'uniform')
        for value in (None, True, float('nan'), float('inf')):
            case = copy.deepcopy(original)
            case['inputs'][0]['value'] = value
            with self.assertRaisesRegex(ValueError, 'finite numeric'):
                core.validate_case(case, self.snapshot)

    def test_registered_body_must_be_in_source_snapshot(self):
        case = copy.deepcopy(next(c for c in self.suite['cases']
                                  if c['builder'].get('shim') == 'registered_unary_regcopy'))
        case['builder']['arguments']['body_symbol'] = 'Missing.original_body'
        with self.assertRaisesRegex(ValueError, 'original frozen source'):
            core.validate_case(case, self.snapshot)

    def test_profile_calls_existing_formal_api_and_passes_values(self):
        received = {}

        def profile(prim, **kwargs):
            received.update(kwargs)
            return types.SimpleNamespace(payload=lambda: {'status': 'complete'})

        module = types.ModuleType('tilesight_for_tilelang.model.api')
        module.profile_source_primfunc = profile
        case = self.suite['cases'][1]
        with patch.dict(sys.modules, {'tilesight_for_tilelang.model.api': module}):
            result = core.profile_case(case, object())
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(received['input_values'], {'seq_len_q': 8192, 'seq_len_kv': 8192})
        self.assertEqual(received['model_parameters'], {})
        self.assertNotIn('gemm', received)

    def test_kernel_labels_do_not_route_model(self):
        case = copy.deepcopy(self.suite['cases'][1])
        case['kernel']['symbol'] = 'unrelated_label'
        captured = []
        module = types.ModuleType('tilesight_for_tilelang.model.api')
        module.profile_source_primfunc = lambda *a, **k: (captured.append(k) or types.SimpleNamespace(payload=lambda: {}))
        with patch.dict(sys.modules, {'tilesight_for_tilelang.model.api': module}):
            core.profile_case(case, object())
        self.assertEqual(captured[0]['kernel_id'], case['id'])

    def test_identity_changes_with_config_and_input_values(self):
        case = copy.deepcopy(self.suite['cases'][1])
        with patch.object(core, 'adapter_revision', return_value='frozen'):
            first = core.identity(case, self.snapshot, 'tir')
            case['builder']['tir_arguments']['block_N'] = 64
            second = core.identity(case, self.snapshot, 'tir')
        self.assertNotEqual(first['digest'], second['digest'])
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_model_failure_has_boundary_and_error(self):
        with tempfile.TemporaryDirectory() as directory:
            args = types.SimpleNamespace(case='missing', output=Path(directory), tilesight_source_root=None)
            code = run.model_worker(args)
            result = json.loads((Path(directory) / 'result.json').read_text())
        self.assertEqual(code, 1)
        self.assertEqual(result['error']['boundary'], 'case.validate')

    def test_capture_requires_device_identity(self):
        with self.assertRaises(SystemExit):
            run.main(['cupti', '--case', 'x', '--output', 'unused'])


if __name__ == '__main__':
    unittest.main()
