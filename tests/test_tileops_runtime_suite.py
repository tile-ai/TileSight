"""Focused CPU checks for tools-only source/runtime scan wiring."""
import argparse
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.tileops_cases import batch, core, inventory, ncu, source_entry
from tools.tileops_cases import run


class RuntimeSuiteTests(unittest.TestCase):
    def test_inventory_distinguishes_denominators(self):
        result = inventory.build_inventory()
        self.assertEqual(result['counts']['manifest_operations'], 183)
        self.assertGreaterEqual(result['counts']['explicit_cases'], 266)
        self.assertGreater(result['counts']['kernel_class_declarations'], 200)
        self.assertGreater(result['counts']['op_kernel_associations'], 200)
        self.assertEqual(result['counts']['kernel_declarations_with_case'], 221)
        self.assertEqual(result['counts']['not_independent_kernel_declarations'], 23)
        self.assertTrue(all(row['status'] == 'case_available' for row in result['associations']))
        self.assertFalse(any(r['status'] == 'fixture_missing' for r in result['kernels']))
        excluded = [r for r in result['kernels'] if r['status'] == 'not_independent_kernel']
        self.assertTrue(all(r['exclusion']['evidence'] and not r['case_ids'] for r in excluded))
        self.assertEqual(len({r['id'] for r in result['kernels']}), len(result['kernels']))

    def test_entry_returns_same_builder_prim(self):
        case = {'id': 'fixed', 'input_values': {'n': 8}, 'target': {'architecture': 'sm_90a'}}
        prim = object()
        with patch('tools.tileops_cases.run.find_case', return_value=(case, {})), \
             patch.object(core, 'build_source', return_value=(None, prim)):
            selected = source_entry.source_case('fixed', n=8)
            self.assertIs(selected.prim_func, prim)
            self.assertIsNone(selected.target)  # explicit caller target remains a request, not fabricated builder metadata
            with self.assertRaises(ValueError):
                source_entry.source_case('fixed', n=9)

    def test_jit_options_not_rebuilt_or_dropped(self):
        jit = types.SimpleNamespace(out_idx=[3], execution_backend=None, target='auto',
            target_host=None, pass_configs={'tl.disable_tma_lower': False}, compile_flags=['--x'])
        options = ncu.configuration(jit, {'target': {'architecture': 'sm_90a'}})
        self.assertEqual(options['out_idx'], [3])
        self.assertEqual(options['pass_configs'], jit.pass_configs)
        self.assertEqual(options['compile_flags'], ['--x'])
        self.assertEqual(jit.target, {'kind': 'cuda', 'arch': 'sm_90a'})

    def test_runtime_rejects_implicit_device(self):
        args = argparse.Namespace(expected_uuid=None)
        with self.assertRaises(ValueError):
            ncu.check_device(args)

    def test_model_failure_blocks_not_runtime_failure(self):
        case = core.load_suite()[0]['cases'][0]
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(tilesight_source_root='official', timeout=20)
            with patch.object(batch, 'execute', return_value={'status': 'failed'}):
                result = batch.run_case(case, args, Path(directory), {})
        self.assertEqual(result['stages']['model']['status'], 'failed')
        for stage in ('compile', 'ncu', 'joint', 'cupti'):
            self.assertEqual(result['stages'][stage], {'status': 'not_run', 'reason': 'blocked_by_model'})

    def test_device_busy_stops_without_killing(self):
        with patch.object(batch.subprocess, 'check_output', return_value='GPU-a, 123\n'):
            with self.assertRaises(RuntimeError):
                batch.ensure_idle('GPU-a')
            batch.ensure_idle('GPU-b')

    def test_summary_keeps_all_stage_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stages = {key: {'status': 'complete'} for key in batch.STAGES}
            stages['ncu'] = {'status': 'partial'}
            stages['joint'] = {'status': 'failed'}
            row = {'case_id': 'example', 'op': 'Op', 'stages': stages, 'model_seconds': 1,
                   'cupti_seconds': 2, 'model_error_percent': -50}
            batch.save_summary(root, [row], {'counts': {'explicit_cases': 1}})
            saved = json.loads((root / 'results.json').read_text())
            self.assertEqual(saved[0]['stages']['model']['status'], 'complete')
            self.assertEqual(saved[0]['stages']['joint']['status'], 'failed')
            self.assertEqual(json.loads((root / 'coverage.json').read_text())['cupti_compared'], 1)

    def test_device_failure_and_timeout_are_batch_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch.stop_condition({'status': 'failed', 'returncode': 1}, root)
            with self.assertRaises(RuntimeError):
                batch.stop_condition({'status': 'failed', 'error_type': 'TimeoutExpired'}, root)
            (root / 'stop.json').write_text(json.dumps({'code': 'DEVICE_CONDITION_FAILED'}))
            with self.assertRaises(RuntimeError):
                batch.stop_condition({'status': 'failed', 'returncode': 2}, root)

    def test_torch_uuid_uses_same_canonical_device_as_nvidia_smi(self):
        args = argparse.Namespace(device=0, expected_uuid='GPU-abc', expected_sm_clock=1500,
                                  expected_mem_clock=3201)
        props = types.SimpleNamespace(uuid='abc', name='NVIDIA H200', multi_processor_count=132)
        torch = types.SimpleNamespace(__version__='test', cuda=types.SimpleNamespace(
            get_device_properties=lambda _: props))
        case = {'target': {'device_class': 'NVIDIA H200', 'sm_count': 132}}
        with patch.object(run.subprocess, 'check_output', return_value='GPU-abc,NVIDIA H200,1500,3201,580'):
            self.assertEqual(run.device_conditions(torch, args, case)['uuid'], 'GPU-abc')
            props.uuid = 'GPU-abc'
            self.assertEqual(run.device_conditions(torch, args, case)['uuid'], 'GPU-abc')


if __name__ == '__main__':
    unittest.main()
