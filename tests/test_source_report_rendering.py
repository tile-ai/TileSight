"""Source reports reuse the existing presentation layer without model execution."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tilesight_for_tilelang import build_report_view_model, render_report_html, render_report_tables
from tilesight_for_tilelang.source_cli import main


def payload():
    return {
        'schema_version': 'tilesight-tilelang-source-profile/v1', 'status': 'complete',
        'entry': {'kernel_id': '<script>alert(1)</script>'}, 'semantic_summary': {'phases': 1},
        'results': {'kernel_body_latency': {'seconds': 0.002}},
        'tilesight_native_latency': {
            'periodic_best_order': {'kernel_body_s': 0.002, 'waves': 2, 'tail_work_units': 1, 'tail_factor': 0.5},
            'periodic_worst_order': {'kernel_body_s': 0.003},
            'phase_timings': [{'source_phase_id': 'p', 'occurrence_id': 'o', 'role': 'periodic',
                'latency_s': 1e-6, 'resources': [['tensor', 1e-6, 0]],
                'operation_status': 'complete', 'memory_status': 'not_applicable'}]},
        'tilesight_periodic': {'loops': [{
            'annotation_id': 'loop', 'resolved_region_id': 'r', 'best_ii_s': 2e-6, 'worst_ii_s': 3e-6,
            'lower_bounds_s': [['resource', 1e-6], ['recurrence', 0], ['credit', 0]],
            'best_phase_starts_s': [['p', 0]],
            'phases': [{'phase_id': 'p', 'latency_s': 1e-6,
                'resources': [{'resource': 'tensor', 'service_time_s': 1e-6}]}]}]},
    }


class SourceReportRenderingTests(unittest.TestCase):
    def test_shared_renderer_preserves_values_and_escapes_html(self):
        data = payload()
        original = copy.deepcopy(data)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            html = render_report_html(data, dest / 'report.html').read_text(encoding='utf-8')
            tables = render_report_tables(data, dest / 'tables')
            self.assertEqual(json.loads((tables / 'report.json').read_text()), data)
            self.assertIn('&lt;script&gt;', html)
            self.assertNotIn('<script>alert(1)</script>', html)
            self.assertIn('Modeled kernel-body duration', html)
            self.assertIn('periodic search need not reproduce the actual schedule', html)
            self.assertIn('gray insufficient evidence, not run or not applicable', html)
            self.assertEqual(render_report_html(data, dest / 'copy.html').read_bytes(), (dest / 'report.html').read_bytes())
        self.assertEqual(data, original)
        view = build_report_view_model(data)
        self.assertEqual(view.timeline[0].duration_s, 1e-6)
        self.assertEqual(next(t for t in view.tables if t.name == 'native_grid').rows[0][1], 0.002)

    def test_partial_and_failed_render_without_fabricated_latency(self):
        for data in [dict(payload(), status='projection_unsupported', tilesight_native_latency={}, tilesight_periodic={}, results={}),
                     {'schema_version': payload()['schema_version'], 'status': 'failed', 'error': {'message': 'missing backend'}}]:
            with tempfile.TemporaryDirectory() as tmp:
                render_report_html(data, Path(tmp) / 'report.html')
                view = build_report_view_model(data)
                self.assertFalse(any(t.name == 'native_grid' for t in view.tables))

    def test_bad_timing_and_contradictory_result_rejected(self):
        for number in (float('nan'), float('inf'), -1, True):
            data = payload()
            data['tilesight_native_latency']['phase_timings'][0]['latency_s'] = number
            with self.assertRaises(ValueError):
                build_report_view_model(data)
        data = payload()
        data['results']['kernel_body_latency']['seconds'] = 99
        with self.assertRaises(ValueError):
            build_report_view_model(data)

    def test_cli_produces_html_and_tables_from_the_same_profile(self):
        fake = Mock(status='complete')
        fake.payload.return_value = payload()
        fake.digest.return_value = 'test-digest'
        with tempfile.TemporaryDirectory() as tmp, patch('tilesight_for_tilelang.source_cli.profile_source_file', return_value=fake) as run:
            dest = Path(tmp)
            args = ['kernel.py:build', '--target', 'sm_90a', '--output', str(dest / 'report.json'), '--report-html', str(dest / 'report.html'), '--report-tables', str(dest / 'tables')]
            self.assertEqual(main(args), 0)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs['target'], {'kind': 'cuda', 'arch': 'sm_90a'})
            self.assertTrue((dest / 'report.html').is_file())
            self.assertEqual(json.loads((dest / 'report.json').read_text()), json.loads((dest / 'tables/report.json').read_text()))
            # Existing HTML is protected, but successful model JSON is retained.
            self.assertEqual(main(args), 2)
            self.assertEqual(json.loads((dest / 'report.json').read_text())['status'], 'complete')
            self.assertEqual(main(args + ['--overwrite-report']), 0)

    def test_cli_rejects_colliding_targets_before_analysis(self):
        with patch('tilesight_for_tilelang.source_cli.profile_source_file') as run:
            with self.assertRaises(SystemExit):
                main(['x:y', '--target', 'sm_90a', '--output', 'same.json', '--report-html', 'same.json'])
            run.assert_not_called()

    def test_cli_preserves_missing_input_error_and_passes_explicit_values(self):
        from tilesight_for_tilelang.workload_values import SourceValueError

        error = SourceValueError('SOURCE_INPUT_REQUIRED', 'provide lengths', required_inputs=['lengths'])
        with tempfile.TemporaryDirectory() as tmp, patch('tilesight_for_tilelang.source_cli.profile_source_file', side_effect=error) as run:
            output = Path(tmp) / 'report.json'
            self.assertEqual(main(['x:y', '--target', 'sm_90a', '--output', str(output), '--input-values', '{"n": 12}']), 2)
            self.assertEqual(run.call_args.kwargs['input_values'], {'n': 12})
            self.assertEqual(json.loads(output.read_text())['error'], error.payload())

    def test_report_uses_selected_whole_scenario(self):
        data = payload()
        data['results']['kernel_body_latency'].update(seconds=0.003, selected_order='periodic_worst_order')
        view = build_report_view_model(data)
        grid = next(t for t in view.tables if t.name == 'native_grid')
        self.assertTrue(any(0.003 in row for row in grid.rows))

    def test_cli_invalid_input_values_has_specific_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'report.json'
            for value in ('[', '[1]', '{"n":NaN}', '@missing-input-values-file.json'):
                self.assertEqual(main(['x:y', '--target', 'sm_90a', '--output', str(dest), '--input-values', value]), 2)
                self.assertEqual(json.loads(dest.read_text())['error']['code'], 'SOURCE_INPUT_INVALID')


if __name__ == '__main__':
    unittest.main()
