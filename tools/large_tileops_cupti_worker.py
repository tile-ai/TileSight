"""Bind a recorded source-model case to the existing CUPTI pytest plugin."""
import argparse
import json
import os
from pathlib import Path

import pytest

import tileops_cupti_pytest_plugin as capture
from large_tileops_scan_worker import CaseSelection


class RuntimeCase(CaseSelection):
    def __init__(self, output, model, target):
        super().__init__(target, model.get('parameter_overrides', {}))
        self.output = output
        self.reports = []

    def pytest_runtest_logreport(self, report):
        self.reports.append({'nodeid': report.nodeid, 'when': report.when, 'outcome': report.outcome,
                             'detail': str(report.longrepr) if report.longrepr else None})

    def pytest_sessionfinish(self, session, exitstatus):
        payload = json.loads(self.output.read_text()) if self.output.exists() else {}
        original_digest = payload.pop('metadata_digest', None)
        payload.update(test_reports=self.reports, parameter_overrides=self.overrides,
                       status='captured_pending_test_assertions' if payload.get('measurement') else 'capture_unavailable',
                       captures=payload.get('measurement', {}).get('captured_launches'), pytest_exitstatus=int(exitstatus))
        # Digest belongs to the untouched capture JSON, not this augmented report.
        payload['capture_metadata_reference'] = {'path': str(self.output), 'metadata_digest': original_digest}
        self.output.with_suffix('.test.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    args, remaining = parser.parse_known_args()
    target, = remaining
    model = json.loads(args.model.read_text())
    if model['test_id'] != target:
        raise ValueError('runtime test differs from recorded model case')
    if model.get('model_input_values', {}) != model['stable_workload_identity'].get('model_input_values', {}):
        raise ValueError('runtime input-value recipe differs from model identity')
    if model.get('checkout_identity'):
        if os.environ.get('TILESIGHT_TILEOPS_REVISION') != model['checkout_identity']['tileops_revision']:
            raise ValueError('runtime checkout differs from model identity')
    capture.configure_source_capture(capture.SourceCaptureContract(model['stable_workload_identity'], model['primfunc_sha256']))
    os.environ['TILESIGHT_TILEOPS_CUPTI_METADATA'] = str(args.output)
    os.environ['TILESIGHT_TILEOPS_CUPTI_EXPECTED_KERNEL'] = model['kernel_class']
    from tileops_fixture_source import resolve_fixture
    test_source = model.get('input_recipe', {}).get('test_source')
    test_file = (resolve_fixture(test_source, tileops_root=Path.cwd(),
                                adapter_root=Path(__file__).resolve().parents[1]) if test_source else None)
    test_entry = (str(test_file) + '::' + target.split('::', 1)[1].split('[')[0]
                  if test_file else target.split('[')[0])
    raise SystemExit(pytest.main(['-p', 'tileops_cupti_pytest_plugin', '-q', '--disable-warnings', test_entry],
                                plugins=[RuntimeCase(args.output, model, target)]))
