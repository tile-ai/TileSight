"""Current source-model callback for the existing TileOps dispatch plugin."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import time
import traceback
from pathlib import Path

import pytest

from collect_large_tileops_cases import encode


class CaseSelection:
    """Bind one explicit fixture after TileOps validates its full test group."""

    def __init__(self, target, overrides):
        self.target = target
        self.overrides = overrides

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        from tileops_fixture_source import describe_fixture, canonical_test_id
        for item in items:
            if getattr(item, 'path', None):
                source = describe_fixture(item.path, tileops_root=Path.cwd(),
                                          adapter_root=Path(__file__).resolve().parents[1])
                item._nodeid = canonical_test_id(source, item.nodeid)
        excluded = [item for item in items if item.nodeid != self.target]
        items[:] = [item for item in items if item.nodeid == self.target]
        config.hook.pytest_deselected(items=excluded)
        if len(items) != 1:
            raise ValueError(f'expected exactly one selected case: {self.target}')
        self.fixture_parameters = encode(dict(getattr(getattr(items[0], 'callspec', None), 'params', {})))
        self.fixture_source = None
        if getattr(items[0], 'path', None):
            from tileops_fixture_source import describe_fixture

            path = Path(items[0].path)
            self.fixture_source = describe_fixture(path, tileops_root=Path.cwd(),
                                                   adapter_root=Path(__file__).resolve().parents[1])
        for key, value in self.overrides.items():
            if key not in items[0].callspec.params:
                raise ValueError(f'unknown fixture parameter: {key}')
            items[0].callspec.params[key] = value


class Observer(CaseSelection):
    def __init__(self, output, target, overrides, *, revision=None, model_input_values=None):
        super().__init__(target, overrides)
        self.output = output
        self.revision = revision
        self.model_input_values = {} if model_input_values is None else model_input_values
        if not isinstance(self.model_input_values, dict):
            raise ValueError('model_input_values must be an object')
        self.record = {'status': 'kernel_not_reached', 'test_reports': [],
                       'parameter_overrides': overrides, 'test_id': target,
                       'bridge_contract': 'existing-tileops-plugins/source-v1'}
        self.record['model_input_values'] = self.model_input_values

    def save(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(self.record, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')

    def pytest_configure(self, config):
        import tileops_scan_pytest_plugin as bridge
        self.previous = bridge._profile_kernel
        bridge._profile_kernel = self.profile

    def profile(self, kernel, *, numeric, call_args=(), call_kwargs=None):
        import tileops_scan_pytest_plugin as bridge
        import tileops_cupti_pytest_plugin as capture
        from tileops_cupti_validation import build_stable_workload_identity
        from tilesight_for_tilelang._tileops.entry_provider import encode_entry_resolution
        from tileops_checkout import checked_entry_provider
        from tilesight_for_tilelang.source_profile import profile_source_primfunc

        started = time.monotonic()
        import torch
        self.record['input_recipe'] = {'test_id': self.target, 'test_source': self.fixture_source,
                                     'original_fixture_parameters': self.fixture_parameters,
                                     'parameter_overrides': self.overrides,
                                     'torch_initial_seed': torch.initial_seed(),
                                     'torch_version': torch.__version__,
                                     'generator': 'recorded test body and pytest fixtures; source hash identifies official or supplemental recipe'}
        kwargs = dict(call_kwargs or {})
        self.record.update(kernel_class=bridge._type_id(kernel), config=encode(kernel.config),
                           build_observations=list(bridge._CURRENT_BUILDS),
                           arguments={'positional': capture._json_value(call_args), 'keyword': capture._json_value(kwargs)},
                           attributes=encode({k: v for k, v in vars(kernel).items() if type(v) in (int, float, bool, str)}))
        self.record['status'] = 'entry_resolution'
        self.save()
        try:
            provider, identity = checked_entry_provider(kernel, expected_revision=self.revision)
            self.record['checkout_identity'] = identity
            resolution = provider.resolve(kernel, call_args=call_args, call_kwargs=kwargs)
            self.record['entry_resolution'] = encode_entry_resolution(resolution)
            self.record.update(entry_status=resolution.status, candidate_count=len(resolution.candidates))
            if resolution.status != 'single' or len(resolution.candidates) != 1:
                self.record['status'] = 'entry_unavailable_or_multiple'
                return self.record
            candidate = resolution.candidates[0]
            script = candidate.prim_func.script()
            self.output.with_suffix('.tir.txt').write_text(script, encoding='utf-8')
            self.record['primfunc_sha256'] = hashlib.sha256(script.encode()).hexdigest()
            parameters = {}
            sources = [vars(kernel), dict(kernel.config), dict(candidate.builder_kwargs or {}),
                       inspect.signature(kernel.forward).bind_partial(*call_args, **kwargs).arguments]
            for source in sources:
                for key, value in source.items():
                    if type(value) not in (int, bool, str, float):
                        continue
                    if key in parameters and parameters[key] != value:
                        raise ValueError(f'conflicting source parameter: {key}')
                    parameters[key] = value
            self.record['parameters'] = encode(parameters)
            entry_identity = {'provider_status': 'single', 'concrete_specialization_status': 'complete',
                              'entry_id': candidate.entry_id, 'concrete_specialization_id': candidate.concrete_specialization_id}
            self.record['stable_workload_identity'] = build_stable_workload_identity(
                kernel_class=self.record['kernel_class'], test_id=self.target,
                resolved_specialization=encode(parameters), kernel_config=capture._json_value(kernel.config),
                call_arguments=self.record['arguments'], semantic_entry_identity=entry_identity,
                gpu_architecture='sm_90a', gpu_device_class='NVIDIA H200',
                model_input_values=self.model_input_values)
            self.record['status'] = 'model_running'
            # Kernel.forward arguments are a wrapper ABI: output allocation and
            # argument reordering can insert/change PrimFunc positions. Preserve
            # the observed recipe, but do not pretend that it is a TIR ABI map.
            self.record['runtime_arguments_binding'] = 'wrapper_arguments_not_mapped_to_primfunc'
            self.save()
            profile = profile_source_primfunc(candidate.prim_func, kernel_id=self.record['kernel_class'],
                        model_parameters=parameters, specialization=parameters, source_ref=candidate.entry_id,
                        input_values=self.model_input_values)
            payload = profile.payload()
            self.output.with_suffix('.profile.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
            self.record.update(status=payload['status'], latency=payload['results']['kernel_body_latency'],
                               semantic_summary=payload['semantic_summary'], source_dag=payload['source_dag'])
        except Exception as error:
            self.record.update(status='exception', error_type=type(error).__qualname__, error=str(error), traceback=traceback.format_exc())
            from tilesight_for_tilelang.workload_values import SourceValueError
            if isinstance(error, SourceValueError):
                self.record['source_value_error'] = error.payload()
        finally:
            self.record['wall_seconds'] = time.monotonic() - started
            self.save()
        return self.record

    def pytest_unconfigure(self, config):
        import tileops_scan_pytest_plugin as bridge
        bridge._profile_kernel = self.previous
        self.save()

    def pytest_runtest_logreport(self, report):
        self.record['test_reports'].append({'nodeid': report.nodeid, 'when': report.when,
                                           'outcome': report.outcome, 'detail': str(report.longrepr) if report.longrepr else None})
        self.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overrides', default='{}')
    parser.add_argument('--tileops-revision', required=True)
    parser.add_argument('--model-input-values', default='{}')
    parser.add_argument('--test-file', type=Path)
    args, remaining = parser.parse_known_args()
    target, = remaining
    os.environ['TILESIGHT_TILEOPS_PROFILE_MODE'] = 'ir-only'
    os.environ['TILESIGHT_TILEOPS_CAPTURE'] = str(args.output.with_suffix('.dispatch.json'))
    test_entry = (str(args.test_file) + '::' + target.split('::', 1)[1].split('[')[0]
                  if args.test_file else target.split('[')[0])
    raise SystemExit(pytest.main(['-p', 'tileops_scan_pytest_plugin', '-q', '--disable-warnings', test_entry],
                                plugins=[Observer(args.output, target, json.loads(args.overrides),
                                                  revision=args.tileops_revision,
                                                  model_input_values=json.loads(args.model_input_values))]))
