"""Contracts for tooling reuse; no CUDA or model implementation required."""
import hashlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
import large_tileops_cupti_worker as runtime
import large_tileops_scan_worker as model
import tileops_cupti_pytest_plugin as capture
from select_large_tileops_cases import size_evidence
from run_large_tileops_cupti import same_gpu
from summarize_large_tileops_scan import baseline_record, phase_cost_summary
from tileops_cupti_validation import build_stable_workload_identity


def identity():
    return build_stable_workload_identity(kernel_class='tileops.kernels.K', test_id='test.py::test',
        resolved_specialization={'n': 8192}, kernel_config={'threads': 128},
        call_arguments={'positional': [], 'keyword': {}},
        semantic_entry_identity={'provider_status': 'single', 'concrete_specialization_status': 'complete',
                                 'entry_id': 'tke1:'+'a'*64, 'concrete_specialization_id': 'tks1:'+'b'*64},
        gpu_architecture='sm_90a', gpu_device_class='NVIDIA H200')


def test_workers_do_not_install_duplicate_kernel_hooks():
    for module in (model, runtime):
        source = inspect.getsource(module)
        assert 'Kernel.__call__ =' not in source
        assert 'JITKernel.__call__ =' not in source
    assert 'bridge._profile_kernel = self.profile' in inspect.getsource(model)
    assert 'configure_source_capture' in inspect.getsource(runtime)


def test_fixture_binding_preserves_selected_test_identity():
    target = 'test.py::test[smoke]'
    selected = SimpleNamespace(nodeid=target, callspec=SimpleNamespace(params={'n_total': 4096}))
    other = SimpleNamespace(nodeid='test.py::test[other]')
    items = [selected, other]
    deselected = []
    config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: deselected.extend(items)))
    model.CaseSelection(target, {'n_total': 1 << 26}).pytest_collection_modifyitems(config, items)
    assert items == [selected] and deselected == [other]
    assert selected.callspec.params == {'n_total': 1 << 26}
    assert selected.nodeid == target


def test_fixture_binding_rejects_unknown_parameter():
    item = SimpleNamespace(nodeid='x', callspec=SimpleNamespace(params={}))
    config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: None))
    with pytest.raises(ValueError, match='unknown fixture parameter'):
        model.CaseSelection('x', {'n': 8192}).pytest_collection_modifyitems(config, [item])


def test_batch_is_not_reduction_width():
    assert size_evidence({'nodeid': 'tests/ops/test_group_norm.py::test',
                          'parameters': {'n': 8192, 'c': 16}}) is None
    assert size_evidence({'nodeid': 'tests/ops/test_argreduce.py::test',
                          'parameters': {'m': 128, 'n': 8192}})['value'] == 8192


def test_small_gemm_dimension_excluded():
    assert size_evidence({'nodeid': 'tests/ops/test_gemm.py::test',
                          'parameters': {'m': 16384, 'n': 4096, 'k': 8192}}) is None


def test_large_gemv_fft_grouped_fixture_metrics():
    for name, params, metric in (
        ('test_gemm.py::test_gemv_boundary_lhs_row', {'n': 8192, 'k': 8192}, 'minimum_nonunit_matrix_axes'),
        ('test_fft.py::test_fft_c2c', {'n': 8192}, 'fft_length'),
        ('test_grouped_gemm.py::test_grouped_gemm', {'batch_sum': 16384, 'N': 8192, 'K': 8192}, 'minimum_total_rows_n_k'),
    ):
        assert size_evidence({'nodeid': name, 'parameters': params})['metric'] == metric


def test_previous_model_result_is_explicitly_historical():
    result = baseline_record({'disposition': 'latency_complete', 'test_id': 'small', 'latency_best_s': 1e-6})
    assert result['status'] == 'latency_complete'
    assert result['measurement_scope'] == 'historical_model_only_original_parameters'
    assert baseline_record(None)['status'] == 'no_representative_observation'


def test_phase_summary_does_not_ignore_loop_multiplicity():
    native = {'region': {'regions': [{'kind': 'phase'}]},
              'phase_timings': [{'resources': [['ddr', 3e-6, 0], ['cuda', 1e-6, 0]]}]}
    assert phase_cost_summary({'tilesight_native_latency': native})['dominant_service'] == 'ddr'
    native['region']['regions'].append({'kind': 'loop', 'trip_count': 100})
    result = phase_cost_summary({'tilesight_native_latency': native})
    assert result['dominant_service'] is None
    assert result['service_sum_scope'] == 'unweighted_timing_records_not_whole_kernel'


def test_error_requires_three_stable_valid_sessions():
    from tools.summarize_large_tileops_scan import compare_sessions
    captures = [{'session': i, 'comparison_valid': True, 'cupti_median_s': t}
                for i, t in enumerate((1e-4, 1.01e-4, 1e-4), 1)]
    assert compare_sessions(captures, 1.2e-4)['signed_error_percent'] == pytest.approx(20)
    assert 'signed_error_percent' not in compare_sessions(captures, None)
    assert 'signed_error_percent' not in compare_sessions(captures[:2], 1.2e-4)
    captures[2]['cupti_median_s'] = 2e-4
    result = compare_sessions(captures, 1.2e-4)
    assert result['status'] == 'session_drift'
    assert 'signed_error_percent' not in result
    captures[2]['comparison_valid'] = False
    assert compare_sessions(captures, 1.2e-4)['status'] == 'insufficient_valid_sessions'


def test_repeated_session_is_not_three_independent_measurements():
    from tools.summarize_large_tileops_scan import compare_sessions
    capture = {'session': 1, 'comparison_valid': True, 'cupti_median_s': 1e-4}
    result = compare_sessions([capture, capture, capture], 1.2e-4)
    assert result['status'] == 'invalid_session_identity'
    assert 'signed_error_percent' not in result


def test_explicit_session_plan_only_repeats_requested_attempts():
    from tools.run_large_tileops_cupti import select_case_sessions
    cases = [{'case_id': 'done'}, {'case_id': 'partial'}, {'case_id': 'new'}]
    assert select_case_sessions(cases, 3) == [(r, (1, 2, 3)) for r in cases]
    plan = {'schema': 'tileops-scan-session-plan/v1', 'sessions': {'partial': [2, 3], 'new': [1, 2, 3]}}
    assert select_case_sessions(cases, 3, plan) == [(cases[1], (2, 3)), (cases[2], (1, 2, 3))]


@pytest.mark.parametrize('selection', [{}, {'unknown': [1]}, {'known': [2, 2]},
                                     {'known': [True]}, {'known': [4]}, {'known': []}])
def test_session_plan_rejects_invalid_selection(selection):
    from tools.run_large_tileops_cupti import select_case_sessions
    with pytest.raises(ValueError):
        select_case_sessions([{'case_id': 'known'}], 3,
                             {'schema': 'tileops-scan-session-plan/v1', 'sessions': selection})


def test_reviewed_exclusions_preserve_original_flags_and_allow_explicit_replacements():
    from tools.summarize_large_tileops_scan import apply_measurement_exclusions, compare_sessions
    original = [{'runtime_run': 'old', 'case_id': 'case', 'session': i,
                 'comparison_valid': True, 'cupti_median_s': 1e-4} for i in (1, 2, 3)]
    replacement = [dict(original[i - 1], runtime_run='new') for i in (2, 3)]
    document = {'schema': 'tileops-scan-measurement-exclusions/v1', 'run': 'old',
                'exclusions': [{'case_id': 'case', 'session': i, 'reason': 'external GPU occupation'} for i in (2, 3)]}
    reviewed_old = apply_measurement_exclusions(original, [document])
    assert compare_sessions(reviewed_old, 1.2e-4)['valid_session_count'] == 1
    assert 'signed_error_percent' not in compare_sessions(reviewed_old, 1.2e-4)
    reviewed = apply_measurement_exclusions(original + replacement, [document])
    result = compare_sessions(reviewed, 1.2e-4)
    assert result['session_count'] == 5
    assert result['excluded_session_count'] == 2
    assert result['effective_session_count'] == 3
    assert result['signed_error_percent'] == pytest.approx(20)
    assert all(r['comparison_valid'] for r in reviewed)
    assert all('post_capture_exclusion' not in r for r in original + replacement)
    assert 'signed_error_percent' not in compare_sessions(original + replacement, 1.2e-4)


def test_exclusion_cannot_silently_match_wrong_or_duplicate_run():
    from tools.summarize_large_tileops_scan import apply_measurement_exclusions
    original = [{'runtime_run': 'old', 'case_id': 'case', 'session': 1}]
    document = {'schema': 'tileops-scan-measurement-exclusions/v1', 'run': 'wrong',
                'exclusions': [{'case_id': 'case', 'session': 1, 'reason': 'external occupation'}]}
    with pytest.raises(ValueError, match='exactly one'):
        apply_measurement_exclusions(original, [document])
    document['run'] = 'old'
    with pytest.raises(ValueError, match='exactly one'):
        apply_measurement_exclusions(original * 2, [document])
    with pytest.raises(ValueError, match='duplicate'):
        apply_measurement_exclusions(original, [document, document])


def test_gpu_identity_is_not_just_device_model():
    assert same_gpu('3a3112ff-837c-3b87-38d1-cb203d656589', 'GPU-3a3112ff-837c-3b87-38d1-cb203d656589')
    assert not same_gpu('NVIDIA H200', 'GPU-3a3112ff-837c-3b87-38d1-cb203d656589')
    assert not same_gpu(None, 'GPU-3a3112ff-837c-3b87-38d1-cb203d656589')
    assert not same_gpu('GPU-other', 'GPU-3a3112ff-837c-3b87-38d1-cb203d656589')


def test_source_capture_reads_no_generated_artifacts(monkeypatch):
    monkeypatch.setattr(capture, '_ORIGINAL_KERNEL_CALL', None)
    monkeypatch.setattr(capture, '_SOURCE_CONTRACT', None)
    monkeypatch.setattr(capture, '_JIT_IDENTITY_CACHE', {})
    capture.configure_source_capture(capture.SourceCaptureContract(identity(), hashlib.sha256(b'primfunc').hexdigest()))
    class Kernel:
        target = 'cuda -arch=sm_90a'
        prim_func = SimpleNamespace(script=lambda: 'primfunc')
        def get_kernel_source(self, *args, **kwargs):
            raise AssertionError('must not read generated CUDA')
    result = capture._jit_kernel_identity(Kernel())
    assert result['primfunc_sha256'] == hashlib.sha256(b'primfunc').hexdigest()
    assert result['identity_scope'] == 'jit_primfunc_not_compiled_symbol'


def test_actual_jit_must_match_model(monkeypatch):
    monkeypatch.setattr(capture, '_ORIGINAL_KERNEL_CALL', None)
    monkeypatch.setattr(capture, '_SOURCE_CONTRACT', None)
    monkeypatch.setattr(capture, '_JIT_IDENTITY_CACHE', {})
    capture.configure_source_capture(capture.SourceCaptureContract(identity(), 'c'*64))
    kernel = SimpleNamespace(prim_func=SimpleNamespace(script=lambda: 'different'), target='sm_90a')
    with pytest.raises(RuntimeError, match='executed JIT PrimFunc differs'):
        capture._jit_kernel_identity(kernel)


def test_source_capture_rejects_configuration_after_install(monkeypatch):
    monkeypatch.setattr(capture, '_ORIGINAL_KERNEL_CALL', lambda: None)
    with pytest.raises(RuntimeError, match='before pytest'):
        capture.configure_source_capture(capture.SourceCaptureContract(identity(), 'c'*64))


def test_single_jit_rule_still_rejects_multiple_launches(monkeypatch):
    monkeypatch.setattr(capture, '_CURRENT_JIT_IDENTITIES', [])
    monkeypatch.setattr(capture, '_RECORD_JIT_IDENTITIES', False)
    def dispatch():
        capture._CURRENT_JIT_IDENTITIES.extend([{'id': 1}, {'id': 2}])
    with pytest.raises(RuntimeError, match='exactly one compiled TileLang kernel'):
        capture._call_with_compiled_identity(dispatch)
    assert capture._RECORD_JIT_IDENTITIES is False
