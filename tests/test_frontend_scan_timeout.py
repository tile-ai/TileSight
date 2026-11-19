"""A completed frontend checkpoint is not a completed Program/analyze run."""
from tools.frontend_s3_scan import timed_out_result


def test_analyze_timeout_keeps_frontend_evidence_without_claiming_success():
    checkpoint = dict(status='completed', active_stage='analyze',
                      stages={'S7': {'status': 'completed', 'requirements': 0}},
                      assembly_requirements=[], seconds=74)
    result = timed_out_result(checkpoint, 240)
    assert result['status'] == 'timeout'
    assert result['failure_stage'] == 'analyze'
    assert result['stages'] == checkpoint['stages']
    assert result['assembly_requirements'] == []
    assert result['timeout_seconds'] == 240
    assert 'comparison_status' not in result
    assert 'active_stage' not in result
    assert checkpoint['active_stage'] == 'analyze'


def test_comparison_timeout_preserves_completed_latency():
    result = timed_out_result(dict(status='completed', active_stage='comparison', latency_s=0.5), 240)
    assert result['status'] == 'completed'
    assert result['latency_s'] == 0.5
    assert result['comparison_status'] == 'timeout'
    assert 'failure_stage' not in result


def test_missing_checkpoint_stage_does_not_guess_comparison_success():
    result = timed_out_result(dict(status='completed'), 240)
    assert result['status'] == 'timeout'
    assert result['failure_stage'] == 'unknown'
