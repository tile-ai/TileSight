import hashlib
import json
import pytest
from conftest import needs_tilelang


def test_resume_preserves_original_artifacts_and_completed_worker(tmp_path):
    from tools.tileops_cases.runtime_scan import resumed_rows
    (tmp_path / 'results.json').write_text(json.dumps([
        dict(suite='examples', case='sum', status='completed', artifact_directory='/original/sum')]))
    for case, status in [('gemm', 'completed'), ('gelu', 'running')]:
        dest = tmp_path / 'examples' / case
        dest.mkdir(parents=True)
        (dest / 'result.json').write_text(json.dumps(dict(suite='examples', case=case, status=status)))
    rows = resumed_rows(tmp_path)
    assert set(rows) == {('examples', 'sum'), ('examples', 'gemm')}
    assert rows[('examples', 'sum')]['artifact_directory'] == '/original/sum'
    assert rows[('examples', 'gemm')]['origin_manifest'] == str(tmp_path / 'manifest.json')


def test_scan_counts_measurement_without_claiming_joint_association():
    from tools.tileops_cases.runtime_scan import summary
    rows = [dict(status='timeout', paths=dict(ncu=dict(status='partial', latency_s=.001))),
            dict(status='completed', paths=dict(model=dict(status='complete',
                estimate=dict(kernel_body_s=.002)), joint=dict(status='unassociated',
                comparison=dict(joint_kernel_s=.003), association=dict(status='mismatched'))))]
    result = summary(rows)
    assert result['paths']['ncu']['latency_count'] == 1
    assert result['paths']['model']['latency_count'] == 1
    assert result['paths']['joint']['latency_count'] == 0


@needs_tilelang
def test_runtime_frozen_primfunc_is_exact_and_digest_checked(tmp_path):
    from tilelang import tvm
    from tools.tileops_cases.runtime_entry import detached_primfunc
    t = tvm.tirx
    prim = t.PrimFunc([], t.Evaluate(0)).with_attr('global_symbol', 'test_kernel')
    data = tvm.ir.save_json(prim).encode()
    path = tmp_path / 'primfunc.json'
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    assert tvm.ir.structural_equal(detached_primfunc(path, digest), prim)
    path.write_bytes(data + b' ')
    with pytest.raises(ValueError, match='digest mismatch'):
        detached_primfunc(path, digest)
