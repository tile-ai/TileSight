"""Model-only invocation execution through existing isolated KernelCase workers."""
from pathlib import Path

from ..run import run_isolated, write_json


def execute_plan(plan, output, *, suite, tilesight_source_root=None, timeout=600,
                 analysis='structure', runner=None):
    if analysis not in ('structure', 'staged'):
        raise ValueError('unsupported analysis mode')
    runner = runner or run_isolated
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', plan)
    records = []
    for invocation in plan['invocations']:
        for occurrence in range(invocation['repeat']):
            directory = output / invocation['id'] / f'{occurrence:04d}'
            result = runner(invocation['case_id'], directory, tilesight_source_root, timeout,
                            stop_after='structure' if analysis == 'structure' else None,
                            model_route='legacy' if analysis == 'structure' else 'staged', suite_name=suite)
            actual_case = (result.get('identity') or {}).get('case')
            from ..core import digest
            identity = result.get('identity') or {}
            mismatch = (actual_case is not None and digest(actual_case) != invocation['case_digest'])
            mismatch |= result.get('status') == 'complete' and actual_case is None
            mismatch |= actual_case is not None and result.get('case_id') != invocation['case_id']
            for key in ('snapshot_id',):
                mismatch |= key in plan and actual_case is not None and identity.get(key) != plan[key]
            mismatch |= (actual_case is not None and 'catalog_hashes' in plan and
                         identity.get('catalog_files') != plan['catalog_hashes'])
            if mismatch:
                result = dict(case_id=invocation['case_id'], status='failed', stage='invocation_identity',
                              error=dict(type='InvocationIdentityMismatch',
                                         message='Worker identity does not match the frozen invocation plan'),
                              worker_result=result)
            records.append({'invocation_id': invocation['id'], 'occurrence': occurrence,
                            'case_id': invocation['case_id'], 'inputs': invocation['inputs'],
                            'result': result})
            write_json(output / 'progress.json', {'completed': len(records), 'records': records})
    complete = all(r['result'].get('status') == 'complete' for r in records)
    report = {'schema_version': 'tileops-invocation-results/v1', 'plan_digest': plan['digest'],
              'scenario_id': plan['id'], 'suite': suite, 'analysis': analysis,
              'status': 'completed' if complete else 'with_gaps',
              'execution_is_model_only': True, 'runtime_dispatch_verified': False,
              'op_latency': None, 'records': records}
    write_json(output / 'result.json', report)
    return report
