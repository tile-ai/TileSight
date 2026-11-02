"""Four-example snapshots for per-pass WS regression review (no GPU/NCU).

Run from an activated native checkout. Optional --baseline compares model
results and source workload with a previous snapshot, retaining full reports.
"""
import argparse
import json
import html
from pathlib import Path
from unittest.mock import patch
import importlib
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--require-complete', action='store_true', help='Require all four model results and traces')
    args = parser.parse_args()
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.structure_pass import structure_report
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name in ('gemm', 'gqa', 'gelu', 'sum'):
        products = {}
        def capture(stage, original):
            def run(*a, **kw):
                value = original(*a, **kw)
                products[stage] = value
                return value
            return run
        structure = importlib.import_module('tilesight_for_tilelang.semantics.structure_pass')
        selection = importlib.import_module('tilesight_for_tilelang.semantics.branch_selection')
        execution = importlib.import_module('tilesight_for_tilelang.semantics.scheduling_plan')
        from tilesight_for_tilelang.semantics.scheduling_plan.reporting import execution_structure_report
        from tilesight_for_tilelang.semantics.scheduling_plan import pipeline_analysis_report
        start = time.monotonic()
        with patch.object(structure, 'normalize_structure', capture('structure', structure.normalize_structure)), \
             patch.object(selection, 'select_branches', capture('selection', selection.select_branches)), \
             patch.object(execution, 'normalize_execution_structure', capture('P1', execution.normalize_execution_structure)), \
             patch.object(execution, 'analyze_pipeline_scopes', capture('P2', execution.analyze_pipeline_scopes)):
            profile = profile_staged_request(request(name))
        output = args.output_dir / name
        payload = write_staged_bundle(profile, output)
        if args.require_complete:
            import math
            assert payload['status'] == 'complete', (name, payload['failure'], payload['requirements'])
            assert math.isfinite(payload['estimate']['kernel_body_s']) and payload['estimate']['kernel_body_s'] > 0
            assert profile.table.digest == profile.binding.table_digest
            assert (output / 'trace.perfetto.json').is_file()
        for stage, report in (('structure', structure_report), ('selection', branch_selection_report), ('P1', execution_structure_report), ('P2', pipeline_analysis_report)):
            if stage in products:
                encoded = json.dumps(report(products[stage]), indent=2)
                (output / (stage + '.json')).write_text(encoded)
                (output / (stage + '.html')).write_text(
                    '<!doctype html><meta charset="utf-8"><title>' + stage + ' report</title>'
                    '<style>body{font:14px system-ui;margin:32px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
                    '<h1>' + stage + ' — ' + name + '</h1><pre>' + html.escape(encoded) + '</pre>', encoding='utf-8')
        (output / 'workload.json').write_text(json.dumps(profile.work_report, indent=2))
        summary = dict(status=payload['status'], failure=payload['failure'], estimate=payload['estimate'],
                       workload=profile.work_report, seconds=round(time.monotonic()-start, 3))
        selected = products.get('selection')
        inactive = {n.occurrence for n in walk_structure(selected.normalized_root) if n.context.empty} if selected else set()
        summary['inactive_work_ids'] = sorted(operation_identity(s) for s in selected.operation_sites
                                               if s.occurrence in inactive) if selected else []
        if args.baseline:
            old = json.loads((args.baseline / 'summary.json').read_text())[name]
            # Pending WS at baseline must not turn into failed execution;
            # advancing pending to complete is permitted by later stages.
            assert summary['failure'] == old['failure'], (name, summary['failure'])
            if old['status'] == 'complete':
                assert summary['status'] == 'complete' and summary['estimate'] == old['estimate'], name
            before = {o['source_id']: o for o in old['workload']['operations']}
            after = {o['source_id']: o for o in summary['workload']['operations']}
            assert before.keys() <= after.keys(), (name, 'source work removed')
            changes = []
            for key, previous in before.items():
                current = after[key]
                if all(previous[field] == current.get(field) for field in previous):
                    continue
                if key in summary['inactive_work_ids'] and current.get('activation') == 'inactive':
                    assert not current['formulas'] and not current['issues'], (name, key)
                    changes.append(dict(source_id=key, reason='inactive_work_not_evaluated'))
                    continue
                if previous['scalar_count'] is None and current.get('scalar_count') is not None and all(
                        previous[f] == current.get(f) for f in previous if f != 'scalar_count'):
                    # Conditional membership can become exact without changing
                    # any cost quantity (e.g. collective copy or barrier).
                    changes.append(dict(source_id=key, reason='conditional_membership_count_bound',
                                        before=previous['scalar_count'], after=current['scalar_count']))
                    continue
                allowed = {'scalar_count', 'formulas', 'issues'}
                assert current.get('role_ref') and previous['issues'] == ['logical_elements_with_partial_participants'] and not current['issues'], (name, key, previous, current)
                assert all(previous[f] == current.get(f) for f in previous if f not in allowed), (name, key)
                assert previous['scalar_count'] is None and current['scalar_count'] is not None, (name, key)
                changes.append(dict(source_id=key, reason='exact_role_logical_domain_bound', before=previous, after=current))
            additions = after.keys() - before.keys()
            value_references = {k for k in additions if after[k]['family'] == 'value_reference'
                and after[k]['name'] in ('tl.infinity', 'tirx.infinity')
                and not after[k]['formulas'] and not after[k]['issues']}
            assert additions <= set(summary['inactive_work_ids']) | value_references, (name, 'new active source work')
            assert {k:v for k,v in summary['workload'].items() if k not in ('operations', 'ws_scopes')} == {
                k:v for k,v in old['workload'].items() if k not in ('operations', 'ws_scopes')}, (name, 'inherited work findings changed')
            summary['comparison'] = dict(existing_work_unchanged=len(before)-len(changes),
                new_inactive_records=len(additions-value_references),
                new_zero_work_references=sorted(value_references), audited_work_changes=changes)
        summaries[name] = summary
        (args.output_dir / 'summary.json').write_text(json.dumps(summaries, indent=2))
        print(name, summary['status'], summary['estimate'], summary['seconds'], flush=True)


if __name__ == '__main__':
    main()
