"""Inspect symbolic WS candidates, stopping before experimental finite timing."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch


class P2Captured(Exception):
    pass


def check_finite_relations(plan, normalized):
    """Test oracle only: compare edge sets in original P2 coordinates."""
    from tilesight_for_tilelang.semantics.ws_projection.finite import build_finite_mapping
    finite = build_finite_mapping(plan)
    assert finite.status == 'complete', finite.issues
    assert not normalized.issues, normalized.issues
    instances = {i.instance_id: i for i in finite.instances}
    def endpoint(identity, kind):
        i = instances[identity]
        return i.event_ref, i.axis_ref, i.coordinate, kind
    expected = {(endpoint(e.source, e.source_event), endpoint(e.target, e.target_event)) for e in finite.edges}
    actual = set()
    for family in normalized.families:
        r = family.relation
        a, b = r.source_coordinates, r.target_coordinates
        assert a.count == b.count
        for n in range(a.count):
            actual.add(((r.source, r.source_loop, a.first+a.step*n, r.source_event),
                        (r.target, r.target_loop, b.first+b.step*n, r.target_event)))
    missing, extra = expected-actual, actual-expected
    assert not missing and not extra, (len(missing), len(extra), list(missing)[:2], list(extra)[:2])
    assert normalized.initial_satisfactions == finite.initial_satisfactions
    return dict(status='equal', finite_instances=len(finite.instances), edge_pairs=len(expected),
                symbolic_relation_families=len(normalized.families),
                initial_satisfactions=len(finite.initial_satisfactions))


def check_finite_work(plan, ledger, work):
    from collections import defaultdict
    from math import isclose
    from tilesight_for_tilelang.semantics.ws_projection.finite import build_finite_mapping
    from tilesight_for_tilelang.semantics.ws_projection.finite_reference import allocate_quantities
    finite = build_finite_mapping(plan)
    assert finite.status == work.status == 'complete', (finite.issues, work.issues,
        [(r.endpoint_ref, r.issues) for r in work.rows if r.issues])
    grouped = defaultdict(list)
    for instance in finite.instances:
        if instance.kind == 'thread_event' and instance.work_ownership == 'local':
            grouped[instance.endpoint_ref].append(instance)
    events = {e.event_id:e for e in plan.events}
    templates = {e.event_ref:e for e in work.events}
    rows = {r.instance_id:r for r in ledger.rows}
    checked = 0
    for endpoint, instances in grouped.items():
        quantities, issues = allocate_quantities(rows[endpoint], instances, events)
        assert not issues, (endpoint, issues)
        for instance in instances:
            source = quantities[instance.instance_id]
            target = templates[instance.event_ref].invocation_quantities
            assert len(source) == len(target)
            for a, b in zip(source, target):
                assert (a.metric, a.unit, a.basis, a.storage, a.buffer) == (b.metric, b.unit, b.basis, b.storage, b.buffer)
                assert isclose(a.value, b.value, rel_tol=1e-10, abs_tol=1e-10), (instance, a, b)
            checked += 1
    return dict(status='equal', finite_local_occurrences=checked, symbolic_event_records=len(work.events),
                ledger_rows=len(work.rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--example', action='append', choices=('gemm', 'gqa'))
    parser.add_argument('--check-finite', action='store_true',
                        help='Explicit test oracle: materialize reference after symbolic construction')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics import scheduling_plan
    from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateMap
    from tilesight_for_tilelang.semantics.ws_projection.templates import build_candidate, candidate_report
    from tilesight_for_tilelang.semantics.ws_projection.relations import normalize_relations
    from tilesight_for_tilelang.semantics.ws_projection.coordinates import project_relation
    from tilesight_for_tilelang.progress import fact
    from collections import Counter
    from tilesight_for_tilelang.semantics.workload import ws_ledger
    from tilesight_for_tilelang.semantics.ws_projection.work import bind_symbolic_work
    original = scheduling_plan.analyze_pipeline_scopes
    original_work = ws_ledger.project_ws_work
    summaries = {}
    for name in args.example or ('gemm', 'gqa'):
        captured = []
        captured_work = {}
        def capture_work(*a, **kw):
            value = original_work(*a, **kw)
            captured_work.update((w.scope_id, w) for w in value)
            return value
        def capture(execution):
            captured.append(original(execution))
            raise P2Captured('validation stop after P2; timing not invoked')
        with patch.object(scheduling_plan, 'analyze_pipeline_scopes', capture), \
             patch.object(ws_ledger, 'project_ws_work', capture_work), patch(
            'tilesight_for_tilelang.semantics.ws_projection.finite.build_finite_mapping',
            side_effect=AssertionError('symbolic candidate must not materialize finite events')):
            profile = profile_staged_request(request(name), table_only=True)
        assert profile.failure and profile.failure['stage'] == 'P2' and profile.failure['type'] == 'P2Captured', profile.failure
        analysis, = captured
        reports = []
        for plan in analysis.ws_plans:
            # This audit selects a candidate gauge explicitly. A handoff group
            # establishes association, not equal starts or operation equivalence.
            maps = {}
            for group in plan.prepared.handoff_groups:
                for axis in group.loop_refs:
                    if axis in maps:
                        raise ValueError('overlapping handoff coordinate candidates')
                    maps[axis] = CoordinateMap(axis, group.group_id)
            with patch('tilesight_for_tilelang.semantics.ws_projection.finite.build_finite_mapping',
                       side_effect=AssertionError('symbolic candidate must not materialize finite events')):
                result = build_candidate(plan, maps,
                    alignment_basis='audit candidate: original source coordinates within each P1 handoff group; '
                                    'not a proof of operation equivalence or a backend template')
                normalized = normalize_relations(plan)
                work = bind_symbolic_work(plan, captured_work[plan.scope_id])
            axis_maps = {m.axis_ref:m for m in result.coordinate_maps}
            all_relations = tuple(project_relation(f.relation, axis_maps,
                relation_ref=f.relation_ref + ':' + str(f.validity_index) + ':fragment:' + str(i),
                provenance=f.provenance)
                for i, f in enumerate(normalized.families))
            report = candidate_report(result)
            report['normalized_relations'] = fact(normalized)
            report['all_projected_relations'] = fact(all_relations)
            report['symbolic_work'] = fact(work)
            report['summary']['work_status'] = work.status
            report['summary']['work_row_issues'] = dict(Counter(x for r in work.rows for x in r.issues))
            report['summary']['work_event_records'] = len(work.events)
            report['summary']['work_ledger_rows'] = len(work.rows)
            report['summary']['normalized_relation_families'] = len(normalized.families)
            report['summary']['normalization_issues'] = len(normalized.issues)
            report['summary']['all_relation_kinds'] = dict(Counter(r.kind for r in all_relations))
            if args.check_finite:
                report['summary']['finite_oracle'] = check_finite_relations(plan, normalized)
                report['summary']['finite_work_oracle'] = check_finite_work(plan, captured_work[plan.scope_id], work)
            reports.append(report)
        (args.output_dir / (name + '.json')).write_text(json.dumps(reports, indent=2), encoding='utf-8')
        summaries[name] = [r['summary'] for r in reports]
        print(name, json.dumps(summaries[name]), flush=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
