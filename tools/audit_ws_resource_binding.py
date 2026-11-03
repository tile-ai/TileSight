"""Read-only WS scope audit: distinguish common exposure from scheduled evidence."""
import argparse
import json
import subprocess
import sys
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext


def issue_counts(records):
    counts = Counter()
    for record in records:
        for issue in record.issues:
            kind = issue[0] if isinstance(issue, (tuple, list)) and issue else str(issue)
            counts[str(kind)] += 1
    return dict(counts)


def inspect_case(name, output):
    from tools.tileops_cases.core import load_suite, build_source, bindings
    from tilesight_for_tilelang.entry import ResolvedKernel
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.ws_projection import periodic
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.progress import fact
    from tilesight_for_tilelang.semantics.program_binding.operations import bind_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import bind_regions
    if name.startswith('example-'):
        from examples.run import request
        kernel = request(name.removeprefix('example-'))
        resolution = nullcontext()
    else:
        suite, _ = load_suite()
        case = next(c for c in suite['cases'] if c['id'] == name)
        jit, prim = build_source(case)
        kernel = SimpleNamespace(target_arch=case['target']['architecture'], bindings=bindings(case, prim))
        resolved = ResolvedKernel(prim, tuple(dict(getattr(jit, 'pass_configs', None) or {}).items()),
                                  'fixture_jit', 'fixture', name)
        resolution = patch('tilesight_for_tilelang.entry.resolve', return_value=resolved)
    scopes = []
    original = periodic.project_periodic
    def inspect(plan, candidate, projected, work, workload, execution):
        sources = {s.source_id:s for s in workload.operations}
        events = {e.event_id:e for e in plan.events}
        roles = defaultdict(Counter)
        for row in work.events:
            if row.ownership != 'local' or not any(d.count for d in row.coordinates):
                continue
            source = sources[row.source_work_ref].fact
            if source.family == 'scalar' and source.name not in (
                    'exp', 'exp2', 'log', 'log2', 'sqrt', 'rsqrt', 'sin', 'cos', 'tanh'):
                if any(q.metric == 'operation_count' and q.value and q.value > 0
                       for q in row.invocation_quantities):
                    roles[events[row.event_ref].role_ref][source.name] += 1
        record = dict(scope_id=plan.scope_id,
            persistent=plan.persistent_normalization is not None,
            roles_with_scalar_cuda_work=dict(roles),
            multiple_roles_with_scalar_cuda_work=len([r for r in roles if r is not None]) > 1,
            conversion_status='not_returned')
        scopes.append(record)
        result = original(plan, candidate, projected, work, workload, execution)
        full_details = os.environ.get('WS_AUDIT_FULL_DETAILS') == '1'
        if os.environ.get('WS_AUDIT_DETAILS') == '1' or full_details:
            from tilesight_for_tilelang.progress import fact
            def coordinate_map_row(mapping):
                return dict(axis_ref=mapping.axis_ref,
                    coordinate_system_id=getattr(mapping, 'coordinate_system_id', None),
                    scale=None if not hasattr(mapping, 'scale') else (
                        mapping.scale.numerator, mapping.scale.denominator),
                    offset=None if not hasattr(mapping, 'offset') else (
                        mapping.offset.numerator, mapping.offset.denominator),
                    unit=getattr(mapping, 'unit', 'one_time_event'))
            record['candidate_coordinate_maps'] = tuple(
                coordinate_map_row(mapping) for mapping in candidate.coordinate_maps)
            record['candidate_generation_anchors'] = tuple(dict(
                axis_ref=anchor.axis_ref, relation_ref=anchor.relation_ref,
                source_event=anchor.source_event, mapping=coordinate_map_row(anchor.mapping))
                for anchor in candidate.generation_anchors)
            record['projected_relation_issues'] = fact(tuple(
                relation for relation in projected if relation.issues))
            record['conversion_requirements'] = fact(result.requirements)
            relation_projection = result.relation_projection
            relations = () if relation_projection is None else relation_projection.relations
            audit = () if relation_projection is None else relation_projection.audit
            requirement_refs = {row[0] for row in result.requirements
                                if isinstance(row, (tuple, list)) and row and isinstance(row[0], str)}
            record['conversion_requirement_relations'] = fact(tuple(
                row for row in relations if row.relation_ref in requirement_refs))
            record['conversion_relation_dispositions'] = dict(Counter(
                row.disposition for row in relations))
            record['conversion_audit_kinds'] = dict(Counter(
                str(row[0]) if isinstance(row, (tuple, list)) and row else type(row).__name__
                for row in audit))
            record['barrier_flips'] = fact(plan.flips)
            record['p2_diagnostics'] = fact(plan.diagnostics)
            record['p1_diagnostics'] = fact(plan.prepared.diagnostics)
            record['work_issue_counts'] = issue_counts((*work.rows,*work.events))
            record['work_issues'] = fact(work.issues[:100])
            record['work_upstream_status'] = work.upstream_status
            record['work_rows_with_issues'] = sum(bool(row.issues) for row in work.rows)
            record['work_events_with_issues'] = sum(bool(event.issues) for event in work.events)
            record['event_operation_count'] = len(plan.events)
            if full_details:
                record['conversion_relations'] = fact(relations)
                record['conversion_dispositions'] = fact(
                    () if relation_projection is None else relation_projection.dispositions)
                record['conversion_audit'] = fact(audit)
                record['work_issue_rows'] = fact(tuple(r for r in work.rows if r.issues))
                record['work_issue_events'] = fact(tuple(e for e in work.events if e.issues))
                record['event_operations'] = fact(tuple(dict(event=e.event_id,role=e.role_ref,
                    source=e.source.source_work_ref,name=e.operation.site.name,
                    participants=e.participants,loop=e.loop_ref if hasattr(e,'loop_ref') else None)
                    for e in plan.events))
        record.update(conversion_status='ready' if result.pipeline is not None else 'pending',
            requirement_counts=dict(Counter(r[-1] for r in result.requirements)))
        return result
    with resolution, \
         patch.object(periodic, 'project_periodic', inspect):
        profile = profile_staged_request(kernel, table_only=True)
    if os.environ.get('WS_AUDIT_FULL_DETAILS') == '1':
        (output/(name+'.profile.json')).write_text(json.dumps(profile.payload(),indent=2))
    record = dict(case=name, failure=profile.failure, ws_scopes=scopes,
                  executable_regions=[], table_requirements=[])
    if profile.table:
        record['table_requirements'] = profile.table.requirements
    if profile.table and not profile.table.requirements:
        ts = backend.load()
        try:
            bound = bind_operations(profile.table, ts.sight)
        except Exception as error:
            record['primitive_binding_error'] = type(error).__name__ + ': ' + str(error)
            (output/(name+'.json')).write_text(json.dumps(fact(record), indent=2))
            return record
        record['primitive_requirements'] = bound.requirements
        if not profile.table.requirements and not bound.requirements:
            regions = bind_regions(profile.table, ts.sight, bound.operations)
            record['region_requirements'] = regions.requirements
            for p in profile.table.pipelines:
                counts = Counter(bound.operations[i].actor for i in p.operations
                    if isinstance(bound.operations[i], ts.sight.Compute)
                    and any(w.engine.name == 'cuda' for w in getattr(bound.operations[i].spec, 'operations', ())))
                record['executable_regions'].append(dict(pipeline=p.pipeline_id,
                    compute_cuda_by_actor={str(actor):count for actor,count in counts.items()}))
            # No analyze call: unscheduled cases must not be called affected schedules.
            record['backend_schedule_run'] = False
    (output/(name+'.json')).write_text(json.dumps(fact(record), indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.case:
        try:
            inspect_case(args.case, args.output_dir)
        except Exception as error:
            (args.output_dir/(args.case+'.json')).write_text(json.dumps(dict(
                case=args.case, audit_error=type(error).__name__+': '+str(error))))
            raise
        return
    names=[]
    for path in args.baseline.glob('*/report/report.json'):
        data=json.loads(path.read_text())
        if (data.get('pipeline_analysis') or {}).get('ws_scopes'):
            names.append(path.parents[1].name)
    names.extend(['example-gemm', 'example-gqa'])
    (args.output_dir/'cases.json').write_text(json.dumps(sorted(names),indent=2))
    def run(name):
        with (args.output_dir/(name+'.log')).open('w') as log:
            try:
                p=subprocess.run([sys.executable,'-m','tools.audit_ws_resource_binding','--case',name,
                    '--output-dir',str(args.output_dir)],stdout=log,stderr=subprocess.STDOUT,timeout=300)
                return name,p.returncode
            except subprocess.TimeoutExpired:
                return name,'timeout'
    completed={}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(run,n) for n in names]
        for future in as_completed(futures):
            name,status=future.result(); completed[name]=status
            (args.output_dir/'progress.json').write_text(json.dumps(dict(total=len(names),completed=completed),indent=2))
            print(len(completed),'/',len(names),name,status,flush=True)


if __name__=='__main__':main()
