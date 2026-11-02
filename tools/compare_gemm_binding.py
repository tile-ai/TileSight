"""Controlled GEMM route comparison; experiments do not change production binding."""
import argparse
import json
from dataclasses import replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged-report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--controls-followup', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from examples.run import request
    from tilesight_for_tilelang import profile_request, backend
    from tilesight_for_tilelang.api import builder
    from tilesight_for_tilelang.progress import fact
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    from tilesight.modeling.ir import Timing
    old = None if args.controls_followup else profile_request(request('gemm'))
    assert old is None or old.estimate is not None
    ts = old.tilesight if old else backend.load()
    arch = backend.arch(ts)
    sight = ts.sight
    report = json.loads(args.staged_report.read_text())
    table = ProgramTable.from_payload(report['program_table'])
    new = analyze_table(table, ts, arch)
    assert new.result is not None
    settings = replace(backend.options(ts), missing_traffic_policy='assume_miss')
    results = {}

    def save(label, program, result):
        summaries = []
        for path, region in result.regions.items():
            for g in region.groups:
                ii = g.ii.to_dict() if g.ii else None
                if ii:
                    ii.pop('witness', None)
                summaries.append(dict(path=path, count=g.trip_count, total_us=g.total_s*1e6, ii=ii))
        costs = [dict(path=p, kind=o.kind, count=o.count, flops=o.executed_flops,
            bytes=o.executed_bytes, costs=[dict(latency_us=c.completion_latency_s*1e6,
            service_us={k:v*1e6 for k,v in c.service_s}, traffic=c.traffic_per_execution.to_dict())
            for c in o.cost_groups]) for p,o in result.ops.items()]
        loops = [dict(id=l.loop_id, count=l.count if hasattr(l,'count') else repr(l.trip_count),
            actors=fact(l.body.actors), dependencies=fact(l.body.dependencies),
            carries=fact(l.body.carries), buffers=fact(l.body.buffers),
            slots=fact(l.body.buffer_slots), orders=fact(l.body.resource_orders))
            for launch in program.launches for l in launch.loops() if isinstance(l.body,sight.Pipeline)]
        results[label] = dict(latency_us=result.launches['main'].kernel_body_s*1e6,
            regions=summaries, costs=costs, loops=loops,
            launch=dict(work_axes=fact(program.launches[0].work_axes),
                dispatch=repr(program.launches[0].dispatch_order)))
        (args.output_dir/'comparison.json').write_text(json.dumps(results,indent=2))
        print(label, results[label]['latency_us'],
            [(r['count'],r['ii']) for r in summaries if r['ii']],flush=True)

    if old:
        old_program = builder(old)(1)
        save('legacy_residency_one',old_program,old.result)
    save('staged',new.program,new.result)

    def rewrite(region, fn):
        if isinstance(region,sight.Sequence):
            return replace(region,children=tuple(rewrite(c,fn) for c in region.children))
        if isinstance(region,sight.Loop):
            return replace(region,body=fn(region.body) if isinstance(region.body,sight.Pipeline) else rewrite(region.body,fn))
        return region

    def experiment(label, fn, *, reverse_axes=False, options=None):
        program=replace(new.program,launches=tuple(replace(l,body=rewrite(l.body,fn),
            work_axes=tuple(reversed(l.work_axes)) if reverse_axes else l.work_axes) for l in new.program.launches))
        save(label,program,sight.analyze(program,arch,options=options or settings))

    scalar_ids={new.operation_ids[o.instance_id] for o in table.operations
        if o.family=='scalar' and o.name in ('add','mod','div','floordiv','floormod')}
    print('integer_control_ids',sorted(scalar_ids),flush=True)
    def zero_control(p):
        return replace(p,actors=tuple(replace(a,ops=tuple(
            sight.Sync(o.op_id,actor=o.actor,timing=Timing(0.)) if o.op_id in scalar_ids else o
            for o in a.ops)) for a in p.actors))
    if args.controls_followup:
        def scale_control(p):
            return replace(p,actors=tuple(replace(a,ops=tuple(
                replace(o,spec=replace(o.spec,operations=tuple(replace(w,count=w.count*0.001)
                    for w in o.spec.operations))) if o.op_id in scalar_ids else o
                for o in a.ops)) for a in p.actors))
        experiment('integer_cost_scale_0_001_keep_resource',scale_control,reverse_axes=True)
        experiment('reverse_axes_wider_beam',lambda p:p,reverse_axes=True,
            options=replace(settings,search_config=replace(settings.search_config,
                beam_width=128,max_orders_per_resource=240)))
        return
    experiment('zero_integer_control_cost_only',zero_control)
    experiment('reverse_launch_axes_only',lambda p:p,reverse_axes=True)
    experiment('reverse_axes_zero_control_cost',zero_control,reverse_axes=True)
    experiment('reverse_axes_extra_topology_trials',lambda p:p,reverse_axes=True,
        options=replace(settings,periodic_topology_trials=16))

    def contract_zero(p):
        # Exact periodic difference-constraint elimination for explicit zero-time
        # nodes. Refuse hidden auto-flow/order constraints in this experiment.
        assert not p.carries and not p.buffer_slots and not p.resource_orders
        assert all(not a.sequence for a in p.actors)
        ops={o.op_id:o for o in p.ops}
        zero=[i for i,o in ops.items() if isinstance(o,sight.Sync) and o.timing==Timing(0.)]
        edges=list(p.dependencies)
        for identity in zero:
            incoming=[e for e in edges if e.target.op_id==identity and e.source.op_id!=identity]
            outgoing=[e for e in edges if e.source.op_id==identity and e.target.op_id!=identity]
            self_edges=[e for e in edges if e.source.op_id==e.target.op_id==identity]
            assert all(e.distance>=0 and e.lag_s==0 for e in self_edges)
            edges=[e for e in edges if identity not in (e.source.op_id,e.target.op_id)]
            for left in incoming:
                for right in outgoing:
                    edges.append(sight.Dependency(left.source,right.target,
                        left.distance+right.distance,left.lag_s+right.lag_s))
            # Same endpoints: smaller distance / larger lag dominates for II>=0.
            unique={}
            for e in edges:
                key=(e.source,e.target,e.lag_s)
                if key not in unique or e.distance<unique[key].distance:unique[key]=e
            edges=list(unique.values())
        actors=tuple(replace(a,ops=tuple(o for o in a.ops if o.op_id not in zero))
                     for a in p.actors if any(o.op_id not in zero for o in a.ops))
        return replace(p,actors=actors,dependencies=tuple(edges)) if actors else p
    experiment('contract_zero_endpoints',contract_zero)
    experiment('zero_controls_and_contract',lambda p:contract_zero(zero_control(p)))


if __name__=='__main__':main()
