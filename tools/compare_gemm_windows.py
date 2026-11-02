"""Diagnostic public Program/analyze window-placement experiment; no solver edits."""
import argparse
import json
from dataclasses import replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged-report', type=Path, required=True)
    parser.add_argument('--witness', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    from tilesight.modeling.program.periodic_diagnostics import capture_periodic_dags, check_witness, witness_report
    from tilesight.modeling.program.snapshot import program_to_snapshot
    from tilesight_for_tilelang.progress import fact

    ts = backend.load()
    sight, arch = ts.sight, backend.arch(ts)
    settings = replace(backend.options(ts), missing_traffic_policy='assume_miss')
    table = ProgramTable.from_payload(json.loads(args.staged_report.read_text())['program_table'])
    saved = json.loads(args.witness.read_text())[0]
    orders = saved['result']['best']['resource_orders']
    main_ids = {p['name'] for p in saved['dag']['phases']}
    with capture_periodic_dags() as captured:
        baseline = analyze_table(table, ts, arch)
    assert baseline.result is not None
    main_loop, = [l for launch in baseline.program.launches for l in launch.loops()
                  if isinstance(l.body, sight.Pipeline) and {o.op_id for o in l.body.ops} == main_ids]
    original_pipeline = main_loop.body
    producer_actors = {o.actor for o in original_pipeline.ops
                       if isinstance(o, sight.Load) and o.engine == 'tma'}
    assert len(producer_actors) == 1
    producer_actor, = producer_actors
    # Zero-cost barrier endpoints can own auxiliary actors in addition to the
    # two execution roles. They do not participate in resource ordering.
    actor_by_op = {o.op_id:o.actor for o in original_pipeline.ops}
    base_dag, = [d for d, _ in captured if {p.name for p in d.phases} == main_ids]
    summaries = {}

    def save(label, program, result, captures, offset=None):
        records = [(d, e) for d, e in captures if {p.name for p in d.phases} == main_ids]
        assert records
        checks = []
        for dag, envelope in records:
            assert dag.dependencies == base_dag.dependencies
            assert dag.token_buffers == base_dag.token_buffers
            assert [(p.name,p.latency,p.resources) for p in dag.phases] == [
                (p.name,p.latency,p.resources) for p in base_dag.phases]
            check = check_witness(dag, envelope.best.phase_starts, envelope.best.ii)
            assert check['feasible'], check
            checks.append(dict(ii_us=envelope.best.ii*1e6, verification=check,
                offsets={p.name:p.iteration_offset for p in dag.phases},
                schedule=witness_report(dag,envelope), dag=fact(dag)))
        summary = dict(status='complete', producer_actor=producer_actor, producer_uniform_offset_trial=offset,
            kernel_us=result.launches['main'].kernel_body_s*1e6,
            explicit_dependencies_unchanged=True, costs_and_resources_unchanged=True,
            main_ii_us=checks[0]['ii_us'], checks=checks)
        summaries[label] = summary
        (args.output_dir/(label+'.program.json')).write_text(json.dumps(program_to_snapshot(program),indent=2))
        (args.output_dir/'comparison.json').write_text(json.dumps(summaries,indent=2))
        print(label,summary['kernel_us'],summary['main_ii_us'],'feasible',flush=True)

    save('baseline_automatic_order',baseline.program,baseline.result,captured)

    def rewrite(region, pipeline):
        if isinstance(region,sight.Sequence):
            return replace(region,children=tuple(rewrite(c,pipeline) for c in region.children))
        if isinstance(region,sight.Loop):
            if region.loop_id == main_loop.loop_id:
                assert region.body == original_pipeline
                return replace(region,body=pipeline)
            if not isinstance(region.body,sight.Pipeline):
                return replace(region,body=rewrite(region.body,pipeline))
        return region

    trials = [('fixed_resource_order_producer_window_'+str(offset), orders,
               {identity:offset if actor == producer_actor else 0 for identity,actor in actor_by_op.items()},
               offset) for offset in (0,1,2)]
    # A manual operation-level window hypothesis: the consumer's preceding
    # increment then its current preparation share a scheduling window.
    # This is diagnostic input, not a recognition rule for production WS.
    by_id = {o.op_id:o for o in original_pipeline.ops}
    consumer_cuda = [i for i in orders['cuda'] if actor_by_op[i] != producer_actor]
    previous_increment, = [i for i in consumer_cuda if any(
        w.op_class == 'add' for w in getattr(by_id[i].spec,'operations',()))]
    cuda_order = [i for i in orders['cuda'] if actor_by_op[i] == producer_actor]
    cuda_order += [previous_increment] + [i for i in consumer_cuda if i != previous_increment]
    trials.append(('same_reordered_cuda_zero_offsets', {**orders,'cuda':cuda_order},
        {i:0 for i in actor_by_op},0))
    trials.append(('consumer_previous_increment_window', {**orders,'cuda':cuda_order},
        {i:-1 if i == previous_increment else 0 for i in actor_by_op},None))

    for label,resource_orders,placement,offset in trials:
        explicit_orders=tuple(sight.ResourceOrder(resource,tuple(
            (identity,placement[identity])
            for identity in order)) for resource,order in resource_orders.items())
        pipeline=replace(original_pipeline,resource_orders=explicit_orders)
        assert pipeline.actors == original_pipeline.actors
        assert pipeline.dependencies == original_pipeline.dependencies
        program=replace(baseline.program,launches=tuple(replace(l,body=rewrite(l.body,pipeline))
            for l in baseline.program.launches))
        (args.output_dir/(label+'.program.json')).write_text(json.dumps(program_to_snapshot(program),indent=2))
        try:
            with capture_periodic_dags() as captures:
                result=sight.analyze(program,arch,options=settings)
            save(label,program,result,captures,offset)
        except Exception as error:
            summaries[label]=dict(status='failed',error=type(error).__name__+': '+str(error))
            (args.output_dir/'comparison.json').write_text(json.dumps(summaries,indent=2))
            print(label,summaries[label],flush=True)


if __name__ == '__main__':
    main()
