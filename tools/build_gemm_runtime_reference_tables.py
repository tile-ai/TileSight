"""Build the frozen 8192 BF16 GEMM handoff tables, not a cost-model route."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tilesight_for_tilelang.diagnosis import _fold_interval, _intersection_length, _length, _union


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.reference.read_text(encoding='utf-8'))
    baseline = json.loads(args.baseline.read_text(encoding='utf-8'))
    profile = data['profile']
    for key in ('tilesight_periodic', 'tilesight_native_latency', 'results', 'source_normalization'):
        assert profile[key] == baseline[key], key
    assert profile['entry']['model_parameters']['m'] == 8192
    native = profile['tilesight_native_latency']
    loop = profile['tilesight_periodic']['loops'][0]
    ii = loop['best_ii_s']
    iterations, blocks = loop['iterations'], 4096
    op = next(c['result'] for c in data['cost_calls'] if c['digest'] == native['operation_cost_digest'])
    memory = next(c['result'] for c in data['cost_calls'] if c['digest'] == native['memory_cost_digest'])
    op_by_id = {p['phase_id']: p for p in op['phases']}
    mem_by_id = {p['phase_id']: p for p in memory['phases']}
    starts = dict(loop['best_phase_starts_s'])
    op_labels = {'operation:0007': 'A tile load / producer WG',
                 'operation:0008': 'B tile load / producer WG',
                 'operation:0013': 'MMA / consumer WG',
                 'operation:0015': 'C cast and store / consumer WG'}
    rows = []
    def metric(name, scope, value, unit, basis, requirement=None):
        rows.append({'metric': name, 'scope': scope, 'model_value': value, 'unit': unit,
                     'basis': basis, 'runtime_requested': requirement or name,
                     'runtime_value': None})
    best = native['periodic_best_order']
    for name, value, unit in [('kernel_body_latency', best['kernel_body_s'], 's'),
        ('kernel_body_worst_order', native['periodic_worst_order']['kernel_body_s'], 's'),
        ('best_ii', ii, 's'), ('worst_ii', loop['worst_ii_s'], 's'),
        ('per_work_unit_latency', best['per_work_unit_s'], 's'),
        ('tail_wave_latency', best['tail_wave_s'], 's'),
        ('waves', best['waves'], 'count'), ('tail_work_units', best['tail_work_units'], 'count'),
        ('tail_active_slot_ratio', best['tail_factor'], 'ratio'),
        ('block_count', blocks, 'count'), ('threads_per_block', 256, 'count'),
        ('iterations_per_work_unit', iterations, 'count'), ('stages', loop['stages'], 'count'),
        ('tensor_flops_per_tile_iteration', 2097152, 'FLOP'),
        ('tensor_flops_kernel', 2097152*iterations*blocks, 'FLOP'),
        ('source_shared_operand_buffer_bytes_per_cta', 3*(128*64+64*128)*2, 'bytes'),
        ('source_barrier_buffer_bytes_per_cta', 2*3*8, 'bytes'),
        ('model_resident_ctas_per_sm', 1, 'count')]:
        metric(name, 'kernel or explicitly named work unit', value, unit, 'source facts / TileSight selected native result')
    for name, value in loop['lower_bounds_s']:
        metric('ii_lower_bound.'+name, 'periodic region', value, 's', 'model bound, not a directly observed elapsed time', 'model_only')
    phase_rows, access_rows, resource_rows = [], [], []
    total_bytes = defaultdict(float)
    lanes = defaultdict(list)
    input_copy_lanes = []
    for phase in native['phase_timings']:
        pid = phase['source_phase_id']
        work = op_by_id.get(pid, {})
        mem = mem_by_id.get(pid, {})
        operations = work.get('semantic_operation_ids', mem.get('semantic_operation_ids', []))
        label = '; '.join(op_labels.get(oid, oid) for oid in operations) or 'structural/control phase'
        multiplicity = blocks * (iterations if phase['role'] == 'periodic' else 1)
        phase_rows.append({'phase_id': pid, 'operation_ids': operations, 'operation_group': label,
            'role': phase['role'], 'occurrence_id': phase['occurrence_id'],
            'model_latency_ns': phase['latency_s']*1e9,
            'steady_start_ns': starts.get(pid, None) * 1e9 if pid in starts else None,
            'steady_end_ns': (starts[pid]+phase['latency_s'])*1e9 if pid in starts else None,
            'model_executions_kernel': multiplicity,
            'tensor_or_cuda_flops_per_occurrence': sum(o['source_flops'] for o in work.get('operations', [])),
            'resources': phase['resources'], 'runtime_latency_ns': None,
            'runtime_start_ns': None, 'runtime_executions_kernel': None})
        for resource, service, offset in phase['resources']:
            resource_rows.append({'phase_id': pid, 'operation_group': label, 'resource': resource,
                'service_ns_per_occurrence': service*1e9, 'offset_ns': offset*1e9,
                'runtime_service_ns': None})
        for item in mem.get('cache_accesses', []):
            hit = item['l1_5_hit_rate']
            l2_conditional = item['l2_served_rate']/(1-hit) if 1-hit > 1e-12 else None
            access_rows.append({'phase_id': pid, 'operation_group': label, **item,
                'l2_hit_rate_given_l1_5_miss': l2_conditional,
                'model_executions_kernel': multiplicity,
                'logical_payload_bytes_kernel': item['payload_bytes_per_request']*multiplicity,
                'runtime_payload_bytes': None, 'runtime_l2_hit_rate': None})
            for name in ('ddr','l2','l1_5'):
                total_bytes[name+'_'+item['mode']+'_bytes'] += item[name+'_bytes_per_phase_occurrence']*multiplicity
        for name in ('shared_read_bytes','shared_write_bytes'):
            total_bytes[name] += mem.get(name,0)*multiplicity
    for phase in loop['phases']:
        pid = phase['phase_id']
        for r in phase['resources']:
            intervals = _fold_interval(starts[pid]+r['offset_s'],r['service_time_s'],ii)
            lanes[r['resource']].extend(intervals)
            if mem_by_id.get(pid,{}).get('cache_accesses'):
                input_copy_lanes.extend(intervals)
    compute = _union([v for k,vals in lanes.items() if k in {'cuda','tensor','sfu'} for v in vals])
    io_all = _union([v for k,vals in lanes.items() if k in {'ddr','l2','l1_5','smem'} for v in vals])
    copies = _union(input_copy_lanes)
    for name, value in total_bytes.items():
        metric(name, 'kernel', value, 'bytes', 'actual phase byte evidence × 128 periodic iterations × 4096 CTAs; epilogue once/CTA')
    for name, intervals in lanes.items():
        busy = _length(_union(intervals))
        metric('resource_busy_time.'+name, 'one steady II', busy, 's', 'union of resource service intervals folded into selected II')
        metric('resource_busy_ratio.'+name, 'one steady II', busy/ii, 'ratio', 'model logical resource occupancy, not NCU pipe-active statistic')
    for name, intervals in [('all_io_including_mma_smem',io_all),('input_tile_transfers',copies)]:
        overlap = _intersection_length(compute,intervals)
        metric('compute_active_time', name, _length(compute),'s','selected periodic witness')
        metric('io_active_time',name,_length(intervals),'s','selected periodic witness')
        metric('overlap_time',name,overlap,'s','intersection of unions, periodic boundary wrapped')
        metric('overlap_fraction_of_compute',name,overlap/_length(compute),'ratio','overlap / compute active time')
        metric('overlap_fraction_of_io',name,overlap/_length(intervals),'ratio','overlap / IO active time')
    for name in ('per_individual_warp_latency','warp_issue_utilization','measured_phase_latency',
                 'bank_conflict_count','actual_achieved_occupancy','per_sm_runtime_load_distribution'):
        metric(name,'see operation/group scope',None,'not_modeled','not modeled by current source-only path; cannot invent numeric counterpart')
    args.output.mkdir(parents=True,exist_ok=False)
    def write_csv(name, values):
        with (args.output/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]))
            writer.writeheader()
            for row in values:
                writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    for name,values in [('comparison.csv',rows),('operations.csv',phase_rows),('memory.csv',access_rows),('resources.csv',resource_rows)]:
        write_csv(name,values)
    (args.output/'reference.json').write_bytes(args.reference.read_bytes())
    manifest={'case_id':'89fb6fdbc806d77f','model_comparison_fields':rows,
        'baseline_timing_and_cost_equality':True,
        'non_timing_payload_differences':[k for k in baseline if profile.get(k)!=baseline[k]],
        'warning':'source generic actor is not a per-warp model; role labels for four operations are read from the explicit TIR branch',
        'raw_cache_summary_scope':'one reduced inner-iteration projection; do not treat raw cache_traffic as full-kernel bytes',
        'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir())}}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'output':str(args.output),'metrics':len(rows),'phase_rows':len(phase_rows),'access_rows':len(access_rows)},ensure_ascii=False))


if __name__ == '__main__':
    main()
