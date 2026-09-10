"""Read-only experiment: explain Work/cost and vary official API options.

Temporary in-process wrappers are confined to this diagnostic. Production code,
official calibration values and saved baseline predictions remain unchanged.
"""
import hashlib
import json
import os
from functools import wraps
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from collections.abc import Mapping


def encode(value):
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(type(value).__name__)


def main():
    os.environ['TILELANG_DISABLE_CACHE'] = '1'
    import torch
    from tileops.kernels.reduction.reduce import ReduceKernel
    from tileops.kernels.elementwise import ReluFwdKernel
    from tilesight_for_tilelang._tileops.entry_provider import SUPPORTED_TILEOPS_REVISION, TileOpsEntryProviderV1
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.source_regions import build_execution_region_plan
    from tilesight_for_tilelang.source_work import project_source_work
    from tilesight_for_tilelang.source_profile import profile_source_primfunc
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight
    from tilesight_for_tilelang.backends.tilesight_h200.memory_costs import bind_source_memory_costs
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import bind_source_operation_costs

    loaded = load_official_tilesight()
    native = loaded.modules['tilesight.tilesight_new_api.native_executor']
    overlap = loaded.modules['tilesight.fused_op_pipeline_wave.overlap_analysis']
    native_call, group_call = native.model_native, overlap.make_op_group
    output = Path('sum-relu-diagnosis')
    output.mkdir(exist_ok=True)
    for case in ('sum', 'relu'):
        for rows in (8192, 16384):
            kernel = (ReduceKernel(rows, 8192, 'sum', torch.float16) if case == 'sum'
                      else ReluFwdKernel(rows * 8192, torch.float16))
            entry = TileOpsEntryProviderV1(tileops_revision=SUPPORTED_TILEOPS_REVISION).resolve(kernel)
            if entry.status != 'single':
                raise ValueError(entry.status)
            candidate = entry.candidates[0]
            parameters = {k: v for k, v in vars(kernel).items() if type(v) in (int, bool, str)}
            parameters.update(kernel.config)
            parameters.update(candidate.builder_kwargs)
            source = build_source_dag(candidate.prim_func, kernel_id=f'{case}.{rows}', specialization=parameters)
            plan = build_execution_region_plan(source, parameter_bindings=parameters)
            work = project_source_work(source, parameter_bindings=parameters,
                                       finite_region_axis_ids=plan.finite_region_axis_ids,
                                       lift_periodic_axes=False)
            memory = bind_source_memory_costs(source, parameter_bindings=parameters,
                                              source_work=work, lift_periodic_axes=False)
            operation = bind_source_operation_costs(source, parameter_bindings=parameters,
                                                    source_work=work, lift_periodic_axes=False)
            record = {'case': case, 'rows': rows, 'parameters': parameters,
                      'primfunc_sha256': hashlib.sha256(candidate.prim_func.script().encode()).hexdigest(),
                      'primfunc': candidate.prim_func.script(),
                      'normalized_primfunc': source.normalization.analyzed_script,
                      'work': asdict(work), 'memory': memory.payload(),
                      'operation': operation.payload(), 'sensitivity': []}
            for utilization in (0.9, 1.0):
                for residency in (1, 2, 4, 7 if case == 'sum' else 8):
                    observed = []

                    def wrapped_native(kernel_ir, region_ir, arch, options=None, **kwargs):
                        options = replace(options, resident_ctas_per_sm=residency,
                                          multi_cta_policy='resource_bound' if residency > 1 else 'reject')
                        result = native_call(kernel_ir, region_ir, arch, options, **kwargs)
                        observed.append({'kernel_body_s': result.kernel_body_s,
                                         'per_work_unit_s': result.per_work_unit_s,
                                         'resident_group_s': result.resident_group_s,
                                         'tail_wave_s': result.tail_wave_s,
                                         'grid': asdict(result.grid)})
                        return result

                    @wraps(group_call)
                    def wrapped_group(*args, **kwargs):
                        kwargs['max_util'] = utilization
                        return group_call(*args, **kwargs)

                    native.model_native, overlap.make_op_group = wrapped_native, wrapped_group
                    try:
                        profile = profile_source_primfunc(candidate.prim_func,
                            kernel_id=f'{case}.{rows}', model_parameters=parameters,
                            specialization=parameters).payload()
                        record['sensitivity'].append({'memory_max_util': utilization,
                            'resident_ctas_per_sm': residency, 'native_calls': observed,
                            'result': profile['results']['kernel_body_latency']})
                    finally:
                        native.model_native, overlap.make_op_group = native_call, group_call
            (output / f'{case}-{rows}.json').write_text(json.dumps(record, indent=2, default=encode) + '\n')
            print(json.dumps({'case': case, 'rows': rows, 'variants': [
                [v['memory_max_util'], v['resident_ctas_per_sm'], v['result']['seconds']]
                for v in record['sensitivity']]}), flush=True)


if __name__ == '__main__':
    main()
