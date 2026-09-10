"""Diagnostic only: test the official wave-context oracle with fixed costs.

Normalize global DDR/L2 demand by real wave population. This is an optimistic
resource-sharing experiment, not a production correction or achieved schedule.
"""
from dataclasses import asdict, fields, is_dataclass, replace
import json
import os
from pathlib import Path


def main():
    os.environ['TILELANG_DISABLE_CACHE'] = '1'
    import torch
    from tileops.kernels.reduction.reduce import ReduceKernel
    from tileops.kernels.elementwise import ReluFwdKernel
    from tilesight_for_tilelang._tileops.entry_provider import SUPPORTED_TILEOPS_REVISION, TileOpsEntryProviderV1
    from tilesight_for_tilelang.source_profile import profile_source_primfunc
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight
    loaded = load_official_tilesight()
    native = loaded.modules['tilesight.tilesight_new_api.native_executor']
    ir = loaded.modules['tilesight.tilesight_new_api.ir']
    arch = loaded.modules['tilesight.arch.h200_sxm'].H200_SXM().set_to_microbench()
    output = Path('wave-context-probe')
    output.mkdir(exist_ok=False)
    for case in ('sum', 'relu'):
        for rows in (8192, 16384):
            k = (ReduceKernel(rows, 8192, 'sum', torch.float16) if case == 'sum'
                 else ReluFwdKernel(rows * 8192, torch.float16))
            candidate = TileOpsEntryProviderV1(tileops_revision=SUPPORTED_TILEOPS_REVISION).resolve(k).candidates[0]
            params = {key: value for key, value in vars(k).items() if type(value) in (int, bool, str)}
            params.update(k.config)
            params.update(candidate.builder_kwargs)
            profile = profile_source_primfunc(candidate.prim_func, kernel_id=f'{case}.{rows}',
                                               model_parameters=params, specialization=params)
            kernel_ir, region_ir = profile.native._kernel_ir, profile.native._region_ir
            timings = {}
            residency = 7 if case == 'sum' else 8

            def detach(node):
                if isinstance(node, ir.Phase):
                    if node.timing is not None:
                        if node.name in timings and timings[node.name] != node.timing:
                            raise ValueError('conflicting duplicate phase timing')
                        timings[node.name] = node.timing
                    return replace(node, timing=None)
                if is_dataclass(node):
                    values = {f.name: detach(getattr(node, f.name)) for f in fields(node) if f.init}
                    if type(node).__name__ == 'LaunchIR':
                        values['residency'] = residency
                    return replace(node, **values)
                if isinstance(node, tuple):
                    return tuple(detach(v) for v in node)
                if isinstance(node, list):
                    return [detach(v) for v in node]
                return node

            detached_kernel, detached_region = detach(kernel_ir), detach(region_ir)
            records = []

            class Oracle:
                def __init__(self, adjust, context=None):
                    self.adjust, self.context = adjust, context

                def bind_context(self, context):
                    records.append({'adjust': self.adjust, 'context': asdict(context)})
                    return Oracle(self.adjust, context)

                def resolve(self, phase):
                    timing = timings[phase.name]
                    ratio = (self.context.work_units /
                             (self.context.physical_sm_count * self.context.resident_work_units_per_slot))
                    if not self.adjust:
                        return timing
                    if any(r.offset != 0 for r in timing.resources):
                        raise ValueError('probe only supports zero-offset phase services')
                    resources = tuple(replace(r, service_time=r.service_time * ratio)
                                      if r.resource in ('ddr', 'l2') else r for r in timing.resources)
                    # Existing source Timing uses max over resource completion.
                    return ir.Timing(max((r.service_time for r in resources), default=0.0), resources)

            options = native.NativeModelOptions(resident_ctas_per_sm=residency,
                multi_cta_policy='resource_bound', boundary_policy='finite_witness',
                liveness_policy='report_static', kernel_launch_s=0., host_dispatch_s=0.)
            results = []
            for adjust in (False, True):
                r = native.model_native(detached_kernel, detached_region, arch, options, Oracle(adjust))
                results.append({'adjust_global_wave_population': adjust, 'kernel_body_s': r.kernel_body_s,
                                'resident_group_s': r.resident_group_s, 'tail_wave_s': r.tail_wave_s,
                                'region_resource_service_s': r.region.resource_service_s,
                                'grid': asdict(r.grid)})
            (output / f'{case}-{rows}.json').write_text(json.dumps({
                'case': case, 'rows': rows, 'memory_max_util': .9, 'compute_max_util': .9,
                'diagnostic_residency': residency, 'interpretation': 'nonconstructive_resource_bound_only',
                'results': results, 'contexts': records,
                'timings': {name: asdict(t) for name, t in timings.items()}}, indent=2) + '\n')
            print(json.dumps({'case': case, 'rows': rows, 'results': results}), flush=True)


if __name__ == '__main__':
    main()
