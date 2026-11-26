"""Cluster launch counting over an unchanged representative-CTA cost model.

Temporal scheduling, operation counts, cache traffic and storage stay CTA based.
Only spatial dispatch groups CTAs into clusters. No DSM, multicast, rank skew or
remote synchronization cost is inferred here. Used after either schedule backend.
"""
from dataclasses import replace
from math import prod

POLICY = 'representative_cta_cluster_counting/v1'
ASSUMPTIONS = ('cluster_ranks_share_representative_cta_timing',
               'cluster_remote_access_and_sync_extra_cost_not_modeled',
               'cluster_residency_fixed_one', 'cluster_retains_cta_cost_and_traffic_model')


def plan(launch):
    dims = getattr(launch.resources, 'cluster_dims', None)
    if dims is None or prod(dims) == 1:
        return None
    grid = tuple(v for _, v in launch.grid)
    dims = tuple(dims)
    if len(dims) > 3 or not dims or any(type(v) is not int or v <= 0 for v in dims):
        raise ValueError('cluster dimensions must be positive integers')
    dims += (1,) * (3-len(dims))
    grid += (1,) * (3-len(grid))
    if len(grid) != 3 or any(n % c for n, c in zip(grid, dims)):
        raise ValueError('physical CTA grid must contain complete clusters')
    return dict(policy=POLICY, cluster_dims=dims, cluster_size=prod(dims),
                physical_grid=grid, physical_ctas=prod(grid),
                cluster_grid=tuple(n//c for n, c in zip(grid, dims)),
                cluster_count=prod(grid)//prod(dims), residency=1,
                assumptions=ASSUMPTIONS)


def apply(result, launch_name, contract):
    """Consume CTA timings once; retain all physical-CTA quantity summaries.

    The common emitter creates one representative work group. Use TileSight's
    existing spatial scheduler, keeping its CTA cost (including tail pricing).
    The Program passed to cost binding remains CTA based; metadata records this
    post-analysis contract so input digests distinguish this approximation.
    """
    if contract is None:
        return result
    from tilesight.modeling.program.spatial import list_schedule
    launch = result.launches[launch_name]
    size, count = contract['cluster_size'], contract['cluster_count']
    if dict(launch.provenance).get('cluster_counting_policy') == POLICY:
        raise ValueError('cluster spatial accounting already applied')
    if launch.physical_ctas != contract['physical_ctas'] or launch.work_units != contract['physical_ctas']:
        raise ValueError('cluster accounting requires physical CTA work units')
    if len(launch.groups) != 1 or launch.scheduler != 'static_dispatch' or launch.residency != 1:
        raise ValueError('cluster counting requires one representative CTA group and residency one')
    slots = launch.sm_count // size
    if slots <= 0:
        raise ValueError('cluster is larger than the modeled device')
    group = launch.groups[0]
    before = dict(launch.provenance)
    tail_cost = dict(before.get('tail_per_unit_s', ()))
    tail = count % slots if count > slots and tail_cost else 0
    spatial = list_schedule((group.group_id,) * count, {group.group_id: group.per_unit_s},
                            slots, tail, tail_cost or None)
    provenance = dict(before, cluster_counting_policy=POLICY, cluster_size=size,
        cluster_dims=contract['cluster_dims'], physical_cta_count=contract['physical_ctas'],
        cta_pricing_wave_context=before.get('wave_context'),
        cta_pricing_tail_wave_context=before.get('tail_wave_context'),
        logical_slots=slots, concurrent_work_units=min(count, slots),
        unit_timeline=spatial.unit_timeline, unit_timeline_complete=spatial.timeline_complete,
        temporal_scope='representative_cta', quantity_scope='all_physical_ctas',
        cluster_assumptions=ASSUMPTIONS)
    provenance.pop('wave_context', None)
    provenance.pop('tail_wave_context', None)
    updated = replace(launch, kernel_body_s=spatial.kernel_body_s,
        total_s=spatial.kernel_body_s+launch.launch_overhead_s+launch.host_dispatch_s,
        work_units=count, active_sms=min(count, slots)*size, slots=slots,
        residency_source='cluster_counting_fixed_one', waves=spatial.waves,
        tail_work_units=spatial.tail_work_units, spatial_scope=POLICY,
        groups=(replace(group, count=count),), slot_completion_s=spatial.slot_completion_s,
        critical_work_unit=spatial.critical_unit, critical_group_id=spatial.critical_group,
        provenance=tuple(provenance.items()))
    launches = tuple((name, updated if name == launch_name else value)
                     for name, value in result.launches.items())
    program = replace(result.program, total_s=sum(value.total_s for _, value in launches)
                      + result.program.inter_launch_gap_s)
    diagnostics = replace(result.diagnostics, approximations=result.diagnostics.approximations
        + tuple(launch_name + ': ' + value for value in ASSUMPTIONS))
    # Low/high cache scenarios also expose LaunchResults and must agree on units.
    scenarios = tuple((name, apply(value, launch_name, contract)) for name, value in result.scenarios.items())
    return replace(result, program=program, launches=launches, diagnostics=diagnostics, scenarios=scenarios)
