"""NCU overlay on the closed staged Program, independent of semantic passes."""
from dataclasses import replace
from ... import backend
from ...ncu import metric, validate_observation
from ...runtime_identity import association_problems

CHANNELS = (('l2_read_request_bytes', 'l2_read_sectors', 32),
            ('l2_write_request_bytes', 'l2_write_sectors', 32),
            ('ddr_read_bytes', 'dram_read_bytes', 1),
            ('ddr_write_bytes', 'dram_write_bytes', 1))


def traffic_overlay(result, observation, sight, *, launch_name='main'):
    """Preserve baseline shares and totals; unknown spill counters are not zero."""
    local = [metric(observation, k) for k in ('local_read_sectors', 'local_write_sectors')]
    if any(v is None for v in local):
        return (), {}, ['local-memory traffic unknown']
    if any(v > 0 for v in local):
        return (), {}, ['local-memory traffic outside modeled access set']
    total = result.launches[launch_name].traffic_total
    scales, notes = {}, []
    for field, key, unit in CHANNELS:
        observed = metric(observation, key)
        if observed is None:
            notes.append(key + ': missing; modeled value retained')
            continue
        modeled = getattr(total, field)
        if modeled > 0:
            scales[field] = observed * unit / modeled
        elif observed > 0:
            return (), {}, [key + ': positive measured traffic has no modeled support']
    assumptions = []
    for path, op in result.ops.items():
        if op.count <= 0 or not any(getattr(op.traffic_total, field) for field, _, _ in CHANNELS):
            continue
        per = op.traffic_total.scale(1.0 / op.count)
        per = replace(per, **{k: getattr(per, k) * v for k, v in scales.items()})
        assumptions.append((path, sight.TrafficAssumption(per, 'NCU totals distributed by baseline shares')))
    if not scales:
        return (), {}, notes + ['no supported traffic channels']
    return tuple(assumptions), scales, notes


def joint_profile(profile, observation, *, tilesight_source_root=None):
    validate_observation(observation)
    baseline = profile.baseline_binding or profile.binding
    if not baseline or baseline.result is None or profile.table is None:
        raise ValueError('staged joint requires a completed closed-table baseline')
    if baseline.table_digest != profile.table.digest:
        raise ValueError('baseline/table digest mismatch')
    result = baseline.result
    launch_name = profile.table.launch.name if hasattr(profile.table, 'launch') else 'main'
    launch = result.launches[launch_name]
    problems = association_problems(profile.identity, observation, launch.sm_count,
                                   cluster_accounting=baseline.cluster_accounting)
    if observation['status'] == 'failed':
        problems.append('NCU capture failed')
    from ...runtime.provenance import compilation_association
    diagnostics = compilation_association(profile.identity, observation.get('provenance', {}).get('driver_receipt', {}))[1]
    measured_s = metric(observation, 'duration_s')
    record = dict(schema='tilesight-staged-joint/v1', status='unassociated' if problems else 'pending',
        association=dict(status='mismatched' if problems else 'matched', problems=problems, diagnostics=diagnostics),
        request_digest=observation['request_digest'], capture_status=observation['status'],
        table_digest=profile.table.digest,
        model_route=profile.model_route, approximation=profile.approximation,
        cluster_accounting=baseline.cluster_accounting,
        measured_kernel_s=measured_s, metrics=observation.get('metrics', {}),
        provenance=observation.get('provenance', {}), adopted={}, skipped=[],
        steps=[dict(step='compile facts', status='complete', kernel_body_s=launch.kernel_body_s)])
    if problems:
        return replace(profile, binding=baseline, baseline_binding=baseline, observation=record)
    root = tilesight_source_root or profile.backend_source_root
    ts = (backend.load(root) if baseline.schedule_backend == 'tilesight' else
          backend.load(root, schedule_backend=baseline.schedule_backend))
    if profile.backend_revision != ts.revision:
        raise ValueError('joint backend revision differs from baseline')
    arch = backend.arch(ts, profile.arch_name, profile.arch_profile)
    from .analysis import reanalyze_bound
    current, clocks, traffic, residency = baseline, (), (), baseline.residency

    def attempt(name, value, new_clocks, new_traffic, new_residency):
        nonlocal current, clocks, traffic, residency
        try:
            context = ts.sight.Context(clock_overrides=new_clocks, traffic_assumptions=new_traffic,
                residency_overrides=((launch_name, new_residency),), label='staged-ncu')
            candidate = reanalyze_bound(profile.table, baseline, ts, arch, context,
                                       residency=new_residency)
        except Exception as error:
            record['steps'].append(dict(step=name, status='failed',
                error=dict(type=type(error).__name__, message=str(error))))
            return
        current, clocks, traffic, residency = candidate, new_clocks, new_traffic, new_residency
        record['adopted'][name] = value
        record['steps'].append(dict(step=name, status='complete',
                                   kernel_body_s=candidate.result.launches[launch_name].kernel_body_s))

    sm = metric(observation, 'sm_frequency_hz')
    if sm is not None and sm > 0:
        attempt('sm_clock_hz', sm, (('sm', sm),), traffic, residency)
    else:
        record['skipped'].append('SM clock unavailable or zero')
    candidate_traffic, scales, notes = traffic_overlay(result, observation, ts.sight, launch_name=launch_name)
    record['skipped'].extend(notes)
    if candidate_traffic:
        attempt('traffic_scale', scales, clocks, candidate_traffic, residency)
    limits = [metric(observation, 'cta_limit_' + x) for x in ('blocks', 'registers', 'shared_mem', 'warps')]
    barriers = metric(observation, 'cta_limit_barriers')
    if barriers is not None and barriers > 0:
        limits.append(barriers)
    if baseline.cluster_accounting:
        record['skipped'].append('cluster residency fixed at one; CTA occupancy limits are not cluster occupancy')
    elif all(v is not None and v > 0 and int(v) == v for v in limits):
        occupancy_limit = int(min(limits))
        if occupancy_limit != residency:
            attempt('occupancy_limit_ctas_per_sm', occupancy_limit, clocks, traffic, occupancy_limit)
        else:
            record['skipped'].append('occupancy limit equals baseline residency')
    else:
        record['skipped'].append('occupancy limits incomplete or invalid')
    record['status'] = ('partial' if any(s['status'] == 'failed' for s in record['steps']) else
                        'complete' if record['adopted'] else 'comparison_only')
    final = current.result.launches[launch_name]
    record['comparison'] = dict(baseline_kernel_s=launch.kernel_body_s,
        joint_kernel_s=final.kernel_body_s, measured_kernel_s=measured_s,
        joint_over_measured=final.kernel_body_s / measured_s if measured_s else None,
        baseline_residency=baseline.residency, joint_residency=residency,
        residency_basis=('fixed one cluster per cluster slot' if baseline.cluster_accounting else
                         'NCU occupancy limits, not measured dynamic occupancy'))
    record['context'] = dict(clock_overrides=dict(clocks), traffic_assumptions=len(traffic), residency=residency)
    record['comparison_rows'] = [dict(quantity='kernel_body_s', unit='seconds',
        baseline=launch.kernel_body_s, measured=measured_s, joint=final.kernel_body_s)]
    for field, key, unit in CHANNELS:
        measured_value = metric(observation, key)
        record['comparison_rows'].append(dict(quantity=field, unit='bytes',
            baseline=getattr(launch.traffic_total, field),
            measured=measured_value * unit if measured_value is not None else None,
            joint=getattr(final.traffic_total, field)))
    return replace(profile, binding=current, baseline_binding=baseline, observation=record)
