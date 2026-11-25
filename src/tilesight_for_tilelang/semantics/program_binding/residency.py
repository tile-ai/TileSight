"""Numeric launch-resource estimation shared by both scheduling backends."""
from copy import copy
from dataclasses import dataclass
from math import ceil, floor, isfinite, prod


@dataclass(frozen=True)
class ResidencyDecision:
    resident_ctas_per_sm: int
    mode: str
    per_resource_limits: tuple
    binding_resources: tuple
    unchecked_limits: tuple
    resource_basis: str
    architecture_basis: str
    assumptions: tuple
    conflicts: tuple = ()


def target_resources(arch):
    """One scheduling-capacity profile; never mutate the caller's architecture.

    SM90 limits: NVIDIA Hopper tuning guide, occupancy section. Other targets
    retain their backend profile and use the explicit unavailable fallback.
    """
    if type(arch).__name__ not in ('H200_SXM', 'H100_SXM', 'H100_PCIe', 'H200_NVL'):
        return arch, None
    result = copy(arch)
    result.max_blocks_per_sm = 32
    return result, dict(blocks=32, threads=2048, warps=64, warp_size=32,
        smem=getattr(arch, 'configurable_smem_capacity', None),
        register=getattr(arch, 'register_capacity_per_sm', None),
        tmem=getattr(arch, 'tmem_capacity_per_sm', None))


def estimate(resources, limits, override=None):
    if override is not None and (type(override) is not int or override <= 0):
        raise ValueError('residency must be None or a positive integer')
    unavailable, ceilings = [], {}
    assumptions = tuple(resources.assumptions) if resources is not None else ()
    unchecked = ('compiled_registers_and_spills', 'allocation_granularity',
                 'runtime_shared_carveout', 'dynamic_register_redistribution', 'barrier_slots')
    if limits is None:
        unavailable.append('target_resource_profile_unavailable')
    else:
        ceilings['blocks'] = limits['blocks']
    if resources is None:
        unavailable.append('launch_resource_inventory_unavailable')
    else:
        if resources.cluster_dims is None or prod(resources.cluster_dims) != 1:
            unavailable.append('cluster_resource_accounting_unavailable')
        threads = resources.threads_per_cta
        if threads is None or threads <= 0:
            unavailable.append('physical_thread_count_unavailable')
        elif limits is not None:
            ceilings['threads'] = limits['threads'] // threads
            ceilings['warps'] = limits['warps'] // ceil(threads / limits['warp_size'])
        for kind, amount in (('smem', resources.declared_shared_bytes),
                             ('tmem', resources.declared_tmem_bytes),
                             ('register', resources.declared_register_bytes_proxy)):
            if amount is None or not dict(resources.completeness_by_resource).get(kind, False):
                unavailable.append(kind + '_declarations_unavailable')
            elif not isfinite(amount) or amount < 0:
                raise ValueError('invalid declared resource size: ' + kind)
            elif amount > 0 and limits is not None:
                capacity = limits.get(kind)
                if capacity is None:
                    unavailable.append(kind + '_capacity_unavailable')
                else:
                    ceilings[kind] = floor(capacity / amount)
    conflicts = tuple(k + '_over_capacity' for k, n in ceilings.items() if n < 1)
    minimum = min(ceilings.values()) if ceilings else 1
    if override is not None:
        chosen, mode = override, 'explicit'
        conflicts += tuple(k + '_override_exceeds_modeled_limit' for k, n in ceilings.items() if override > n)
    elif unavailable or conflicts:
        chosen, mode = 1, 'fallback'
    else:
        chosen, mode = minimum, 'declared_resources'
    return ResidencyDecision(chosen, mode, tuple(ceilings.items()),
        tuple(k for k, n in ceilings.items() if n == minimum), unchecked + tuple(unavailable),
        'planned_allocation_declarations' if resources is not None else 'unavailable',
        'SM90 scheduling limits with selected backend byte capacities' if limits else 'unavailable',
        assumptions, conflicts)
