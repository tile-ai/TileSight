"""S7 detaches declared allocation facts, without queries or event counting."""
from ...semantics.resource_facts import LaunchResources
from ..allocation_facts import thread_count


def launch_resources(module):
    allocations = tuple(module.allocation_facts.values())
    incomplete = set()
    for ref, storage in module.storages.items():
        scope = storage['scope']
        if scope == 'global' or ref in module.allocation_facts:
            continue
        incomplete.add('smem' if scope.startswith('shared') else
                       'tmem' if scope.startswith('tmem') else
                       'register' if scope.startswith('local') else 'unknown')
    totals, completeness = {}, []
    for kind in ('smem', 'tmem', 'register'):
        rows = [a for a in allocations if a.storage_kind == kind]
        complete = (kind not in incomplete and 'unknown' not in incomplete
                    and not any(a.storage_kind == 'unknown' for a in allocations)
                    and all(a.bytes_per_cta is not None for a in rows))
        totals[kind] = sum(a.bytes_per_cta for a in rows) if complete else None
        completeness.append((kind, complete))
    device = module.device
    cluster = getattr(device, 'cluster', None)
    return LaunchResources(allocations, totals['smem'], totals['tmem'], totals['register'],
        getattr(device, 'dynamic_shared_bytes', None), thread_count(module), cluster,
        tuple(completeness), (
            'distinct_declared_allocations_assumed_simultaneously_live',
            'register_fragment_counted_once_per_cta; private_allocations_use_full_cta_owners',
            'register_bytes_are_a_declaration_proxy_not_compiled_register_usage',
            'lowered_dynamic_shared_bytes_reported_separately_not_added',
            'set_max_nreg_is_not_actual_register_usage'))
