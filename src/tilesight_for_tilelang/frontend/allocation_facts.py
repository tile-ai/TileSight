"""S3/S4 resolve allocation declarations once, independently of execution work."""
from math import prod
from ..semantics.resource_facts import ResourceAllocation


def thread_count(module):
    if module.device is not None:
        return module.device.thread_count
    axes = {a['axis_id']: a for c in module.contexts.values() for a in c.axes
            if a['kind'] == 'physical_thread'}
    sizes = [numeric(a['extent']) for a in axes.values()]
    return prod(sizes) if all(n is not None and n > 0 for n in sizes) else None


def numeric(fact):
    if fact.state == 'known' and type(fact.value).__name__ in ('int', 'IntImm'):
        return int(fact.value)
    return None


def bind_allocations(module, query):
    from tilelang import tvm
    threads = thread_count(module)
    facts = dict(module.allocation_facts)
    for ref, row in module.allocations.items():
        scope = row['scope']
        if scope == 'global':
            continue
        kind = ('smem' if scope.startswith('shared') else 'tmem' if scope.startswith('tmem')
                else 'register' if scope.startswith('local') else 'unknown')
        basis = ('cluster' if 'cluster' in scope else 'private_thread'
                 if kind == 'register' and scope != 'local.fragment' else 'cta_tile')
        owners = threads if basis == 'private_thread' else 1
        node = module.nodes[row['owner_node_ref']]
        ctx = module.contexts.get(node.entry_context_ref)
        # Inactive source allocations retain their original declaration facts.
        # A selected branch is not permission to simulate compiler allocation.
        if ctx is None and ref in facts:
            continue
        sizes = [numeric(query.resolve(r, ctx)) if ctx is not None else None for r in row['extent_refs']]
        elements = prod(sizes) if all(n is not None and n >= 0 for n in sizes) else None
        dtype = tvm.DataType(row['dtype'])
        width = (1 if row['dtype'] == 'bool' else dtype.bits / 8) * dtype.lanes
        reason = ('allocation_declaration_conflict' if row.get('conflict') else
                  'allocation_storage_unsupported' if kind == 'unknown' else
                  'cluster_allocation_unmodeled' if basis == 'cluster' else
                  'allocation_extent_unresolved' if elements is None else
                  'allocation_owners_unresolved' if owners is None else None)
        facts[ref] = ResourceAllocation('allocation:' + ref, ref, kind, basis,
            elements, width, owners, None if reason else elements * width * owners,
            'unavailable' if reason else 'declared', reason, row['owner_node_ref'])
    module.allocation_facts = facts
