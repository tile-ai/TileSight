"""Exact retained-product attribution shared by emission and ordinary projection.

This joins records made at construction time. It does not search for writers,
infer dependencies, validate kernels, or change analysis admission.
"""
from collections import Counter

from .collector import occurrences
from .contracts import Op, TargetBindings, TargetOperandBinding, TargetProductBinding


def product_sites(neutral, emitted, builder_products):
    paths = dict(occurrences(neutral.items))
    events = {e.event_id: e for e in neutral.source_events}
    counts = Counter((b.event_id, b.product_index) for b in neutral.source_product_bindings)
    owners = Counter(id(paths[b.canonical_path]) for b in neutral.source_product_bindings
                     if b.canonical_path in paths)
    sites = tuple(emitted.program.op_sites())
    result, gaps = [], []
    for binding in neutral.source_product_bindings:
        key = binding.event_id, binding.product_index
        def gap(reason):
            gaps.append('target_product_binding:%s:%s' % (key, reason))
        event = events.get(binding.event_id)
        if event is None or not 0 <= binding.product_index < len(event.products):
            gap('source_ordinal_missing')
            continue
        op = paths.get(binding.canonical_path)
        if not isinstance(op, Op):
            gap('canonical_product_missing')
            continue
        if counts[key] != 1 or owners[id(op)] != 1:
            gap('canonical_product_ambiguous')
            continue
        actual = tuple(s for s in sites if s.op.op_id in builder_products
                       and builder_products[s.op.op_id][0] is op)
        if not actual:
            gap('builder_site_missing')
            continue
        if len({(s.launch, s.chain) for s in actual}) != 1:
            gap('representation_crosses_scopes')
            continue
        result.append(TargetProductBinding(key, binding.canonical_path, op, actual))
    return TargetBindings(tuple(result), gaps=tuple(dict.fromkeys(gaps)))


def bind_operands(products, refs, tensors, delegations):
    """Record delegation to actual Builder references, not inferred target edges.

Sites describe one product's representation group, possibly including casts.
They do not claim each operand appears in every site's reads/writes. Carried
updates can be represented by official carries instead of an op.writes entry.
"""
    operands, gaps = [], list(products.gaps)
    for binding in products.products:
        sites = tuple((s.launch, s.op.op_id) for s in binding.sites)
        for index, access in enumerate(binding.operation.accesses):
            if access.storage.scope == 'global':
                reference = tensors.get(access.value)
                consumer = 'official_tensor_access'
            else:
                reference = refs.get(access.value)
                consumer = ('official_carried_state' if getattr(reference, 'carried', False)
                            else 'official_buffer_flow')
            if reference is None or reference.name != access.value:
                gaps.append('target_operand_binding:%s:%d:reference_missing' % (binding.source_key, index))
                continue
            if not any(reference is actual for actual in delegations.get(id(binding.operation), ())):
                gaps.append('target_operand_binding:%s:%d:reference_not_delegated' % (binding.source_key, index))
                continue
            operands.append(TargetOperandBinding(binding.source_key, index, binding.canonical_path,
                access.storage.storage_id, access.mode, access.value, sites, consumer, reference))
    return TargetBindings(products.products, tuple(operands), tuple(dict.fromkeys(gaps)))


def binding_payload(bindings):
    if bindings is None:
        return None
    return {
        'status': 'delegated',
        'scope': 'retained_source_products',
        'observed_dag_edges': False,
        'gaps': list(bindings.gaps),
        'products': [{'source_product_key': p.source_key, 'canonical_path': p.canonical_path,
                      'representation_sites': [(s.launch, s.op.op_id) for s in p.sites]}
                     for p in bindings.products],
        'operands': [{'source_product_key': p.source_key, 'operand_index': p.operand_index,
                      'canonical_path': p.canonical_path, 'storage_id': p.storage_id,
                      'mode': p.mode, 'value': p.value, 'representation_sites': p.representation_sites,
                      'consumer': p.consumer, 'target_reference': p.reference.name}
                     for p in bindings.operands],
    }
