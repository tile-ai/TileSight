"""Hardware-collective work model over frozen context and reducer facts.

This is an explicit approximation, not a prediction of compiler instruction
selection. No IR lowering, value queries or dependency parsing happens here.
"""
from collections import Counter
from math import prod
from .participants import integer, thread_domain, complete_warp_count


POLICY = 'hardware_collective_work/v1'
ASSUMPTION = dict(policy_ref=POLICY, kind='hardware_reduction_assumed',
                  detail='Model each warp/subwarp reduction as one hardware collective; '
                         'omit shuffle/combine expansion and internal synchronization timing.')


def collective_specs(op, module):
    """Return quantity specifications and local gaps; never mutate inputs."""
    from tilelang import tvm
    descriptor = op.semantics['collective']
    domain = thread_domain(op, module)
    if domain is None:
        return [], ['collective_thread_domain_unresolved']
    axes, extents, points = domain
    args = {p.operand_id.rsplit('/', 1)[-1]: p for p in op.operands}
    specs = []

    def emit(metric, amount, dtype, **metadata):
        specs.append(dict(metric=metric, amount=amount, dtype=dtype,
                          rule_ref=POLICY, assumptions=[dict(ASSUMPTION)], **metadata))

    if descriptor['operation'] == 'max' and descriptor['scope'] == 'warp':
        warps = complete_warp_count(domain)
        if warps is None:
            return [], ['collective_incomplete_warp']
        emit('warp_reduction_count', warps, args['arg:0'].dtype,
             reduction_operator='max', count_unit='warp_collectives',
             group_size=32, group_count=warps, stage_group_counts=[1],
             resource_class_hint='hardware_reduction')
        return specs, []

    if descriptor['operation'] != 'thread_allreduce':
        return [], ['collective_work_model_unregistered']
    scope = module.nodes.get(descriptor.get('reducer_scope_ref'))
    reducer = scope.attributes.get('reducer') if scope else None
    if not reducer:
        return [], ['collective_reducer_unresolved']
    reduced = set()
    for pos in descriptor['axis_arguments']:
        operand = args['arg:' + str(pos)]
        expr = module.expressions[operand.expr_ref]
        if expr.symbol_ref:
            reduced.add(expr.symbol_ref)
        elif integer(operand.resolved_value) != 0:
            return [], ['collective_reduction_axis_unresolved']
    axis_ids = [a['axis_id'] for a in axes]
    if not reduced <= set(axis_ids):
        return [], ['collective_reduction_axis_unresolved']
    positions = [i for i, a in enumerate(axes) if a['axis_id'] in reduced]
    size = prod(extents[i] for i in positions)
    # The hardware approximation models contiguous, aligned warp/subwarp
    # groups. Noncontiguous layouts require a different communication model.
    substantial = [a['axis_id'] in reduced for a, n in zip(axes, extents) if n > 1]
    if (substantial != sorted(substantial, reverse=True) or size > 1024
            or (size <= 32 and 32 % size) or (size > 32 and size % 32)):
        return [], ['collective_layout_unresolved']
    if points is None:
        groups = prod(extents) // size
    else:
        populations = Counter(tuple(v for i, v in enumerate(p) if i not in positions) for p in points)
        if any(count != size for count in populations.values()):
            return [], ['collective_incomplete_reduction_group']
        groups = len(populations)
    partials = size // 32 if size > 32 else 0
    stages = [partials, 1] if partials else [1] if size > 1 else []
    operators = {'Add': 'sum', 'Max': 'max', 'Min': 'min', 'And': 'and', 'Or': 'or'}
    for i, ref in enumerate(reducer['result_refs']):
        expr = module.expressions[ref]
        symbols = [module.expressions[c].symbol_ref for _, c in expr.children]
        expected = {reducer['lhs_symbol_refs'][i], reducer['rhs_symbol_refs'][i]}
        if expr.opcode not in operators or len(symbols) != 2 or set(symbols) != expected:
            return [], ['collective_combiner_work_unresolved']
        source = args['arg:' + str(descriptor['input_arguments'][i])]
        dest = args['arg:' + str(descriptor['output_arguments'][i])]
        address = dest.address.value if isinstance(dest.address.value, dict) else {}
        dtype = tvm.DataType(source.dtype)
        dest_dtype = tvm.DataType(address.get('element_dtype', dest.dtype))
        if int(dtype.lanes) != 1 or int(dest_dtype.lanes) != 1:
            return [], ['collective_vector_work_unresolved']
        bits = (8 if source.dtype == 'bool' else int(dtype.bits)) * int(dtype.lanes)
        dest_bits = (8 if str(dest_dtype) == 'bool' else int(dest_dtype.bits)) * int(dest_dtype.lanes)
        if bits % 8 or dest_bits % 8:
            return [], ['collective_element_width_unresolved']
        width, dest_width = bits // 8, dest_bits // 8
        metadata = dict(reduction_operator=operators[expr.opcode], group_size=size,
                        group_count=groups, component_index=i,
                        input_predicate_policy='identity_not_execution_guard')
        emit('warp_reduction_count', groups * sum(stages), source.dtype,
             count_unit='warp_collectives', stage_group_counts=stages,
             resource_class_hint='hardware_reduction', **metadata)
        # Logical destination materialization. Inputs are already separate
        # value operations; never charge their BufferLoads again here.
        emit('write_bytes', groups * size * dest_width, str(dest_dtype),
             address=address, transfer_role='logical_result', **metadata)
        if partials:
            # Partial results and the final result are published through
            # shared memory. Model one result delivery to each participant.
            emit('write_bytes', groups * (partials + 1) * width, source.dtype,
                 address_space='shared', transfer_role='internal_staging', **metadata)
            emit('read_bytes', groups * (partials + size) * width, source.dtype,
                 address_space='shared', transfer_role='internal_staging', **metadata)
    return specs, []
