"""Detach S5 matrix/collective quantities after S6 allocation, without queries.

Instruction precision is distinct from pointer/result-expression dtype. Logical
register accesses remain evidence; only explicitly modeled shared staging adds
transfer cost. No participant or operation counts are recomputed here.
"""
from ...semantics.model_facts import Operation, Quantity


_PRECISIONS = {}
for names, dtype in (
    (('fp16', 'float16', '.f16'), 'float16'),
    (('bf16', 'bfloat16'), 'bfloat16'),
    (('fp32', 'float32', '.f32'), 'float32'),
    (('tf32', 'tfloat32', 'custom[tfloat32]'), 'tf32'),
    (('fp64', 'float64', '.f64'), 'float64'),
    (('e4m3', '.e4m3', 'float8_e4m3', 'float8_e4m3fn'), 'float8_e4m3fn'),
    (('e5m2', '.e5m2', 'float8_e5m2', 'float8_e5m2fn'), 'float8_e5m2'),
    (('int4', '.s4'), 'int4'), (('uint4', '.u4'), 'uint4'),
    (('int8', '.s8'), 'int8'), (('uint8', '.u8'), 'uint8'),
    (('int32', '.s32'), 'int32'), (('uint32', '.u32'), 'uint32'),
):
    _PRECISIONS.update(dict.fromkeys(names, dtype))


def bind_special(module, event, actor, participant, bound, issues):
    source = module.operations[event.operation_ref]
    matrix = source.semantics.get('matrix_instruction')
    # Existing warpgroup assembly is unchanged. Its memory accesses can be
    # shared/tmem rather than the logical register fragments of warp MMA.
    is_matrix = matrix and matrix.get('scope') != 'warpgroup'
    collective = source.semantics.get('collective')
    if not is_matrix and not collective:
        return None
    family = 'matrix_work' if is_matrix else 'collective_work'
    refs = {id(module.work_profiles[r]['quantity']): r for r in event.work_profile_refs}
    amounts, components, audit, assumptions = [], [], [], []
    if collective:
        assumptions.append('hardware_reduction_assumed')
    attrs = {}
    gaps = list(issues)
    dtype = None
    for q, value in bound:
        metric, ref = q['metric'], refs[id(q)]
        record = dict(profile_ref=ref, metric=metric, unit=q['unit'], value=value, dtype=q.get('dtype'),
                      component_index=q.get('component_index'),
                      storage=q.get('address_space'), transfer_role=q.get('transfer_role'),
                      fragment=q.get('fragment'), rule_ref=q.get('rule_ref'))
        assumptions.extend(a['kind'] for a in q.get('assumptions', ()))
        if is_matrix and metric in ('flops', 'integer_ops'):
            precision = tuple(_PRECISIONS.get(p) for p in q.get('mma_precisions', ()))
            shape = q.get('mma_shape', ())
            if len(precision) != 3 or None in precision or len(shape) != 3:
                gaps.append('matrix_cost_descriptor_missing')
                record['disposition'] = 'unresolved'
            else:
                attrs.update(zip(('m', 'n', 'k'), shape))
                attrs.update(a_dtype=precision[0], b_dtype=precision[1],
                             compute_dtype=precision[0], accumulation_dtype=precision[2])
                dtype = precision[2]
                amounts.append(Quantity(metric, q['unit'], value, 'closed_tile'))
                record['disposition'] = 'tensor_compute'
        elif not is_matrix and metric == 'warp_reduction_count':
            operator, dtype = q.get('reduction_operator'), q.get('dtype')
            if operator not in ('sum', 'max', 'min', 'and', 'or') or not dtype or dtype == 'handle':
                gaps.append('collective_cost_descriptor_missing')
                record['disposition'] = 'unresolved'
            else:
                components.append(dict(kind='compute', op_class='warp_reduce_' + operator,
                    dtype=dtype, count=value, profile_ref=ref, component_index=q.get('component_index')))
                record['disposition'] = 'hardware_collective_compute'
        elif metric in ('read_bytes', 'write_bytes'):
            space = q.get('address_space') or ''
            if space.startswith('local') or space == 'register':
                record['disposition'] = 'logical_register_access_no_separate_cost'
            elif (not is_matrix and space.startswith('shared') and
                  q.get('transfer_role') in ('internal_staging', 'logical_result')):
                components.append(dict(kind='transfer', direction=metric, bytes=value,
                    dtype=q['dtype'], profile_ref=ref, component_index=q.get('component_index')))
                record['disposition'] = 'shared_transfer'
            else:
                gaps.append('special_work_transfer_cost_unmapped')
                record['disposition'] = 'unresolved'
        else:
            gaps.append('special_work_quantity_unmapped:' + metric)
            record['disposition'] = 'unresolved'
        audit.append(record)
    if not bound and not gaps:
        gaps.append('special_work_profiles_missing')
    if is_matrix and not amounts and not gaps:
        gaps.append('matrix_arithmetic_work_missing')
    attrs.update(work_component_consumption=tuple(tuple(a.items()) for a in audit),
                 work_cost_assumptions=tuple(sorted(set(assumptions))))
    if not is_matrix:
        attrs['cost_components'] = tuple(tuple(c.items()) for c in components)
    row = Operation(event.event_id, event.source_operation_ref, actor, family,
        source.semantics['opcode'], dtype or 'float32', tuple(amounts),
        attributes=tuple(attrs.items()), issues=tuple(dict.fromkeys(gaps)), participant_count=participant)
    return row, tuple((event.event_id, reason) for reason in row.issues)
