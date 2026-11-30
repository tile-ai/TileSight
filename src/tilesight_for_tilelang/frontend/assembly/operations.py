"""Frozen operation facts to the existing detached semantic table."""
import hashlib
import json
from dataclasses import replace
from ...semantics.model_facts import Operation, Access, Quantity, ParticipantCountFact
from ...semantics.operations import TILE_FAMILIES, _SFU
from ...semantics.call_descriptions import CALL_DESCRIPTIONS
from ..work.integrate import number


NAMES = dict(Add='add', Sub='sub', Mul='mul', Div='div', FloorDiv='floordiv',
             Mod='mod', FloorMod='mod', Min='min', Max='max', Cast='convert',
             LT='lt', LE='le', GT='gt', GE='ge', EQ='eq', NE='ne',
             And='and', Or='or', Not='not', Select='conditional',
             buffer_load='load', buffer_store='store')


def scalar(value):
    if type(value).__name__ == 'StringImm':
        return str(value.value)
    n = number(value)
    return n if n is not None else str(value)


def storage(scope):
    return 'global' if scope == 'global' else 'smem' if scope.startswith('shared') else 'register'


def bind(model, event, enclosing_axes):
    from tilelang import tvm
    record = model.event_facts[event.event_id]
    source = model.operations[record.operation_ref]
    semantic, opcode = source.semantics, source.semantics['opcode']
    p = event.participants.value or {}
    frame, points = tuple(p.get('frame', ())), p.get('exact_points')
    membership = (frame, points if points is not None else p.get('membership_guards', ()))
    actor = 'actor:' + hashlib.sha256(json.dumps(membership, default=str).encode()).hexdigest()[:16]
    participant = ParticipantCountFact('exact_subset' if points is not None else 'unresolved',
                                       len(points) if points is not None else None, frame, source='S6')
    dtype = source.result_specs[0]['dtype'] if source.result_specs else 'int32'
    family = TILE_FAMILIES.get(opcode, (None,))[0]
    matrix = semantic.get('matrix_instruction') or {}
    if matrix.get('scope') == 'warpgroup':
        family = 'gemm'
    family = {'reduce': 'reduction'}.get(family, family)
    schema = CALL_DESCRIPTIONS.get(opcode)
    category = schema.category if schema else None
    if category in ('atomic_scalar', 'atomic_tile', 'scan', 'rng_init', 'rng_sample'):
        family = category
    if opcode == 'tl.atomic_max_elem_op' and semantic['kind'] == 'memory':
        family = 'atomic_scalar'
    if source.work['disposition'] == 'dependency_only' or event.work_allocation.get('work_owner') is False:
        return Operation(event.event_id, event.source_operation_ref, actor, 'control', opcode, dtype,
                         participant_count=participant), ()
    bound, issues = record.quantities, record.issues
    from .special_work import bind_special
    special = bind_special(source, event, actor, participant, bound, issues)
    if special is not None:
        return special
    attrs, accesses, by_argument = {}, [], {}
    args = {p.operand_id.rsplit('/', 1)[-1]: p for p in source.operands}
    def arg(index):
        p = args.get('arg:' + str(index))
        return scalar(p.resolved_value.value) if p and p.resolved_value.state == 'known' else None
    for position, mode in semantic['effects']:
        key = 'address' if position in ('self', 'address') else 'arg:' + str(position)
        operand = args.get(key)
        address = operand.address.value if operand and isinstance(operand.address.value, dict) else {}
        ref = address.get('storage_ref')
        declaration = model.storages.get(ref, {})
        if ref is None:
            continue
        element_dtype = address.get('element_dtype', declaration.get('dtype', ''))
        d = tvm.DataType(element_dtype)
        width = (1 if element_dtype == 'bool' else int(d.bits)/8) * int(d.lanes)
        accesses.append(Access(ref, storage(address.get('address_space', declaration.get('scope', ''))),
            mode, element_dtype, tuple(scalar(v) for v in declaration.get('shape', ())),
            tuple(scalar(v) for v in address.get('offsets', ())),
            tuple(scalar(v) for v in address.get('extents', ())),
            tuple(scalar(v) for v in address.get('strides', ())), element_bytes=width,
            element_offset=str(address.get('element_offset', 0)), view_ref=address.get('view_ref')))
        from .cache_access import bind_cache_access
        accesses[-1] = bind_cache_access(model, operand, event, enclosing_axes, accesses[-1])
        by_argument[position] = accesses[-1]
    transfer = semantic.get('transfer')
    if transfer:
        # Consume S1's direction and value semantics, never infer them from
        # argument/effect order or re-parse an external helper's name.
        family = 'copy'
        accesses = [by_argument[i] for i in (transfer['source_argument'], transfer['destination_argument'])
                    if i in by_argument]
        if transfer.get('value_semantics') == 'bitwise':
            attrs['transfer_mode'] = 'bitwise'
            attrs['transfer_engine'] = 'ldst'
        elif transfer.get('completion_protocol') == 'cp_async_group':
            attrs['transfer_engine'] = 'ldst'
        if transfer.get('engine'):
            attrs['transfer_engine'] = transfer['engine']
        if transfer.get('address_transform'):
            attrs['address_transform'] = transfer['address_transform']
            attrs['transfer_cost_policy'] = transfer['cost_policy']
    elif semantic.get('result_read_argument') is not None or semantic.get('remote_memory'):
        family = 'scalar'
    if family is None:
        family = 'scalar'
    name = NAMES.get(opcode, _SFU.get(opcode, opcode.split('.')[-1]))
    external_cost = {'__umulhi': 'mul_hi_unsigned', '__vmaxu2': 'max',
                     '__vcmpgtu2': 'gt', '__vcmpgeu2': 'ge', '__vcmpeq2': 'eq'}
    name = external_cost.get(semantic.get('external_symbol'), name)
    # Preserve packed identity independently of the scalar cost-class name.
    # Two logical lane operations are not necessarily two issued instructions.
    if semantic.get('external_symbol') == '__vmaxu2' and any(
            q.get('resource_class_hint') == 'packed_16x2' for q, _ in bound):
        attrs['instruction_form'] = 'unsigned_max_16x2'
    if family in ('atomic_scalar', 'atomic_tile', 'scan'):
        name = opcode
    elif semantic.get('result_read_argument') is not None or semantic.get('remote_memory'):
        name = 'load'
    elif (semantic.get('memory_instruction') or {}).get('kind') == 'warp_matrix_store':
        name = 'store'
    if accesses and family in ('copy', 'gemm', 'fill', 'reduction'):
        dtype = accesses[0].dtype
    if family == 'gemm':
        attrs.update(zip(('m', 'n', 'k'), matrix['shape'] if matrix.get('scope') == 'warpgroup'
                         else (arg(i) for i in (5, 6, 7))))
        attrs['batch'] = 1
    elif family == 'reduction':
        name, attrs['axis'] = arg(2), arg(3)
    if semantic['kind'] == 'compute' and family == 'scalar':
        values = [p for p in source.operands if p.role != 'resource' and p.dtype != 'handle']
        if values:
            attrs['input_dtype'] = values[0].dtype
            attrs['compute_dtype'] = dtype if opcode == 'Cast' else values[0].dtype
    amounts = []
    arithmetic = 0.
    for q, value in bound:
        if q.get('memory_completion_class'):
            attrs['memory_completion_class'] = q['memory_completion_class']
        if q.get('shared_read_service_ratio') is not None:
            amounts.append(Quantity('shared_read_service_bytes', 'bytes',
                                    value * q['shared_read_service_ratio'], 'closed_tile'))
        if q.get('integer_division'):
            attrs['constant_divisor'] = q['integer_division']['constant_divisor']
            attrs['nonnegative_dividend'] = q['integer_division']['nonnegative_dividend']
        if q.get('work_cost_assumptions'):
            attrs['work_cost_assumptions'] = tuple(dict.fromkeys(
                attrs.get('work_cost_assumptions', ()) + tuple(q['work_cost_assumptions'])))
        if q.get('rule_ref') == 'w4a16_dequant_word/source_invocation/v1':
            attrs['cost_implementation'] = q['rule_ref']
        metric = q['metric']
        mapped = {'read_bytes': 'declared_read_bytes', 'write_bytes': 'declared_write_bytes'}.get(metric, metric)
        if family == 'scan' and metric == 'add_count':
            mapped = 'implementation_add_count'
        refs = q.get('access_effect_refs', ())
        buffer = refs[0][2] if len(refs) == 1 else None
        amounts.append(Quantity(mapped, q['unit'], value, 'closed_tile', storage(q['address_space'])
                                if q.get('address_space') else None, buffer=buffer))
        if metric not in ('read_bytes', 'write_bytes'):
            arithmetic += value/2 if opcode in ('tl.ieee_fmaf', 'tirx.fma') and metric == 'flops' else value
        if family == 'reduction' and metric == 'flops':
            amounts.append(Quantity('combine_count', 'operations', value, 'closed_tile'))
        if family == 'scalar' and metric in ('read_bytes', 'write_bytes'):
            amounts.append(Quantity(metric, 'bytes', value, 'closed_tile'))
        if family == 'fill' and metric == 'write_bytes' and accesses:
            amounts.append(Quantity('declared_write_elements', 'elements', value/accesses[0].element_bytes, 'closed_tile'))
    if family == 'scalar' and semantic['kind'] in ('compute', 'collective'):
        amounts.append(Quantity('operation_count', 'operations', arithmetic, 'closed_tile'))
    row = Operation(event.event_id, event.source_operation_ref, actor, family, name, dtype,
                    tuple(amounts), tuple(accesses), attributes=tuple(attrs.items()),
                    participant_count=participant, issues=issues)
    if family == 'gemm' and not issues:
        from ...semantics.work_partitions import partition_marker
        flops = next((q.value for q in amounts if q.metric in ('flops', 'integer_ops')), None)
        if flops is not None:
            marker = partition_marker(row, tuple(d['domain_ref'] for d in event.work_allocation.get('source_domains', ()))
                                      or (event.event_id,), flops)
            if marker:
                row = replace(row, attributes=row.attributes + (marker,))
    return row, tuple((event.event_id, reason) for reason in issues)
