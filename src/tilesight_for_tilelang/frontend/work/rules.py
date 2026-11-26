"""Work quantities from frozen operation and execution-context facts only."""
from ...semantics.operations import TILE_FAMILIES, _SFU, _CUDA_CALLS
from ...semantics.call_descriptions import CALL_DESCRIPTIONS
from .numeric import numerical_work
from .collective import collective_specs, POLICY as COLLECTIVE_POLICY
from .matrix import matrix_specs, POLICY as MATRIX_POLICY


def quantities(op, module):
    from tilelang import tvm
    t = tvm.tirx
    opcode, kind = op.semantics['opcode'], op.semantics['kind']
    family = TILE_FAMILIES.get(opcode, (None,))[0]
    schema = CALL_DESCRIPTIONS.get(opcode)
    category = schema.category if schema else None
    result, issues = [], []
    args = {p.operand_id.rsplit('/', 1)[-1]: p for p in op.operands}
    from .formulas import FormulaInputs
    formula_inputs = FormulaInputs(t)

    def arg(i):
        p = args.get('arg:' + str(i))
        value = p.resolved_value.value if p and p.resolved_value.state == 'known' else None
        if p:
            formula_inputs.add(p, 'value', value)
        return value

    def address(i):
        p = args.get('arg:' + str(i)) if isinstance(i, int) else args.get(i)
        value = p.address.value if p and isinstance(p.address.value, dict) else {}
        if p:
            for field in ('extents', 'shape'):
                for index, item in enumerate(value.get(field, ())):
                    formula_inputs.add(p, field, item, index)
        return value

    def dtype_info(dtype):
        try:
            d = tvm.DataType(dtype)
            bits = int(d.bits)
            width = 1 if dtype.split('x')[0] == 'bool' else bits // 8 if bits > 0 and bits % 8 == 0 else None
            return int(d.lanes), width, dtype.startswith(('float', 'bfloat'))
        except (ValueError, TypeError):
            return 1, None, False

    def product(values):
        result = t.const(1, 'int64')
        for value in values:
            if value is None:
                return None
            result *= t.Cast('int64', value)
        return result

    def emit(metric, value, basis='scalar_invocation', a=None, hint=None):
        a = a or {}
        result.append(dict(metric=metric, value_expr=value, unit='bytes' if metric.endswith('bytes') else 'flops' if metric == 'flops' else 'operations',
            basis=basis, quantity_view='per_invocation', covered_axis_ids=[],
            access_effect_refs=[(op.instance_id, metric, a.get('storage_ref'))] if a else [],
            dtype=a.get('element_dtype', op.result_specs[0]['dtype'] if op.result_specs else None),
            address_space=a.get('address_space'), resource_class_hint=hint,
            state='known' if value is not None else 'unresolved', formula=formula_inputs.freeze(value)))

    def region(i):
        a = address(i)
        extents = a.get('extents')
        operand = args.get('arg:' + str(i))
        if operand and operand.address.reason == 'region_extent_unresolved':
            issues.append('arg:' + str(i) + '.extents_unresolved')
            return a, None
        # A scalar locator is one element, a bare pointer has no declared span.
        n = product(extents) if extents else (t.const(1, 'int64') if a.get('view_ref') else None)
        return a, n

    def memory(metric, a, count, basis):
        lanes, width, _ = dtype_info(a.get('element_dtype', ''))
        emit(metric, count * lanes * width if count is not None and width is not None else None, basis, a)

    if kind in ('address', 'coordinate', 'value', 'synchronization', 'control') or opcode in ('tl.infinity', 'tirx.infinity'):
        return 'dependency_only', [], [], 'semantic_event_or_address/v1'
    if kind == 'unknown':
        return 'unresolved', [], ['work_rule_unregistered:' + opcode], None
    dtype = op.result_specs[0]['dtype'] if op.result_specs else 'int32'
    numeric = numerical_work(op, dtype_info(dtype)[0])
    transfer = op.semantics.get('transfer')
    instruction = op.semantics.get('memory_instruction')
    policy = 'source_work_rules/v1'
    if op.semantics.get('external_symbol') == 'tileops::w4a16_dequant_word':
        # Per source invocation: shift + lop3, packed half2 subtraction, lane
        # selection. Do not assume compiler CSE between separate source calls.
        policy = 'w4a16_dequant_word/source_invocation/v1'
        emit('integer_ops', t.const(2, 'int64'), hint='scalar')
        result[-1]['dtype'] = 'uint32'
        emit('flops', t.const(2, 'int64'), hint='packed_16x2')
        emit('select_count', t.const(1, 'int64'), hint='scalar')
        for q in result:
            q['rule_ref'] = policy
    elif numeric:
        emit(numeric['metric'], t.const(numeric['lane_count'], 'int64'), hint=numeric['resource_class_hint'])
        result[-1].update(numeric)
        policy = numeric['rule_ref']
    elif instruction:
        from .participants import thread_domain, complete_warp_count
        domain = thread_domain(op, module)
        warps = complete_warp_count(domain) if domain is not None else None
        a = address(instruction['address_argument'])
        policy = 'stmatrix/warp_shared_write/v1'
        emit('write_bytes', t.const(warps * instruction['matrices'] * 128, 'int64')
             if warps is not None else None, 'tile_invocation', a)
        result[-1].update(rule_ref=policy, warp_count=warps)
        if warps is None:
            issues.append('stmatrix_complete_warp_domain_unresolved')
    elif transfer:
        policy = transfer.get('cost_policy', 'memory_transfer_work/v1')
        # S1 owns direction, count units and zero-fill semantics. S5 binds
        # per-issuer work; profile integration alone counts participating calls.
        predicate_index = transfer.get('source_predicate_argument')
        predicate = arg(predicate_index) if predicate_index is not None else t.const(True, 'bool')
        for side, metric in (('source', 'read_bytes'), ('destination', 'write_bytes')):
            a = address(transfer[side + '_argument'])
            if 'byte_count' in transfer:
                emit(metric, t.const(transfer['byte_count'], 'int64'), a=a)
            elif 'count_region_argument' in transfer:
                geometry = address(transfer['count_region_argument'])
                extents = geometry.get('extents', ())
                rank = transfer.get('count_region_trailing_dims', len(extents))
                count = product(extents[-rank:]) if len(extents) >= rank else None
                if not rank or (transfer.get('descriptor_rank') is not None
                        and geometry.get('tensor_map', {}).get('rank') != transfer['descriptor_rank']):
                    count = None
                if transfer.get('descriptor_rank') is not None:
                    if not geometry.get('tensor_map', {}).get('unit_element_strides'):
                        count = None
                    encoded = geometry.get('tensor_map', {}).get('element_dtype')
                    _, width, _ = dtype_info(encoded or '')
                    emit(metric, count * width if count is not None and width is not None else None,
                         transfer['basis'], a)
                else:
                    memory(metric, a, count, transfer['basis'])
            else:
                count = arg(transfer['count_argument']) if transfer.get('count_unit') == 'elements' else None
                memory(metric, a, count, 'scalar_invocation')
            quantity = result[-1]
            if side == 'source' and predicate_index is not None:
                value = quantity['value_expr']
                # Preserve the pre-folded predicate and amount for S6 rebinding.
                formula_value = t.if_then_else(predicate, value, t.const(0, 'int64')) if predicate is not None and value is not None else None
                quantity['formula'] = formula_inputs.freeze(formula_value)
                if type(predicate).__name__ == 'IntImm' and not int(predicate):
                    value = t.const(0, 'int64')
                else:
                    value = t.if_then_else(predicate, value, t.const(0, 'int64')) if predicate is not None and value is not None else None
                quantity.update(value_expr=value, state='known' if value is not None else 'unresolved',
                                source_predicate_operand_ref=args['arg:' + str(predicate_index)].operand_id)
            quantity.update(rule_ref=policy, transfer_side=side,
                            address_transform=transfer.get('address_transform'),
                            completion_protocol=transfer.get('completion_protocol'),
                            false_source_action=transfer.get('false_source_action'))
    elif opcode in ('buffer_load', 'buffer_store'):
        a = address('address')
        if 'address' in args:
            # BufferLoad dtype includes Ramp/Broadcast lanes; buffer dtype does not.
            a = dict(a, element_dtype=args['address'].dtype)
        memory('read_bytes' if opcode == 'buffer_load' else 'write_bytes', a, t.const(1, 'int64'), 'scalar_invocation')
    elif op.semantics.get('result_read_argument') is not None:
        a = address(op.semantics['result_read_argument'])
        # The registered helper returns exactly one scalar, not a tile or
        # the entire allocation reached by its pointer.
        a = dict(a, element_dtype=op.result_specs[0]['dtype'])
        memory('read_bytes', a, t.const(1, 'int64'), 'scalar_invocation')
    elif family in ('copy', 'fill'):
        for i, metric in (((0, 'read_bytes'), (1, 'write_bytes')) if family == 'copy' else ((0, 'write_bytes'),)):
            a, n = region(i)
            memory(metric, a, n, 'tile_invocation')
        if family == 'copy':
            src, n = region(0)
            dst, _ = region(1)
            if src.get('element_dtype') != dst.get('element_dtype'):
                emit('cast_count', n, 'tile_invocation', hint='conversion')
    elif family == 'gemm':
        dims = [arg(i) for i in (5, 6, 7)]
        a = address(0)
        emit('flops' if dtype_info(a.get('element_dtype', ''))[2] else 'integer_ops',
             2 * product(dims) if all(x is not None for x in dims) else None, 'tile_invocation', a, 'tensor_core')
        for i, metric in ((0, 'read_bytes'), (1, 'read_bytes'), (2, 'write_bytes')):
            a, n = region(i)
            memory(metric, a, n, 'tile_invocation')
        # Pinned TileLang gemm arg 9 is clear_accum. Keep its conditional read.
        a, n = region(2)
        clear = arg(9)
        memory('read_bytes', a, t.if_then_else(clear != 0, 0, n) if clear is not None and n is not None else None,
               'tile_invocation')
    elif family == 'reduce':
        src, count = region(0)
        dst, out_count = region(1)
        clear = arg(4)
        combines = t.max(count - out_count, 0) if count is not None and out_count is not None else None
        if clear is not None and combines is not None:
            combines = t.if_then_else(clear != 0, combines, count)
        else:
            combines = None
        memory('read_bytes', src, count, 'tile_invocation')
        memory('write_bytes', dst, out_count, 'tile_invocation')
        memory('read_bytes', dst, t.if_then_else(clear != 0, 0, out_count)
               if clear is not None and out_count is not None else None, 'tile_invocation')
        name = str(getattr(arg(2), 'value', arg(2)))
        emit('flops' if name in ('sum', 'abssum') and dtype_info(src.get('element_dtype', ''))[2] else 'combine_count',
             combines, 'tile_invocation')
        if name in ('abssum', 'absmax'):
            emit('abs_count', count, 'tile_invocation')
    elif category in ('atomic_scalar', 'atomic_tile') or (opcode == 'tl.atomic_max_elem_op' and kind == 'memory'):
        dest = 1 if category == 'atomic_tile' else 0
        a, n = region(dest)
        basis = 'tile_invocation' if category == 'atomic_tile' else 'scalar_invocation'
        n = n if category == 'atomic_tile' else t.const(1, 'int64')
        memory('read_bytes', a, n, basis)
        memory('write_bytes', a, n, basis)
        emit('atomic_update_count', n, basis, a, 'atomic_without_contention')
        if category == 'atomic_tile':
            src, size = region(0)
            memory('read_bytes', src, size, basis)
        if opcode == 'tl.atomic_max_elem_op':
            # S1 validates the scalar signature and destination effect. The
            # value argument's own operations already account for its reads.
            # One max update includes the comparison; do not add another op.
            policy = 'atomic_max_work/v1'
            for quantity in result:
                quantity.update(rule_ref=policy, atomic_operation='max')
    elif category == 'scan':
        src, count = region(0)
        dst, out_count = region(1)
        memory('read_bytes', src, count, 'tile_invocation')
        memory('write_bytes', dst, out_count, 'tile_invocation')
        shape, axis, reverse = src.get('extents', ()), arg(2), arg(3)
        if type(axis).__name__ == 'IntImm' and 0 <= int(axis) < len(shape) and type(reverse).__name__ == 'IntImm':
            n = t.Cast('int64', shape[int(axis)])
            tail = n % 32
            within = (n // 32) * 129 + sum(t.max(tail - d, 0) for d in (1, 2, 4, 8, 16))
            first = t.if_then_else(tail != 0, tail, t.min(n, 32)) if int(reverse) else t.min(n, 32)
            rows = product([s for j, s in enumerate(shape) if j != int(axis)])
            emit('add_count', rows * (within + t.max(n - first, 0)), 'tile_invocation')
        else:
            emit('add_count', None, 'tile_invocation')
    elif op.semantics.get('remote_memory'):
        emit('read_bytes', t.const(op.semantics['remote_memory']['element_bytes'], 'int64'), a=address(1))
    elif category in ('rng_init', 'rng_sample'):
        emit('rng_initialization_count' if category == 'rng_init' else 'random_sample_count', t.const(1, 'int64'))
    elif (kind == 'collective' and op.semantics.get('collective')) or op.semantics.get('matrix_instruction'):
        policy = MATRIX_POLICY if op.semantics.get('matrix_instruction') else COLLECTIVE_POLICY
        specs, gaps = matrix_specs(op, module) if policy == MATRIX_POLICY else collective_specs(op, module)
        if gaps:
            return 'unresolved', [], gaps, policy
        for spec in specs:
            spec = dict(spec)
            metric, amount = spec.pop('metric'), spec.pop('amount')
            a = spec.pop('address', None)
            emit(metric, t.const(amount, 'int64'), 'tile_invocation', a,
                 spec.get('resource_class_hint'))
            result[-1].update(spec)
    elif kind in ('compute', 'collective'):
        dtype = op.result_specs[0]['dtype'] if op.result_specs else 'int32'
        lanes, _, floating = dtype_info(dtype)
        if opcode in ('tirx.reinterpret', 'tir.reinterpret'):
            return 'dependency_only', [], [], 'bit_reinterpretation/v1'
        if opcode in ('Broadcast', 'Ramp'):
            return 'dependency_only', [], [], 'vector_construction/v1'
        metric, hint = ('flops' if floating else 'integer_ops'), 'scalar'
        amount = lanes
        if opcode == 'Cast':
            metric = 'cast_count'
        elif opcode in _SFU:
            metric, hint = 'sfu_count', _SFU[opcode]
        elif kind == 'collective':
            metric, hint = 'collective_count', 'shuffle'
        elif opcode in ('tirx.if_then_else', 'Select'):
            metric = 'select_count'
        elif opcode in ('LT', 'LE', 'GT', 'GE', 'EQ', 'NE'):
            metric = 'compare_count'
        elif opcode in ('tl.ieee_fmaf', 'tirx.fma'):
            amount *= 2
        elif opcode not in {'Add', 'Sub', 'Mul', 'Div', 'FloorDiv', 'Mod', 'FloorMod', 'Min', 'Max',
                            'LT', 'LE', 'GT', 'GE', 'EQ', 'NE', 'And', 'Or', 'Not', 'tl.ieee_frcp'} and opcode not in _CUDA_CALLS:
            if op.semantics.get('external_symbol') not in ('__vmaxu2', '__umulhi', '__vcmpgtu2'):
                return 'unresolved', [], ['work_rule_unregistered:' + opcode], None
        if op.semantics.get('external_symbol') in ('__vmaxu2', '__vcmpgtu2'):
            amount *= 2  # Two packed unsigned 16-bit lanes in a uint32 result.
            hint = 'packed_16x2'
        emit(metric, t.const(amount, 'int64'), hint=hint)
    else:
        return 'unresolved', [], ['work_rule_unregistered:' + opcode], None
    for q in result:
        if q['state'] != 'known':
            issues.append(q['metric'] + '_base_quantity_unresolved')
    return 'quantified', result, issues, policy
