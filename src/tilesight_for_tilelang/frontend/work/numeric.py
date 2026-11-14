"""Per-call numerical work; no data evaluation, domain counting or timing."""


# operation, metric, arithmetic mode, logical lanes (None means dtype lanes)
_RULES = {
    'tl.fast_rcp': ('reciprocal', 'reciprocal_count', 'fast', None),
    '__fdividef': ('divide', 'division_count', 'fast', None),
    'tl.ieee_fdiv': ('divide', 'division_count', 'ieee', None),
    'tl.ieee_add': ('add', 'flops', 'ieee', None),
    'tl.ieee_mul': ('multiply', 'flops', 'ieee', None),
    'tl.min2': ('min', 'min_count', 'packed', 2),
    'tl.max2': ('max', 'max_count', 'packed', 2),
    'tl.mul2': ('multiply', 'flops', 'packed', 2),
    'tl.abs2': ('abs', 'abs_count', 'packed', 2),
    '__vcmpgeu2': ('compare_ge_unsigned', 'compare_count', 'packed', 2),
    '__vcmpeq2': ('compare_eq', 'compare_count', 'packed', 2),
}


def numerical_work(op, dtype_lanes):
    semantic = op.semantics
    if semantic['kind'] != 'compute' or semantic['completion'] != 'immediate':
        return None
    name = semantic.get('external_symbol') or semantic['opcode']
    rule = _RULES.get(name)
    if rule is None:
        return None
    operation, metric, mode, packed_lanes = rule
    lanes = packed_lanes if packed_lanes is not None else dtype_lanes
    result = dict(numeric_operation=operation, metric=metric, arithmetic_mode=mode,
                  lane_count=lanes, rule_ref='numeric_work/v1:' + name,
                  resource_class_hint=operation + '_' + mode)
    if mode == 'ieee':
        # S1 has validated the literal rounding-mode operand. Preserve its
        # identity too; numerical inputs need not have resolved values.
        operand = next(p for p in op.operands if p.operand_id.endswith('/arg:2'))
        result['rounding_operand_ref'] = operand.operand_id
        value = operand.resolved_value.value
        result['rounding_mode'] = str(getattr(value, 'value', value)) if operand.resolved_value.state == 'known' else None
    return result
