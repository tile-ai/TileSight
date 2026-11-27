"""Architecture-neutral operand facts needed by scalar cost models."""
from .integrate import number


def integer_division(op, module, query):
    if op.semantics.get('opcode') not in ('FloorDiv', 'FloorMod', 'Div', 'Mod'):
        return None
    values = [p for p in op.operands if p.role != 'resource']
    if len(values) != 2 or any(p.dtype not in ('int32', 'uint32') for p in values):
        return None
    left, right = (p.resolved_value for p in values)
    if (left.state != 'known' or right.state != 'known' or left.value is None or
            not hasattr(left.value, 'dtype')):
        return None
    divisor = number(right.value)
    if not isinstance(divisor, int) or not 1 < divisor < (1 << 31):
        return None
    context = module.contexts[op.execution_context_ref]
    if not query.analyzer(context).can_prove(left.value >= 0):
        return None
    return dict(constant_divisor=divisor, nonnegative_dividend=True,
                evidence='frozen_axis_bounds', operand_refs=tuple(p.expr_ref for p in values))
