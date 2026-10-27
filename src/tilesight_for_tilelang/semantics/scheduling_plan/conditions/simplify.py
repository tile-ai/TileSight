"""Small typed rewrites preceding the native arithmetic analyzer."""


def simplify(expression, analyzer, bindings=None):
    from tilelang import tvm
    t = tvm.tirx
    if not isinstance(expression, t.PrimExpr):
        return expression
    expression = t.stmt_functor.substitute(expression, bindings or {})

    def rewrite(node):
        if not isinstance(node, t.Call):
            return None
        name = getattr(node.op, 'name', '')
        args = node.args
        if str(node.dtype) == 'bool':
            if name in ('tirx.bitwise_and', 'tirx.bitwise_or') and len(args) == 2:
                return t.And(*args) if name.endswith('_and') else t.Or(*args)
            if name == 'tirx.bitwise_not' and len(args) == 1:
                return t.Not(args[0])
        if name == 'tirx.shift_right' and len(args) == 2 and isinstance(args[1], t.IntImm):
            dtype = tvm.DataType(args[0].dtype)
            width = str(dtype)
            shift = int(args[1].value)
            # No change of signed negative rounding or target overflow semantics.
            if dtype.lanes == 1 and width.startswith(('int', 'uint')) and 0 <= shift < dtype.bits - (1 if width.startswith('int') else 0):
                if width.startswith('uint') or analyzer.can_prove(args[0] >= 0):
                    return t.floordiv(args[0], 1 << shift)
        return None

    return analyzer.simplify(t.stmt_functor.ir_transform(t.Evaluate(expression), None, rewrite).value)
