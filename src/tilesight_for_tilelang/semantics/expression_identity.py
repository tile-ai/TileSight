"""Expression equality retains the identity of physical memory operands."""


def value_equal(left, right):
    from tilelang import tvm
    if not tvm.ir.structural_equal(left, right):
        return False
    def reads(expr):
        result = []
        tvm.tirx.stmt_functor.post_order_visit(expr, lambda n:
            result.append(n.buffer.data) if isinstance(n, tvm.tirx.BufferLoad) else None)
        return result
    a, b = reads(left), reads(right)
    return len(a) == len(b) and all(x.same_as(y) for x, y in zip(a, b))
