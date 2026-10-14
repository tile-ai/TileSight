"""Shared expression evaluation for conditions, addresses and workload.

This first extraction preserves evaluation behavior. Scoped branch/loop state
handling is introduced separately; the mappings are still mutable at this step.
"""

from typing import Any, Dict, Mapping, Tuple

from ..errors import Refusal


def _tvm():
    from tilelang import tvm
    return tvm


def _tirx():
    return _tvm().tirx


class ExpressionContext:
    """Substitutions for shape symbols, let-bound names, scalar ``local.var`` values and
    declared input contents (``bindings`` may give the values of a small input tensor
    that steers control flow, such as sequence offsets or a block table)."""

    def __init__(self, bindings: Mapping[Any, int]) -> None:
        tvm = _tvm()
        self.analyzer = tvm.arith.Analyzer()
        self.vmap: Dict[Any, Any] = {var: tvm.tirx.IntImm("int32", value) for var, value in bindings.items()}
        self.loads: Dict[Any, Any] = {}
        self.contents: Dict[Any, Tuple[Tuple[int, ...], Any]] = {}   # buffer data -> (shape, flat values | ("fill", v))

    def _content(self, node: Any) -> Any:
        """A load of declared contents: a constant, or ``a*i + b`` when the values are affine along the index."""

        tirx = _tirx()
        shape, values = self.contents[node.buffer.data]
        indices = [self.analyzer.simplify(i) for i in node.indices]
        const = lambda v: tirx.const(v, node.buffer.dtype)
        if isinstance(values, tuple) and values[0] == "fill":
            return const(values[1])
        free = [d for d, i in enumerate(indices) if not isinstance(i, tirx.IntImm)]
        if len(free) > 1:
            return None
        strides = [1] * len(shape)
        for d in range(len(shape) - 2, -1, -1):
            strides[d] = strides[d + 1] * shape[d + 1]
        base = sum(int(i.value) * strides[d] for d, i in enumerate(indices) if d not in free)
        if not free:
            return const(values[base])
        d = free[0]
        line = [values[base + k * strides[d]] for k in range(shape[d])]
        step = line[1] - line[0] if len(line) > 1 else 0
        if any(line[k] != line[0] + k * step for k in range(len(line))) or any(isinstance(v, float) for v in line):
            return None
        index = indices[d]
        return self.analyzer.simplify(tirx.Cast(node.buffer.dtype, index * step + line[0])
                                      if str(index.dtype) != str(node.buffer.dtype) else index * step + line[0])

    def subst(self, expr: Any) -> Any:
        tirx = _tirx()

        def post(node):
            if isinstance(node, tirx.BufferLoad):
                if node.buffer.data in self.loads:
                    return self.loads[node.buffer.data]
                if node.buffer.data in self.contents:
                    return self._content(node)
            return None

        for _ in range(8):  # let chains and loop counters may refer to each other
            new = expr
            if self.loads or self.contents:
                new = tirx.stmt_functor.ir_transform(tirx.Evaluate(new), None, post, ["tirx.BufferLoad"]).value
            if self.vmap:
                new = tirx.stmt_functor.substitute(new, self.vmap)
            if new.same_as(expr):
                break
            expr = new
        return self.analyzer.simplify(expr)

    def const(self, expr: Any, what: str) -> int:
        tirx = _tirx()
        if isinstance(expr, int):
            return expr
        value = self.subst(expr)
        if isinstance(value, tirx.IntImm):
            return int(value.value)
        raise Refusal("UNBOUND_SYMBOL", "%s is not constant: %s (bind the symbols it uses)" % (what, value))
