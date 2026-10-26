"""Shared expression evaluation for conditions, addresses and workload.

Branch snapshots isolate lexical substitutions, private scalar facts and
analyzer ranges. General loop-exit summarization is handled separately.
"""

from contextlib import contextmanager
from typing import Any, Dict, Mapping, Tuple

from ..errors import Refusal
from .contracts import EvaluationDefinition


def _tvm():
    from tilelang import tvm
    return tvm


def _tirx():
    return _tvm().tirx


def shape_symbols(func):
    """Input declaration symbols, not locally bound loop/let variables."""
    t = _tirx()
    found = {}
    def visit(node):
        if isinstance(node, t.Var) and str(node.dtype).startswith('int'):
            found.setdefault(node.name, node)
    for buffer in func.buffer_map.values():
        for dim in list(buffer.shape) + list(buffer.strides):
            if not isinstance(dim, int):
                t.stmt_functor.post_order_visit(t.Evaluate(dim), visit)
    return found


def input_context(func, bindings, *, require_complete=True):
    """Shared input hydration; structural inspection may retain missing inputs.

    Returns context, bound-input records, local hydration limitations. It does
    not resolve operations, allocate target buffers or call the semantic Walker.
    """
    from math import prod
    contents = {name: value for name, value in bindings.items() if not isinstance(value, int)}
    integers = {name: value for name, value in bindings.items() if isinstance(value, int)}
    free = shape_symbols(func)
    unbound = sorted(name for name in free if name not in integers)
    if unbound and require_complete:
        raise Refusal('UNBOUND_SYMBOL', 'bind the shape symbols %s' % ', '.join(unbound))
    issues = [('UNBOUND_SYMBOL', 'unbound shape symbol: ' + name) for name in unbound]
    free.update({p.name: p for p in func.params if p not in func.buffer_map
                 and str(p.dtype).startswith('int') and p.name in integers and p.name not in free})
    ctx = ExpressionContext({var: int(integers[name]) for name, var in free.items() if name in integers})
    ctx.input_symbols.update(free.values())
    ctx.input_symbols.update(p for p in func.params if p not in func.buffer_map)
    ctx.input_buffers.update(b.data for b in func.buffer_map.values())
    records = tuple(sorted((name, int(integers[name])) for name in free if name in integers))
    for param in func.params:
        buffer = func.buffer_map.get(param)
        if buffer is None or buffer.name not in contents:
            continue
        try:
            shape = tuple(ctx.const(d, 'shape of %s' % buffer.name) for d in buffer.shape)
            value = contents[buffer.name]
            if isinstance(value, Mapping) and set(value) == {'fill'}:
                ctx.contents[buffer.data] = (shape, ('fill', value['fill']))
            elif isinstance(value, (list, tuple)) and len(value) == prod(shape):
                ctx.contents[buffer.data] = (shape, tuple(value))
            else:
                raise Refusal('BINDING_INVALID', "contents of %s must be %d values or {'fill': v}"
                              % (buffer.name, prod(shape)))
            ctx.content_views[buffer.data] = buffer
            records += (("%s[...]" % buffer.name, 'declared contents'),)
        except Refusal as error:
            if require_complete:
                raise
            issues.append((error.code, error.message))
    return ctx, records, tuple(issues)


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
        self.content_views: Dict[Any, Any] = {}  # declaration whose coordinates the recipe uses
        self.ranges: Dict[Any, Any] = {}
        self.temporal_vars: set = set()
        self.input_symbols: set = set(bindings)
        self.input_buffers: set = set()
        self.scalar_buffers: Dict[Any, Any] = {}
        self.unknown_loads: Dict[Any, str] = {}
        self.unknown_values: Dict[Any, str] = {}
        self.data_buffers: set = set()
        self.writes: set = set()
        self.definitions: Dict[Any, Any] = {}
        # Explicit representative execution context, distinct from lexical
        # bindings and from still-symbolic temporal/thread coordinates.
        self.fixed_coordinates: Dict[Any, Any] = {}

    def bind_range(self, var: Any, bounds: Any) -> None:
        self.analyzer.bind(var, bounds)
        self.ranges[var] = bounds

    def fork(self, *, range_overrides=None) -> "ExpressionContext":
        child = ExpressionContext({})
        child.vmap = dict(self.vmap)
        child.fixed_coordinates = dict(self.fixed_coordinates)
        child.loads = dict(self.loads)
        child.contents = dict(self.contents)
        child.content_views = dict(self.content_views)
        child.scalar_buffers = dict(self.scalar_buffers)
        child.unknown_loads = dict(self.unknown_loads)
        child.unknown_values = dict(self.unknown_values)
        child.data_buffers = set(self.data_buffers)
        child.writes = set(self.writes)
        child.definitions = dict(self.definitions)
        child.temporal_vars = set(self.temporal_vars)
        child.input_symbols = set(self.input_symbols)
        child.input_buffers = set(self.input_buffers)
        for var, bounds in self.ranges.items():
            child.bind_range(var, (range_overrides or {}).get(var, bounds))
        return child

    def definition_refs(self, expr):
        """References before dead-arm pruning, including frozen parent links."""
        t = _tirx()
        result = []
        def visit(node):
            key = node.buffer.data if isinstance(node, t.BufferLoad) and node.buffer.data in self.loads else node
            if isinstance(key, t.Var) and (key in self.vmap or key in self.loads):
                value = self.vmap[key] if key in self.vmap else self.loads[key]
                if key in self.definitions or not isinstance(value, (t.Var, t.IntImm, t.FloatImm, t.StringImm)):
                    definition = self.definitions.get(key)
                    if not any(d is definition for d in result):
                        result.append(definition)
        t.stmt_functor.post_order_visit(expr, visit)
        return tuple(result)

    def with_value_operands(self, projection):
        """Project admitted work operands through the same expression resolver.

        The original context remains the authority for addresses/control.
        Callers first prove complete definition ownership and construct its
        DefinitionProjection, which alone allocates symbols and validates aliases.
        Symbols are opaque logical values, not allocated hardware registers.
        """
        from .definitions import DefinitionProjection
        if not isinstance(projection, DefinitionProjection):
            raise Refusal("EXPRESSION_DEFINITION_UNSUPPORTED", "work operands require an internally allocated definition projection")
        child = self.fork()
        for operand in projection.for_context(self):
            child.vmap[operand.variable] = operand.symbol
        return child

    def _definition(self, value, scope, provenance=None):
        return EvaluationDefinition(self.subst(value, capture=True, preserve_evaluation=True, symbolic=True),
                                    tuple(self.ranges.items()),
                                    self.definition_refs(value if provenance is None else provenance), scope)

    @contextmanager
    def lexical_scope(self):
        """Bindings last through their body/sequence; mutable stores survive it."""
        bindings = dict(self.vmap)
        definitions = {key: self.definitions[key] for key in bindings if key in self.definitions}
        try:
            yield
        finally:
            for key in self.vmap:
                self.definitions.pop(key, None)
            self.definitions.update(definitions)
            self.vmap = bindings

    def bind_value(self, var: Any, value: Any, *, evaluation_scope=None, provenance=None) -> None:
        if str(var.dtype) == "handle":
            raise Refusal("ADDRESS_BINDING_UNSUPPORTED", "pointer-valued lexical bindings require address-preserving alias semantics")
        definition = self._definition(value, evaluation_scope, provenance)
        self.vmap[var] = definition.value
        self.definitions[var] = definition

    def scalar(self, buffer: Any) -> Any:
        if str(buffer.scope()) != "local.var" or any(
                self.const(dim, "private scalar shape") != 1 for dim in buffer.shape):
            raise Refusal("SCALAR_STATE_UNSUPPORTED", "state substitution requires a single-element local.var")
        self.scalar_buffers[buffer.data] = buffer
        return buffer.data

    def assign_scalar(self, buffer: Any, value: Any, *, evaluation_scope=None, provenance=None) -> None:
        key = self.scalar(buffer)
        definition = self._definition(value, evaluation_scope, provenance)
        self.loads[key] = definition.value
        self.definitions[key] = definition
        self.unknown_loads.pop(key, None)
        self.writes.add(key)

    def invalidate_scalar(self, buffer: Any, reason: str) -> None:
        key = self.scalar(buffer)
        self.loads.pop(key, None)
        self.definitions.pop(key, None)
        self.unknown_loads[key] = reason
        self.writes.add(key)

    def merge_branches(self, condition: Any, yes: Any, no: Any) -> None:
        """Join reachable private-state exits; None denotes an unreachable arm.

        Pass the unmodified entry context for a reachable missing else. The
        condition must already be evaluated in that entry context.
        """
        reachable = [ctx for ctx in (yes, no) if ctx is not None]
        if not reachable:
            return
        buffers = dict(self.scalar_buffers)
        for ctx in reachable:
            buffers.update(ctx.scalar_buffers)
        known, unknown = {}, {}
        for key, buffer in buffers.items():
            if any(key not in ctx.loads or key in ctx.unknown_loads for ctx in reachable):
                unknown[key] = "private scalar %s is not known on every reachable branch" % buffer.name
                continue
            try:
                values = [ctx.symbolic(ctx.loads[key]) for ctx in reachable]
            except Refusal as error:
                if error.code != "SCALAR_STATE_UNRESOLVED":
                    raise
                unknown[key] = str(error)
                continue
            if len(values) == 1 or _tvm().ir.structural_equal(values[0], values[1]):
                known[key] = values[0]
            elif str(values[0].dtype) == str(values[1].dtype):
                known[key] = self.symbolic(_tirx().Select(condition, values[0], values[1]))
            else:
                unknown[key] = "private scalar %s has incompatible branch types" % buffer.name
        self.scalar_buffers = buffers
        self.loads, self.unknown_loads = known, unknown
        for key in buffers:
            candidates = [ctx.definitions.get(key) for ctx in reachable]
            if candidates and all(candidate is candidates[0] for candidate in candidates):
                self.definitions[key] = candidates[0]
            else:
                # A simplified literal is not evidence that its definitions
                # performed no work. Keep the unavailable witness explicit.
                self.definitions[key] = None
        for ctx in reachable:
            self.writes.update(ctx.writes)

    def _content(self, node: Any, analyzer=None) -> Any:
        """A load of declared contents: a constant, or ``a*i + b`` when the values are affine along the index."""

        tirx = _tirx()
        shape, values = self.contents[node.buffer.data]
        analyzer = self.analyzer if analyzer is None else analyzer
        indices = [analyzer.simplify(i) for i in node.indices]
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
        return analyzer.simplify(tirx.Cast(node.buffer.dtype, index * step + line[0])
                                      if str(index.dtype) != str(node.buffer.dtype) else index * step + line[0])

    def scalar_store_enabled(self, stmt: Any) -> bool:
        """Only a proven unmasked, zero-index private scalar is a state write."""
        self.scalar(stmt.buffer)
        predicate = getattr(stmt, "predicate", None)
        if predicate is not None:
            enabled = self.subst(predicate)
            if not isinstance(enabled, _tirx().IntImm):
                raise Refusal("SCALAR_STATE_UNSUPPORTED", "conditional private scalar store is not resolved")
            if not bool(enabled.value):
                return False
        if len(stmt.indices) != len(stmt.buffer.shape) or any(
                self.const(index, "private scalar index") != 0 for index in stmt.indices):
            raise Refusal("SCALAR_STATE_UNSUPPORTED", "private scalar store requires zero indices")
        return True

    def _private_value(self, buffer: Any) -> bool:
        """Uninitialized control scalars, excluding ordinary runtime data."""
        return (buffer.data not in self.data_buffers and str(buffer.scope()) == "local.var"
                and str(buffer.dtype).startswith(("int", "uint", "bool"))
                and all(isinstance(dim, _tirx().IntImm) and int(dim.value) == 1 for dim in buffer.shape))

    def _content_load_in_bounds(self, node: Any) -> bool:
        """Query the original view using available constant shape parameters.

        This does not specialize active coordinates or rewrite buffer metadata.
        Recipe dimensions cannot stand in for an unbound declaration dimension.
        """
        tirx = _tirx()
        shape_bindings = {var: value for var, value in self.vmap.items()
                          if isinstance(value, tirx.IntImm)
                          and var not in self.temporal_vars
                          and var not in self.unknown_values}
        return len(node.indices) == len(node.buffer.shape) and all(
            self.analyzer.can_prove(index >= 0) and self.analyzer.can_prove(
                index < tirx.stmt_functor.substitute(extent, shape_bindings))
            for index, extent in zip(node.indices, node.buffer.shape))

    def symbolic(self, expr: Any) -> Any:
        """Resolve aliases without specializing active iteration coordinates.

        Range-aware subst/const are queries; they must not replace the symbolic
        expressions retained for addresses, versions or scope transitions.
        """
        return self.subst(expr, symbolic=True)

    def subst(self, expr: Any, *, capture: bool = False, preserve_evaluation: bool = False,
              symbolic: bool = False) -> Any:
        """Resolve facts; captures freeze unknown private reads at definition time.

        An opaque value represents the old unknown value, not a live read of
        mutable storage. It is rejected only when subsequently needed. Runtime
        data buffers retain their access expressions for workload extraction.
        """
        tirx = _tirx()
        if isinstance(expr, (int, bool)):
            expr = tirx.const(expr, "bool" if isinstance(expr, bool) else "int32")
        # Do not import range facts into coordinate normalization: even a
        # derived range can specialize a still-active temporal variable.
        simplifier = _tvm().arith.Analyzer() if symbolic and self.temporal_vars else self.analyzer
        unresolved = []
        invalid = []

        def unknown(node, reason):
            if capture:
                value = tirx.Var("unknown_private_value", node.dtype)
                self.unknown_values[value] = reason
                return value
            unresolved.append(reason)
            return None

        def post(node):
            if isinstance(node, tirx.BufferLoad):
                tracked = node.buffer.data in self.loads or node.buffer.data in self.unknown_loads
                private = self._private_value(node.buffer)
                if (preserve_evaluation or symbolic) and (tracked or private or node.buffer.data in self.contents):
                    predicate = getattr(node, "predicate", None)
                    if predicate is not None and not (isinstance(predicate, tirx.IntImm) and bool(predicate)):
                        invalid.append("substituted load predicate requires explicit evaluation proof")
                        return None
                    if node.buffer.data in self.contents and not self._content_load_in_bounds(node):
                        invalid.append("known-content substitution requires proven original load bounds")
                        return None
                if tracked or private:
                    indices = [self.analyzer.simplify(index) for index in node.indices]
                    predicate = getattr(node, "predicate", None)
                    if (len(indices) != len(node.buffer.shape)
                            or any(not isinstance(index, tirx.IntImm) or int(index.value) != 0 for index in indices)
                            or (predicate is not None and not self.analyzer.can_prove(predicate))):
                        invalid.append("private scalar load requires zero indices and a proven true predicate")
                        return None
                if node.buffer.data in self.unknown_loads:
                    return unknown(node, self.unknown_loads[node.buffer.data])
                if node.buffer.data in self.loads:
                    return self.loads[node.buffer.data]
                if node.buffer.data in self.contents:
                    return self._content(node, simplifier)
                if private:
                    return unknown(node, "private scalar %s was read before initialization" % node.buffer.name)
            return None

        for _ in range(8):  # let chains and loop counters may refer to each other
            substitutions = {**self.vmap, **self.fixed_coordinates}
            new = tirx.stmt_functor.substitute(expr, substitutions) if substitutions else expr
            new = tirx.stmt_functor.ir_transform(tirx.Evaluate(new), None, post, ["tirx.BufferLoad"]).value
            # Raise outside TVM callbacks to preserve product refusal codes.
            if invalid:
                raise Refusal("SCALAR_STATE_UNSUPPORTED", invalid[0])
            if unresolved:
                raise Refusal("SCALAR_STATE_UNRESOLVED", unresolved[0])
            if new.same_as(expr):
                break
            expr = new
        if not preserve_evaluation:
            expr = simplifier.simplify(expr)
        if not capture and self.unknown_values:
            tirx.stmt_functor.post_order_visit(expr, lambda node: unresolved.append(self.unknown_values[node])
                if isinstance(node, tirx.Var) and node in self.unknown_values else None)
            if unresolved:
                raise Refusal("SCALAR_STATE_UNRESOLVED", unresolved[0])
        return expr

    def const(self, expr: Any, what: str) -> int:
        tirx = _tirx()
        if isinstance(expr, int):
            return expr
        value = self.subst(expr)
        if isinstance(value, tirx.IntImm):
            return int(value.value)
        raise Refusal("UNBOUND_SYMBOL", "%s is not constant: %s (bind the symbols it uses)" % (what, value))
