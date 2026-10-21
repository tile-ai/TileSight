"""Capture-time expression products and actual value-consumer links.

Source contexts remain the address authority. One common materializer serves
recursive binding and store events; no deferred group admission is performed.
"""

from dataclasses import replace
from typing import Any, List, Tuple

from .accesses import access_mode, bind_accesses, require_element_bounds, storage_compatible
from .expression_domains import ExpressionDomains
from .contracts import MaterializedValue, Op
from .operations import _count_ops, _elements, _op_name
from ..errors import Refusal


def _reject(message):
    raise Refusal("DEFINITION_MATERIALIZATION_UNSUPPORTED", message)


def project_value(walker, raw, *, capture=False):
    """Resolve data operands without projecting address expressions.

    The original context is the address authority. BufferLoad nodes are opaque
    while value variables are substituted, then restored with original-context
    addresses. Supplied contents must not erase an actual data load.
    """
    from tilelang import tvm
    t = tvm.tirx
    registry = getattr(walker, "value_definitions", None)
    witnesses = walker.env.definition_refs(raw)
    records = tuple(item for d in witnesses if registry is not None
                    and (item := registry.captured(d)) is not None)
    if not capture and not records:
        return walker.env.symbolic(raw), walker.env, (), witnesses
    work_env = walker.env.with_value_operands(registry) if registry is not None else walker.env.fork()
    work_env.contents = {}
    for item in records:
        if item.value.scalar is not None:
            work_env.vmap[item.operand.symbol] = item.value.scalar
    masked = []
    def hide(load):
        if not isinstance(load, t.BufferLoad):
            return None
        symbol = t.Var("physical_read", load.dtype)
        indices = [walker.env.symbolic(index) for index in load.indices]
        predicate = getattr(load, "predicate", None)
        if predicate is not None:
            predicate = walker.env.symbolic(predicate)
        restored = t.BufferLoad(load.buffer, indices, predicate)
        masked.append((symbol, restored))
        return symbol
    hidden = t.stmt_functor.ir_transform(t.Evaluate(raw), hide, None, ["tirx.BufferLoad"]).value
    value = work_env.subst(hidden, capture=True, preserve_evaluation=True, symbolic=True)
    value = t.stmt_functor.substitute(value, dict(masked)) if masked else value
    # Only symbols actually present in data expressions own a value use.
    # A binding mentioned solely in an address stays with address accounting.
    used = []
    t.stmt_functor.post_order_visit(hidden, lambda n: used.append(n) if isinstance(n, t.Var) else None)
    records = tuple(item for item in records if any(v.same_as(item.operand.variable) for v in used))
    remaining = tuple(d for d in witnesses if not any(item.record.definition is d for item in records))
    return value, work_env, records, remaining


def value_operands(walker, records, actor, lanes):
    """Actual captured inputs, not arithmetic-only substitutions."""
    result = []
    scope = walker._evaluation_scope(actor)
    for item in records:
        value = item.value
        if value.buffer is not None:
            if item.record.scope != scope:
                _reject("captured value use has a different evaluation domain")
            result.append((value.buffer.name, value.buffer.shape, False,
                           replace(value.access, mode="read", sources=(walker._source,))))
    return tuple(result)


def record_value_uses(walker, records, products, *, captured=None):
    """Publish use evidence only after the actual operand products exist."""
    from .contracts import DefinitionValueUse
    registry = getattr(walker, "value_definitions", None)
    if not records:
        return
    event_id = walker.current_source_event[0]
    for item in records:
        name = None if item.value.buffer is None else item.value.buffer.name
        keys = tuple((event_id, ordinal) for ordinal, (_role, op) in enumerate(products)
                     if name is not None and any(a.mode == "read" and a.value == name
                         and a.storage.storage_id == item.value.access.storage.storage_id for a in op.accesses))
        alias = captured is item.value
        if name is not None and not keys and not alias:
            _reject("captured value has no actual consumer operand")
        registry.uses.append(DefinitionValueUse(item.record.definition, item.record.event_id,
                                               event_id, keys, name))


def materialize_expression(self, store, value, lanes, actor, out, *, capture=False):
    """Keep scratch coordinate maps local, including on failed materialization."""
    missing = object()
    previous = getattr(self, "_lane_coordinates", missing)
    try:
        return _materialize_expression(self, store, value, lanes, actor, out, capture=capture)
    finally:
        if previous is missing:
            if hasattr(self, "_lane_coordinates"):
                del self._lane_coordinates
        else:
            self._lane_coordinates = previous


def _materialize_expression(self, store, value, lanes, actor, out, *, capture=False):
    """One element statement -> loads of global reads, element work (and a reduce for an
    accumulation ``t = t + f`` / ``max`` / ``min`` over lanes ``t`` is not indexed by), and a
    store for a global target."""

    from .analyze import _tvm, _broadcasts
    tirx = self.tirx
    start = len(out)
    store_predicate = getattr(store, "predicate", None)
    if store_predicate is not None:
        resolved_predicate = self.env.subst(store_predicate)
        if isinstance(resolved_predicate, tirx.IntImm) and not bool(resolved_predicate):
            return
    self._require_access_predicate(store_predicate)
    projected, work_env, defined_inputs, definitions = project_value(self, value, capture=capture)
    captured_value = (projected if capture or defined_inputs else
                      self.env.subst(value, capture=True, preserve_evaluation=True, symbolic=True))
    original_loads = []
    tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), lambda node: original_loads.append(node)
                                     if isinstance(node, tirx.BufferLoad) else None)
    indices = [] if capture else [self.env.symbolic(i) for i in store.indices]
    value = projected
    if capture:
        for item in defined_inputs:
            if isinstance(value, tirx.Var) and value.same_as(item.operand.symbol):
                value_operands(self, (item,), actor, lanes)
                record_value_uses(self, defined_inputs, (), captured=item.value)
                return item.value
        if isinstance(value, (tirx.IntImm, tirx.FloatImm, tirx.Var)):
            result = MaterializedValue(scalar=value)
            record_value_uses(self, defined_inputs, (), captured=result)
            return result
    parallel = [l for l in lanes if l[2] == "parallel"]
    scope = "captured_value" if capture else self._scope(store.buffer)
    is_data_var = scope == "local.var"
    thread_sub = {}
    if not parallel and self.thread_var is not None:
        captured_threads = any(item.value.access is not None and any(
            kind == "thread" for _var, _count, kind in item.value.access.participation.lane_bindings)
            for item in defined_inputs)
        per_thread = scope == "local" or is_data_var or captured_threads or self._refers(indices + [value], self.thread_var)
        if per_thread:
            var, extent, expr = self._thread_lane(actor)
            if self.thread_select is None:
                lo = actor[0] if actor is not None else 0
                self._lane_coordinates = tuple(getattr(self, "_lane_coordinates", ())) + (
                    (self.thread_var, var, lo, extent),)
            sub = {self.thread_var: expr}
            thread_sub = sub
            indices = [self.env.symbolic(tirx.stmt_functor.substitute(i, sub)) for i in indices]
            value = tirx.stmt_functor.substitute(value, sub)
            captured_value = tirx.stmt_functor.substitute(captured_value, sub)
            self.env.bind_range(var, _tvm().ir.Range.from_min_extent(0, extent))
            lanes = [(var, extent, "thread")] + lanes
    active = [l for l in lanes if l[1] > 1]
    space = tuple(l[1] for l in active) or (1,)

    evaluation = None
    conditionals = []
    tirx.stmt_functor.post_order_visit(captured_value, lambda n: conditionals.append(n)
        if isinstance(n, tirx.Select) or isinstance(n, tirx.Call) and _op_name(n) == 'tirx.if_then_else' else None)
    if conditionals:
        candidate = ExpressionDomains(captured_value, lanes, self.env)
        for load in candidate.unique(reads=True):
            if self._scope(load.buffer) != 'global':
                continue
            try:
                require_element_bounds(load.indices, tuple(self.env.const(d, 'shape') for d in load.buffer.shape),
                                       self.env, what=load.buffer.name)
            except Refusal:
                if candidate.domain(load).axis == -1:
                    raise
                narrowed, child, _guard = candidate.read_projection(load)
                require_element_bounds(load.indices, tuple(child.const(d, 'shape') for d in load.buffer.shape),
                                       child, what=load.buffer.name)
                evaluation = candidate
        if evaluation is not None:
            evaluation.validate_definitions(definitions, self._evaluation_scope(actor))
            for load in evaluation.unique(reads=True):
                if self._scope(load.buffer) != 'global' and evaluation.domain(load).axis != -1:
                    raise Refusal('TARGET_ACCESS_PREDICATE_UNSUPPORTED', 'guarded on-chip reads require a separate target contract')
            value = captured_value

    # the target and the lanes that index it
    if capture:
        target_kind, target, target_lanes = "capture", None, active
    else:
        target_kind, target, target_lanes = self._element_target(store, indices, lanes, actor)
    reduced = [l for l in active if not any(l[0].same_as(v[0]) for v in target_lanes)]
    combine = None
    if reduced:
        combine = self._combiner(store, value, unchanged_only=evaluation is not None)
        value = combine[1]
        if evaluation is not None:
            terms = ExpressionDomains(value, lanes, self.env)
            if any(terms.domain(expr) != evaluation.domain(expr) for expr in terms.unique()):
                raise Refusal("EXPRESSION_DOMAIN_UNSUPPORTED", "accumulation changes terms evaluation domains")
            evaluation = terms
    elif not capture and self._reads_other_element(store, indices, value, lanes):
        raise Refusal("PARALLEL_UNSUPPORTED", "%s reads another element of itself across lanes "
                      "(a recurrence)" % store.buffer.name)
    loads: List[Any] = []
    raw_loads: List[Any] = []

    def collect(node):
        if isinstance(node, tirx.BufferLoad) and not (
                self._scope(node.buffer) == "local.var" and node.buffer.data not in self.data_vars):
            raw_loads.append(node)
    if evaluation is not None:
        raw_loads.extend(evaluation.unique(reads=True))
    else:
        tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), collect)
    # Do not raise Python semantic refusals inside TVM's FFI callback: TVM
    # wraps them as generic RuntimeError and loses our typed refusal boundary.
    for node in raw_loads:
        self._check_storage_layout(node.buffer)
        if self._scope(node.buffer) == "global":
            self._declared_tensor(node.buffer)
        if not any(node.buffer.data.same_as(previous.buffer.data)
                   and storage_compatible(self._source_buffer(node.buffer), self._source_buffer(previous.buffer))
                   and len(node.indices) == len(previous.indices)
                   and all(_tvm().ir.structural_equal(a, b) for a, b in zip(node.indices, previous.indices))
                   and _tvm().ir.structural_equal(getattr(node, "predicate", None), getattr(previous, "predicate", None))
                   for previous in loads):
            loads.append(node)
    counted = value
    if (capture or defined_inputs) and evaluation is None:
        # Structural equality may alpha-rename distinct Buffer.data variables.
        # Only the physical reads already deduplicated above share a value leaf.
        symbols = [tirx.Var("loaded_value", load.dtype) for load in loads]
        def count_leaf(node):
            if isinstance(node, tirx.BufferLoad):
                for load, symbol in zip(loads, symbols):
                    if node.buffer.data.same_as(load.buffer.data) and _tvm().ir.structural_equal(node, load):
                        return symbol
            return None
        counted = tirx.stmt_functor.ir_transform(tirx.Evaluate(value), None, count_leaf,
                                                ["tirx.BufferLoad"]).value
    ops, compute = _count_ops(counted, work_env, evaluation=evaluation)
    identity_value = next((item.value for item in defined_inputs if item.value.buffer is not None
                          and isinstance(value, tirx.Var) and value.same_as(item.operand.symbol)), None)
    if not ops and not capture and identity_value is None:
        ops = (("mov", 1.0, "cuda"),)
    out_shape = space if capture else target[1].shape if target_kind == "global" else target.shape
    reads: List[str] = []
    read_accesses = []
    read_temporaries = set()
    rows: List[str] = []
    for load in loads:
        original = next((node.indices for node in original_loads if node.buffer.data.same_as(load.buffer.data)
                         and len(node.indices) == len(load.indices)
                         and all(_tvm().ir.structural_equal(self.env.symbolic(
                                     tirx.stmt_functor.substitute(self.env.symbolic(a), thread_sub)), b)
                                 for a, b in zip(node.indices, load.indices))), load.indices)
        if evaluation is not None and self._scope(load.buffer) == 'global':
            read_lanes, read_env, guard = evaluation.read_projection(load)
            with self._environment(read_env):
                name, shape, by_first, access = self._element_operand(
                    load, read_lanes, actor, out, read_temporaries, original,
                    proved_guard=guard, fresh=capture)
        else:
            name, shape, by_first, access = self._element_operand(
                load, lanes, actor, out, read_temporaries, original, fresh=capture)
        read_accesses.append(access)
        if name in reads:
            continue
        reads.append(name)
        if by_first and not reduced and len(out_shape) >= 2 and shape[0] == out_shape[0]:
            rows.append(name)

    for name, shape, by_first, access in value_operands(self, defined_inputs, actor, lanes):
        if name not in reads:
            reads.append(name)
            read_accesses.append(access)

    self._definition_consumers().observe(definitions, guarded=evaluation is not None)

    # A buffer can have a row-compatible access and a different selected access
    # in the same operation. Select after collecting *all* maps, not at the
    # first occurrence of its name. The emitter checks row inputs first.
    selected = {a.value for a in read_accesses if a.coverage == "selected"}
    rows = [name for name in rows if name not in selected]

    def mapped_for(shape: Tuple[int, ...]) -> Tuple[str, ...]:
        return tuple(r for r in reads if r in selected or
                     (r not in rows and not _broadcasts(self.bufs[r].shape, shape)))

    if capture:
        if not ops:
            if (not isinstance(value, tirx.BufferLoad) or self._scope(value.buffer) != "global"
                    or len(reads) != 1):
                _reject("pure on-chip capture requires a separate value-version contract")
            result = MaterializedValue(self.bufs[reads[0]], read_accesses[0])
        else:
            target = self._hidden(self._unique("defined_value"), space, value.dtype)
            write = self._logical_access(target, "write", actor, lanes)
            # The captured register is indexed by its evaluation coordinates,
            # not by the address of any physical input or destination. Keep
            # these point accesses distinct from the whole-tile descriptor.
            coordinates = tuple(var for var, _count, _kind in active) or (tirx.IntImm("int32", 0),)
            write = replace(write, indices=tuple(map(str, coordinates)),
                normalized_indices=tuple(map(str, coordinates)),
                index_expressions=coordinates, normalized_expressions=coordinates,
                extents=tuple(1 for _ in coordinates), proof="captured_evaluation_coordinates")
            out.append((actor, bind_accesses(Op("elementwise", self._unique("define"),
                inputs=tuple(reads), output=target.name, ops=ops, compute_dtype=compute,
                row_inputs=tuple(rows), mapped_inputs=mapped_for(target.shape)), *read_accesses, write)))
            result = MaterializedValue(target, access_mode(write, "read"))
        record_value_uses(self, defined_inputs, out[start:], captured=result)
        return result

    if identity_value is not None and not ops and not reduced:
        if _elements(identity_value.buffer.shape) != _elements(out_shape):
            _reject("captured identity store changes its coordinate domain")
        if target_kind == "global":
            sl, hidden = target
            write = self._element_access(store.buffer, sl.tensor, "write", indices, lanes, actor, hidden,
                                         original_indices=store.indices, predicate=store_predicate)
            op = Op("store", self._unique("store_defined"), src=identity_value.buffer.name, dst=sl, engine="ldst")
        else:
            write = self._element_access(store.buffer, target.name, "write", indices, lanes, actor, target,
                                         original_indices=store.indices, predicate=store_predicate)
            op = Op("move", self._unique("store_defined"), src=identity_value.buffer.name, dst=target.name, engine="ldst")
        out.append((actor, bind_accesses(op, *read_accesses, write)))
        record_value_uses(self, defined_inputs, out[start:])
        return

    if reduced:
        if target_kind == "global":
            raise Refusal("PARALLEL_UNSUPPORTED", "accumulation into global %s" % store.buffer.name)
        red = _elements(tuple(l[1] for l in reduced))
        kept = _elements(tuple(l[1] for l in active if l not in reduced) or (1,))
        if kept != _elements(target.shape):
            raise Refusal("PARALLEL_UNSUPPORTED", "%d lanes accumulate into %s%r" % (kept, target.name, target.shape))
        partial = self._hidden(target.name + "__terms", (red,) + target.shape, "float32" if compute == "fp32" else store.buffer.dtype)
        write = self._element_access(store.buffer, target.name, "write", indices, lanes, actor, target,
                                     proof_lanes=target_lanes, original_indices=store.indices, predicate=store_predicate)
        out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + partial.name), inputs=tuple(reads), output=partial.name,
                              ops=ops, compute_dtype=compute, mapped_inputs=mapped_for(partial.shape)),
                              *read_accesses, self._logical_access(partial, "write", actor, lanes))))
        reducer = combine[0]
        out.append((actor, bind_accesses(Op("reduce", self._unique("reduce_%s_%s" % (reducer, target.name)), inputs=(partial.name,),
                              output=target.name, axis=0, reducer=reducer,
                              ops=(({"sum": "add"}.get(reducer, reducer), 1.0, "cuda"),), accumulate=True),
                              self._logical_access(partial, "read", actor, lanes), access_mode(write, "read"), write)))
        record_value_uses(self, defined_inputs, out[start:])
        return
    if target_kind == "global":
        sl, hidden = target
        out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + hidden.name), inputs=tuple(reads), output=hidden.name,
                              ops=ops, compute_dtype=compute, row_inputs=tuple(rows),
                              mapped_inputs=mapped_for(hidden.shape)), *read_accesses,
                              self._logical_access(hidden, "write", actor, lanes))))
        out.append((actor, bind_accesses(Op("store", self._unique("store_" + store.buffer.name), src=hidden.name, dst=sl, engine="ldst"),
                              self._logical_access(hidden, "read", actor, lanes),
                              self._element_access(store.buffer, sl.tensor, "write", indices, lanes, actor, hidden,
                                                   original_indices=store.indices, predicate=store_predicate))))
        record_value_uses(self, defined_inputs, out[start:])
        return
    elements, written = _elements(target.shape), _elements(space)
    if written > elements:
        raise Refusal("PARALLEL_UNSUPPORTED", "%d lanes write %s%r" % (written, target.name, target.shape))
    write = self._element_access(store.buffer, target.name, "write", indices, lanes, actor, target,
                                 original_indices=store.indices, predicate=store_predicate)
    if scope in ("shared", "shared.dyn"):
        # Compute's internal memory traffic is unknown in the official model.
        # A real scalar-derived shared store therefore owns two products:
        # arithmetic in a logical register, then the physical ldst write.
        # Identity stores have already taken the direct move path above.
        computed = self._hidden(self._unique(target.name + "__computed"), target.shape, store.buffer.dtype)
        out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + target.name),
            inputs=tuple(reads), output=computed.name, ops=ops, compute_dtype=compute,
            row_inputs=tuple(rows), mapped_inputs=mapped_for(computed.shape)),
            *read_accesses, self._logical_access(computed, "write", actor, lanes))))
        out.append((actor, bind_accesses(Op("move", self._unique("store_" + target.name),
            src=computed.name, dst=target.name, engine="ldst"),
            self._logical_access(computed, "read", actor, lanes), write)))
        record_value_uses(self, defined_inputs, out[start:])
        return
    out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + target.name), inputs=tuple(reads), output=target.name,
                          ops=ops, compute_dtype=compute, row_inputs=tuple(rows),
                          mapped_inputs=mapped_for(target.shape)), *read_accesses, write)))
    record_value_uses(self, defined_inputs, out[start:])
