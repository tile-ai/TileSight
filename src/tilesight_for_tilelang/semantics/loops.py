"""Scoped private-scalar loop transitions, without iteration expansion."""

from typing import Any, Dict, List

from ..errors import Refusal
from .contracts import ScalarRecurrence, StatementNode
from .context import ExpressionContext, _tirx, _tvm


def refers(expr: Any, var: Any) -> bool:
    found = []
    t = _tirx()
    t.stmt_functor.post_order_visit(expr, lambda node: found.append(node)
        if isinstance(node, t.Var) and node.same_as(var) else None)
    return bool(found)


def scalar_writes(tree: StatementNode, data_buffers: set) -> Dict[Any, List[StatementNode]]:
    """Potential stores, retaining nesting and operation identities for proofs."""
    t = _tirx()
    writes: Dict[Any, List[StatementNode]] = {}

    def visit(node):
        stmt = node.statement
        if node.kind == "loop" and isinstance(stmt.extent, t.IntImm) and int(stmt.extent.value) <= 0:
            return
        if node.kind == "branch" and isinstance(stmt.condition, t.IntImm):
            role = "then" if bool(stmt.condition.value) else "else"
            for child_role, child in node.children:
                if child_role == role:
                    visit(child)
            return
        if node.kind == "store" and str(stmt.buffer.scope()) == "local.var" \
                and stmt.buffer.data not in data_buffers:
            predicate = getattr(stmt, "predicate", None)
            if not (isinstance(predicate, t.IntImm) and not bool(predicate.value)):
                writes.setdefault(stmt.buffer.data, []).append(node)
        for _role, child in node.children:
            visit(child)

    visit(tree)
    return writes


def escaped_scalars(tree: StatementNode, buffers: Dict[Any, Any], bindings=None) -> set:
    """A private address passed to a call lacks a scalar-store-only proof."""
    return escaped_scalar_addresses((tree.statement,),buffers,bindings)


def escaped_scalar_addresses(expressions, buffers: Dict[Any, Any], bindings=None) -> set:
    """Pure address inventory for statements or explicitly evaluated operands."""
    t = _tirx()
    escaped = set()
    seen_aliases = set()
    aliases = {key: [value] for key, value in (bindings or {}).items()}

    def collect(node):
        if type(node).__name__ in ("Bind", "LetStmt", "Let"):
            aliases.setdefault(node.var, []).append(node.value)

    # This is a conservative address-reachability check, not state evaluation.
    # Union lexical definitions by identity, including definitions inside the
    # body, so no unproven alias can authorize a store-only recurrence.
    for expr in expressions:
        t.stmt_functor.post_order_visit(expr,collect)

    def visit(node):
        if not isinstance(node, t.Call):
            return
        if getattr(node.op, "name", None) == "tirx.address_of" and node.args:
            target = node.args[0]
            if isinstance(target, t.BufferLoad) and target.buffer.data in buffers:
                escaped.add(target.buffer.data)

        def argument(item):
            if isinstance(item, t.Var):
                if item in buffers:
                    escaped.add(item)
                if item not in seen_aliases:
                    seen_aliases.add(item)
                    for value in aliases.get(item, ()):
                        def alias_value(part):
                            # A scalar load captured in a value binding is not
                            # its storage address. Pointer-producing calls in
                            # that binding still need their own argument check.
                            if isinstance(part, t.Var):
                                argument(part)
                            elif isinstance(part, t.Call):
                                visit(part)
                        t.stmt_functor.post_order_visit(value, alias_value)
        for arg in node.args:
            t.stmt_functor.post_order_visit(arg, argument)

    for expr in expressions:
        t.stmt_functor.post_order_visit(expr,visit)
    return escaped


class LoopState:
    """One generic body iteration plus a checked exit into its parent context."""

    def __init__(self, entry: ExpressionContext, tree: StatementNode, start: int, extent: Any):
        self.entry, self.tree, self.start, self.extent = entry, tree, start, extent
        self.var = tree.statement.loop_var
        self.writes = scalar_writes(tree.child("body"), entry.data_buffers)
        self.buffers = {key: sites[0].statement.buffer for key, sites in self.writes.items()}
        candidates = {**entry.scalar_buffers, **self.buffers}
        escaped = escaped_scalars(tree.child("body"), candidates, entry.vmap)
        if escaped:
            raise Refusal("SCALAR_STATE_UNSUPPORTED", "private scalar address escapes inside loop %s" % self.var.name)
        self.child = entry.fork()
        self.child.writes = set()
        self.recurrences: Dict[Any, ScalarRecurrence] = {}
        self.locals = set()
        self._local_declarations(tree.child("body"))

    def _local_declarations(self, node: StatementNode) -> None:
        if node.kind == "block":
            self.locals.update(buffer.data for buffer in node.attribute("alloc_buffers", ()))
        # DeclBuffer describes an existing storage view; only AllocBuffer owns
        # new storage whose state must not escape this loop.
        if node.kind == "declaration" and isinstance(node.statement, _tirx().AllocBuffer):
            self.locals.add(node.statement.buffer.data)
        for _role, child in node.children:
            self._local_declarations(child)

    def begin(self) -> ExpressionContext:
        t = _tirx()
        self.child.temporal_vars.add(self.var)
        self.child.bind_range(self.var, _tvm().ir.Range.from_min_extent(
            self.start, self.extent if isinstance(self.extent, int) else self.extent.expr))
        if self.extent == 1:
            # One execution uses the entry scalar state, but its coordinate is
            # still symbolic inside the retained loop.
            return self.child
        body = self.tree.child("body")
        direct = [node for _role, node in body.children] if body.kind == "sequence" else [body]
        direct_ids = {node.source.node_id for node in direct if node.kind == "store"}
        for key, buffer in self.buffers.items():
            self.child.invalidate_scalar(buffer, "loop-carried state of %s has no proven transition" % buffer.name)
            sites = self.writes[key]
            if len(sites) != 1 or sites[0].source.node_id not in direct_ids:
                continue
            site = sites[0]
            value = site.statement.value
            if not isinstance(value, (t.Add, t.Sub)):
                continue
            load, amount = value.a, value.b
            if isinstance(value, t.Add) and isinstance(value.a, t.IntImm):
                load, amount = value.b, value.a
            if not (isinstance(load, t.BufferLoad) and load.buffer.same_as(buffer)
                    and isinstance(amount, t.IntImm)):
                continue
            if str(buffer.dtype) not in {"int32", "int64"} or str(buffer.dtype) != str(self.var.dtype):
                raise Refusal("SCALAR_STATE_UNSUPPORTED",
                              "scalar recurrence requires matching int32/int64 counter and loop-index types")
            # Validate with the entry state, not the invalidated generic state.
            if not self.entry.scalar_store_enabled(site.statement):
                continue
            try:
                initial = self.entry.symbolic(load)
            except Refusal as error:
                if error.code != "SCALAR_STATE_UNRESOLVED":
                    raise
                continue
            delta = int(amount.value) * (-1 if isinstance(value, t.Sub) else 1)
            bits = int(str(buffer.dtype)[3:])
            if not -(1 << (bits - 1)) <= delta < (1 << (bits - 1)):
                raise Refusal("SCALAR_STATE_UNSUPPORTED", "recurrence delta exceeds the scalar integer type")
            proof = ScalarRecurrence(self.tree.source, site.source, buffer, initial, delta)
            self.recurrences[key] = proof
            self.child.assign_scalar(buffer, initial + (self.var - self.start) * delta)
        return self.child

    def finish(self) -> None:
        t = _tirx()
        for key in self.writes:
            if key in self.locals:
                continue
            buffer = self.buffers[key]
            reason = "loop exit of %s is unresolved" % buffer.name
            if not isinstance(self.extent, int) or key in self.child.unknown_loads or key not in self.child.loads:
                self.entry.invalidate_scalar(buffer, reason)
                continue
            try:
                value = self.child.symbolic(self.child.loads[key])
            except Refusal as error:
                if error.code != "SCALAR_STATE_UNRESOLVED":
                    raise
                self.entry.invalidate_scalar(buffer, reason)
                continue
            value = t.stmt_functor.substitute(value, {
                self.var: t.IntImm(self.var.dtype, self.start + self.extent - 1)})
            value = self.entry.symbolic(value)
            leaked = any(refers(value, var) for var in self.child.ranges if var not in self.entry.ranges)
            if leaked:
                self.entry.invalidate_scalar(buffer, reason + "; local iteration variable remains")
            else:
                self.entry.assign_scalar(buffer, value)
