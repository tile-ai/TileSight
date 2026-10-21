"""Original definition-use roles and actual capture-time value identities.

This inventory records syntax references only. The recursive interpreter owns
execution domains and order; captured products own value work and use links.
"""

from .contracts import DefinitionOperand, DefinitionUse
from .operations import _op_name, pure_value_call
from ..errors import Refusal


def _reject(message):
    raise Refusal("EXPRESSION_DEFINITION_UNSUPPORTED", message)


class DefinitionProjection:
    """Allocate opaque operand identities; callers cannot supply the symbols.

    Reuse is allowed only for an original Var alias referencing the earlier
    immutable definition witness. Equal expressions, names and shapes do not
    establish aliases. The projection never changes source expression contexts.
    """

    def __init__(self):
        self._operands = {}
        self.produced = {}
        self.uses = []

    def resolve(self, witness):
        operand = self._operands.get(id(witness))
        return operand if operand is not None and operand.definition is witness else None

    def publish(self, record, value, products):
        """Publish one actual capture; no source-name or expression matching."""
        from tilelang import tvm
        from .contracts import ProducedDefinition
        if record.event_id is None or self.resolve(record.definition) is not None:
            _reject("definition capture must have one occurrence and witness")
        if record.context.definitions.get(record.statement.var) is not record.definition:
            _reject("definition capture does not own its immutable witness")
        if any(item.record.event_id == record.event_id for item in self.produced.values()):
            _reject("definition event already owns another value")
        raw = record.statement.value
        parent = self.captured(record.context.definitions.get(raw)) if isinstance(raw, tvm.tirx.Var) else None
        symbol = (parent.operand.symbol if parent is not None and parent.value is value
                  and str(raw.dtype) == str(record.statement.var.dtype)
                  else tvm.tirx.Var("definition_value", record.statement.var.dtype))
        operand = DefinitionOperand(record.statement.var, record.definition, symbol)
        self._operands[id(record.definition)] = operand
        self.produced[id(record.definition)] = ProducedDefinition(record, operand, value, tuple(products))
        return operand

    def captured(self, witness):
        item = self.produced.get(id(witness))
        return item if item is not None and item.record.definition is witness else None

    def for_context(self, context):
        result = []
        for var, witness in context.definitions.items():
            operand = self.resolve(witness)
            if operand is not None:
                if not var.same_as(operand.variable):
                    _reject("definition witness is attached to another variable")
                result.append(operand)
        registered = [operand.variable for operand in self._operands.values()]
        for var in registered:
            if var not in context.definitions:
                if var in context.vmap:
                    _reject("value projection is missing this occurrence's definition witness")
                continue
            if self.resolve(context.definitions[var]) is None:
                _reject("value projection does not match this occurrence's definition")
        return tuple(result)


class DefinitionInventory:
    """Original reference roles, alias parent links and unexamined metadata."""

    def __init__(self, root):
        from tilelang import tvm
        from tvm_ffi.container import Array, Map
        self.tvm, self.t = tvm, tvm.tirx
        self.array_type, self.map_type = Array, Map
        self.root = root
        self.nodes, self.uses = {}, {}
        self.incomplete = []
        self._scan(root)

    def _use(self, var, source, role, parent=None):
        self.uses.setdefault(var, []).append(DefinitionUse(var, source, role, parent))

    def _expr(self, expr, source, role, parent=None):
        """Classify value edges separately from address/control/metadata uses."""
        t = self.t
        if expr is None or isinstance(expr, (bool, int, float, str, t.IntImm, t.FloatImm, t.StringImm)):
            return
        if isinstance(expr, t.Var):
            self._use(expr, source, role, parent)
        elif isinstance(expr, t.BufferLoad):
            for index in expr.indices:
                self._expr(index, source, "address")
            self._expr(getattr(expr, "predicate", None), source, "predicate")
            self._metadata(expr.buffer, source)
        elif isinstance(expr, t.Call):
            pure = pure_value_call(_op_name(expr))
            for arg in expr.args:
                # A value expression's condition is evaluated data, not a
                # structural branch. Retain its parent/value use chain.
                child_role = role
                self._expr(arg, source, child_role if pure else "call", parent if pure else None)
            self._metadata(getattr(expr, "annotations", None), source)
        elif isinstance(expr, t.Select):
            self._expr(expr.condition, source, role, parent)
            self._expr(expr.true_value, source, role, parent)
            self._expr(expr.false_value, source, role, parent)
        elif isinstance(expr, t.Cast):
            self._expr(expr.value, source, role, parent)
        elif hasattr(expr, "a"):
            self._expr(expr.a, source, role, parent)
            if hasattr(expr, "b"):
                self._expr(expr.b, source, role, parent)
        else:
            # Preserve an unexamined reference; do not claim it has no uses.
            self.incomplete.append(source)

    def _metadata(self, value, source):
        t = self.t
        if value is None or isinstance(value, (bool, int, float, str)):
            return
        if isinstance(value, t.PrimExpr):
            self._expr(value, source, "metadata")
        elif isinstance(value, t.Buffer):
            self._metadata(tuple(value.shape) + tuple(value.strides) + (value.elem_offset,), source)
        elif isinstance(value, (tuple, list, self.array_type)):
            for item in value:
                self._metadata(item, source)
        elif isinstance(value, (dict, self.map_type)):
            for key, item in value.items():
                self._metadata(key, source)
                self._metadata(item, source)
        elif isinstance(value, self.tvm.ir.Range):
            self._metadata((value.min, value.extent), source)
        elif isinstance(value, t.IterVar):
            self._metadata(value.dom, source)
        elif isinstance(value, t.BufferRegion):
            self._metadata(value.buffer, source)
            self._metadata(value.region, source)
        else:
            self.incomplete.append(source)

    def _scan(self, node):
        source, stmt, kind = node.source, node.statement, node.kind
        if source in self.nodes:
            _reject("duplicate structural occurrence in definition-use inventory")
        self.nodes[source] = node
        fields = dict(node.attributes)
        if kind == "binding":
            self._expr(stmt.value, source, "parent", stmt.var)
        elif kind == "store":
            self._expr(stmt.value, source, "value")
            self._metadata(stmt.buffer, source)
            for index in stmt.indices:
                self._expr(index, source, "address")
            self._expr(getattr(stmt, "predicate", None), source, "predicate")
        elif kind == "evaluate":
            self._expr(stmt.value, source, "external")
        elif kind == "loop":
            for key in ("min", "extent", "annotations", "thread_binding"):
                self._metadata(fields.get(key), source)
        elif kind == "declaration":
            self._metadata(stmt.buffer, source)
        elif kind == "block":
            if fields.get("match_buffers"):
                self.incomplete.append(source)
            for key in ("alloc_buffers", "iter_vars", "reads", "writes", "annotations"):
                self._metadata(fields.get(key), source)
        elif kind in ("sequence",):
            pass
        elif kind in ("attribute", "assertion", "branch", "block_realize"):
            for key, value in fields.items():
                if key not in ("attr_key",):
                    self._metadata(value, source)
        else:
            self.incomplete.append(source)
        for _role, child in node.children:
            self._scan(child)

    def terminal_uses(self, variable, stack=()):
        """Original use roles through value aliases; no printed-name matching."""
        if variable in stack:
            _reject("cyclic lexical definition graph")
        return tuple(terminal for use in self.uses.get(variable, ())
                     for terminal in (self.terminal_uses(use.parent, stack + (variable,))
                                      if use.role == "parent" else (use,)))
