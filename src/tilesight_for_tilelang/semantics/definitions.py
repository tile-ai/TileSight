"""Whole-tree ownership proof for deferred lexical value definitions.

This is an admission proof over the existing statement tree and contexts, not
another expression evaluator. It neither rewrites TIR nor emits a Program.
Unproved groups remain outside the materialization contract.
"""

from .accesses import full_element_coverage
from .contracts import DefinitionOperand, DefinitionOwnershipPlan, DefinitionUse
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

    def __init__(self, plan=None):
        from tilelang import tvm
        self._operands = {}
        self.produced = {}
        self.uses = []
        for record in (() if plan is None else plan.definitions):
            var, raw = record.statement.var, record.statement.value
            if self.resolve(record.definition) is not None or record.context.definitions.get(var) is not record.definition:
                _reject("projection requires distinct definition identity witnesses")
            parent = self.resolve(record.context.definitions.get(raw)) if isinstance(raw, tvm.tirx.Var) else None
            if parent is not None:
                if record.context.definitions.get(raw) is not parent.definition or str(raw.dtype) != str(var.dtype):
                    _reject("original alias has no matching parent definition")
                symbol = parent.symbol
            else:
                # Fresh identity, not a lookup in source names or parameter maps.
                symbol = tvm.tirx.Var("definition_value", var.dtype)
            self._operands[id(record.definition)] = DefinitionOperand(var, record.definition, symbol)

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
    """Original identities, all ultimate uses and conservative write/effect order."""

    def __init__(self, root):
        from tilelang import tvm
        from tvm_ffi.container import Array, Map
        self.tvm, self.t = tvm, tvm.tirx
        self.array_type, self.map_type = Array, Map
        self.root = root
        self.nodes, self.ancestors, self.order = {}, {}, {}
        self.bindings, self.uses, self.allocations = {}, {}, {}
        self.hazards, self.incomplete = [], []
        self._scan(root, ())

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
            if not pure:
                # Includes tile calls: this gate does not infer which operand
                # is a global write, nor reason about outstanding async work.
                self.hazards.append(source)
            for index, arg in enumerate(expr.args):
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
            # No partial visitor may certify complete ownership.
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

    def _scan(self, node, ancestors):
        source, stmt, kind = node.source, node.statement, node.kind
        if source in self.nodes:
            _reject("duplicate structural occurrence in ownership inventory")
        self.order[source] = len(self.order)
        self.nodes[source], self.ancestors[source] = node, ancestors
        fields = dict(node.attributes)
        if kind == "binding":
            self.bindings.setdefault(stmt.var, []).append(source)
            self._expr(stmt.value, source, "parent", stmt.var)
        elif kind == "store":
            self._expr(stmt.value, source, "value")
            self._metadata(stmt.buffer, source)
            for index in stmt.indices:
                self._expr(index, source, "address")
            self._expr(getattr(stmt, "predicate", None), source, "predicate")
            if str(stmt.buffer.scope()) == "global":
                self.hazards.append(source)
        elif kind == "evaluate":
            self._expr(stmt.value, source, "external")
        elif kind == "loop":
            for key in ("min", "extent", "annotations", "thread_binding"):
                self._metadata(fields.get(key), source)
        elif kind == "declaration":
            if type(stmt).__name__ == "AllocBuffer":
                self.allocations.setdefault(stmt.buffer.data, []).append(source)
            self._metadata(stmt.buffer, source)
        elif kind == "block":
            for buffer in fields.get("alloc_buffers", ()):
                self.allocations.setdefault(buffer.data, []).append(source)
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
            self._scan(child, ancestors + (source,))

    def _ultimate(self, variable, stack=()):
        if variable in stack:
            _reject("cyclic lexical definition graph")
        result = set()
        for use in self.uses.get(variable, ()):
            if use.role == "parent":
                result.update(self._ultimate(use.parent, stack + (variable,)))
            elif use.role == "value":
                result.add(use.source)
            else:
                # Count every external use as a distinct terminal; it cannot
                # disappear merely because two value consumers were seen first.
                result.add(use.source)
        return result

    def candidates(self, group):
        """Definition component feeding at least two actual value-store uses.

        Address/control/metadata references are still checked by ownership,
        but they do not create duplicated tile value work by themselves.
        """
        inside = {source for source in self.nodes if source == group or group in self.ancestors[source]}
        selected = {var for var, sites in self.bindings.items()
                    if any(site in inside for site in sites) and len({use.source for use in self.terminal_uses(var)
                        if use.role == "value" and self.nodes[use.source].kind == "store"}) > 1}
        # Include ancestors and derived children so materialized parents cannot
        # be re-expanded through an otherwise single-consumer child definition.
        changed = True
        while changed:
            changed = False
            for var, uses in self.uses.items():
                for use in uses:
                    if use.role == "parent" and (var in selected or use.parent in selected):
                        for relative in (var, use.parent):
                            if relative in self.bindings and relative not in selected:
                                selected.add(relative)
                                changed = True
        return tuple(sorted(selected, key=lambda var: self.order[self.bindings[var][0]]))

    def terminal_uses(self, variable, stack=()):
        """Original use roles through value aliases; no printed-name matching."""
        if variable in stack:
            _reject("cyclic lexical definition graph")
        return tuple(terminal for use in self.uses.get(variable, ())
                     for terminal in (self.terminal_uses(use.parent, stack + (variable,))
                                      if use.role == "parent" else (use,)))

    def pure_address_binding(self, variable):
        uses = self.terminal_uses(variable)
        if not uses or any(use.role not in ("address", "metadata") for use in uses):
            return False
        return self.memory_free_binding(variable)

    def memory_free_binding(self, variable):
        """Original transitive definitions, before known-content substitution."""
        visited, invalid = set(), []
        def definition(var):
            if var in visited:
                return
            visited.add(var)
            sites = self.bindings.get(var, ())
            if not sites:
                return
            if len(sites) != 1:
                invalid.append(True)
                return
            children = []
            def visit(node):
                if isinstance(node, self.t.BufferLoad) or isinstance(node, self.t.Call) and not pure_value_call(_op_name(node)):
                    invalid.append(True)
                if isinstance(node, self.t.Var):
                    children.append(node)
            self.t.stmt_functor.post_order_visit(self.nodes[sites[0]].statement.value, visit)
            for child in children:
                definition(child)
        definition(variable)
        return not invalid

    def prove(self, group, definitions, stores):
        """Certify one exact same-domain group, or refuse without changing work.

        Callers provide deferred records from the existing visitor. None means
        no shared lexical binding, not proof that the existing group is valid.
        """
        selected = self.candidates(group)
        if not selected:
            return None
        if self.incomplete:
            _reject("whole-function definition/use inventory is incomplete")
        records = {d.statement.var: d for d in definitions}
        if len(records) != len(definitions):
            _reject("duplicate deferred lexical definition")
        store_map = {s.source: s for s in stores}
        if len(store_map) != len(stores):
            _reject("duplicate deferred element store")
        for var in selected:
            if len(self.bindings[var]) != 1 or var not in records:
                _reject("definition has no unique owner in this element group")
            record = records[var]
            if record.source != self.bindings[var][0] or not record.statement.same_as(self.nodes[record.source].statement):
                _reject("deferred definition does not match original occurrence")
            if record.definition is None or record.context.definitions.get(var) is not record.definition:
                _reject("missing definition-time identity witness")
            for use in self.uses.get(var, ()):
                if use.role == "parent" and use.parent in selected:
                    owner = records[use.parent]
                elif use.role == "value" and use.source in store_map:
                    owner = store_map[use.source]
                else:
                    _reject("definition has external or non-value consumers")
                if self.order[record.source] >= self.order[use.source]:
                    _reject("definition does not precede all consumers")
                if owner.context.definitions.get(var) is not record.definition:
                    _reject("consumer does not reference the same lexical definition")
                self._same_lanes(record, owner)

        if not stores:
            _reject("definition group has no element consumers")
        first = records[selected[0]]
        # First gate excludes enclosing temporal repetition. A later global
        # write in such a loop can precede this group's next dynamic execution.
        for source in self.ancestors[group]:
            node = self.nodes[source]
            if node.kind == "branch":
                _reject("conditional definition groups are not materialized")
            if node.kind == "loop" and node.statement.kind != self.t.ForKind.THREAD_BINDING:
                if first.context.const(node.statement.extent, "enclosing definition loop") != 1:
                    _reject("definition group has an enclosing repeated execution scope")
        end = max((s.source for s in stores), key=self.order.__getitem__)
        if any(self.order[source] <= self.order[end] for source in self.hazards):
            _reject("possible global write or opaque effect precedes the last definition consumer")
        group_nodes = [node for source, node in self.nodes.items()
                       if source == group or group in self.ancestors[source]]
        if any(node.kind not in ("loop", "sequence", "binding", "store") for node in group_nodes):
            _reject("definition group contains conditional or non-element structure")
        if {node.source for node in group_nodes if node.kind == "store"} != set(store_map):
            _reject("deferred group omitted source stores")
        if {node.source for node in group_nodes if node.kind == "binding"} != {d.source for d in definitions}:
            _reject("deferred group omitted source bindings")
        written_data = {s.statement.buffer.data for s in stores}
        for record in definitions:
            if not record.statement.same_as(self.nodes[record.source].statement):
                _reject("deferred binding does not match its original occurrence")
            self._global_reads_only(record.statement.value, record.context, written_data)
            if record.statement.var in selected:
                self._same_lanes(first, record)
        destinations = set()
        for store in stores:
            self._same_lanes(first, store)
            node = self.nodes[store.source]
            if not store.statement.same_as(node.statement):
                _reject("deferred store does not match its original occurrence")
            if store.predicate is not None or store.guards or getattr(store.statement, "predicate", None) is not None:
                _reject("predicated definition groups require a separate domain proof")
            buffer = store.statement.buffer
            if str(buffer.scope()) not in ("shared", "shared.dyn", "local", "local.fragment"):
                _reject("definition group writes outside shared/private storage")
            allocation = self.allocations.get(buffer.data, ())
            if len(allocation) != 1 or self.order[allocation[0]] >= self.order[group]:
                _reject("destination does not have one preceding allocation")
            alloc_source = allocation[0]
            alloc_parent = self.ancestors[alloc_source][-1] if self.ancestors[alloc_source] else None
            if alloc_source not in self.ancestors[group] and alloc_parent not in self.ancestors[group]:
                _reject("destination allocation does not dominate the element group")
            if buffer.data in destinations:
                _reject("definition group has overlapping destination storage")
            destinations.add(buffer.data)
            if not self.tvm.ir.structural_equal(store.value, store.statement.value):
                _reject("deferred store value differs from its original expression")
            self._global_reads_only(store.value, store.context, written_data)
            shape = tuple(store.context.const(dim, "definition destination shape") for dim in buffer.shape)
            if tuple(buffer.strides) or store.context.const(buffer.elem_offset, "definition offset") != 0:
                _reject("definition destination requires a layout/alias proof")
            indices = tuple(store.context.subst(index) for index in store.statement.indices)
            lanes, env, indices = self._physical_lanes(first, store.context, indices)
            if not full_element_coverage(indices, shape, lanes, env):
                _reject("definition group requires injective full destination writes")
        return DefinitionOwnershipPlan(group, tuple(records[var] for var in selected),
                                       tuple(s.source for s in stores), end)

    def _same_lanes(self, definition, other):
        a, b = tuple(definition.lanes), tuple(other.lanes)
        if len(a) != len(b) or any(not x.same_as(y) or nx != ny or kx != ky
                                  for (x, nx, kx), (y, ny, ky) in zip(a, b)):
            _reject("definition and consumer have different original lane identities")
        for var, _n, _kind in a:
            ar, br = definition.context.ranges.get(var), other.context.ranges.get(var)
            if ar is None or br is None or not self.tvm.ir.structural_equal(ar, br):
                _reject("definition and consumer have different lane ranges")
        if definition.scope != other.scope:
            _reject("definition and consumer have different execution scopes")
        domain = definition.participation
        if domain is None or domain.predicates or domain.thread_selection is not None:
            _reject("selected or predicated definition threads are unsupported")
        if hasattr(other, "participation"):
            od = other.participation
            if od is None:
                _reject("consumer has no execution domain witness")
            same_binding = (domain.physical_binding is None and od.physical_binding is None) or (
                domain.physical_binding is not None and od.physical_binding is not None
                and domain.physical_binding.same_as(od.physical_binding))
            if not same_binding or domain.physical_threads != od.physical_threads or od.predicates or od.thread_selection is not None:
                _reject("definition and consumer have different physical thread domains")

    def _physical_lanes(self, definition, context, indices):
        lanes, env = list(definition.lanes), context.fork()
        domain = definition.participation
        if not any(kind == "parallel" for _v, _n, kind in lanes) and domain.physical_binding is not None:
            if domain.physical_threads is None or domain.physical_threads[0] != 0:
                _reject("definition needs a full physical thread domain")
            var = domain.physical_binding
            count = domain.physical_threads[1]
            env.bind_range(var, self.tvm.ir.Range.from_min_extent(0, count))
            lanes.insert(0, (var, count, "thread"))
        return lanes, env, indices

    def _global_reads_only(self, value, env, written_data):
        # Existing substitution preserves definition-time facts; no second
        # evaluator or interpretation of printed TIR/CUDA is introduced.
        resolved = env.subst(value, preserve_evaluation=True)
        invalid = []
        def visit(expr):
            if isinstance(expr, self.t.BufferLoad):
                if str(expr.buffer.scope()) != "global":
                    invalid.append("on-chip read version is unavailable")
                if expr.buffer.data in written_data:
                    invalid.append("group read aliases a destination allocation")
                predicate = getattr(expr, "predicate", None)
                if predicate is not None and not (isinstance(predicate, self.t.IntImm) and bool(predicate)):
                    invalid.append("predicated read needs a separate evaluation-domain proof")
            if isinstance(expr, self.t.Select) or (isinstance(expr, self.t.Call) and _op_name(expr) == "tirx.if_then_else"):
                invalid.append("conditional value requires separate evaluation ownership")
            if isinstance(expr, self.t.Call) and not pure_value_call(_op_name(expr)):
                invalid.append("definition contains a nonlocal effect")
        self.t.stmt_functor.post_order_visit(value, visit)
        self.t.stmt_functor.post_order_visit(resolved, visit)
        if invalid:
            _reject(invalid[0])
