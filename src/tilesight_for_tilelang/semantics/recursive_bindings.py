"""Account for control/address definitions at their actual interpreted uses.

This consumes existing definition witnesses and vocabulary facts. It does not
bind values, interpret predicates, or materialize data-expression work.
"""
from dataclasses import dataclass

from .definitions import DefinitionInventory
from .dependencies.evaluation_scope import _expression_equal
from .dependencies.regions import _same
from .dependencies.domains import constant
from .dependencies.scalars import eligible
from .operations import _op_name, capture_effect_operands


@dataclass(frozen=True)
class BindingConsumption:
    binding_event: int
    use_source: object
    use_events: tuple
    basis: str
    effects: tuple = ()
    product_keys: tuple = ()
    value: object = None


def _contains(definition, target):
    if definition is None:
        return False
    return definition is target or any(_contains(p, target) for p in definition.parents)


def _mentions(value, context, witness):
    """Only inspect metadata references; never evaluate an annotation."""
    from tilelang import tvm
    if value is None or isinstance(value, (str, int, float, bool)):
        return False
    if isinstance(value, tvm.tirx.PrimExpr):
        return any(_contains(d, witness) for d in context.definition_refs(value))
    if hasattr(value, 'items'):
        return any(_mentions(k, context, witness) or _mentions(v, context, witness)
                   for k, v in value.items())
    if hasattr(value, '__iter__'):
        return any(_mentions(v, context, witness) for v in value)
    return True  # Opaque metadata cannot certify absence of an extra use.


def _structural_use(node, context, witness):
    if node.kind == 'branch':
        return _mentions(node.syntax.attribute('condition'), context, witness)
    if node.kind in ('selector', 'loop'):
        if (_mentions(node.syntax.attribute('annotations'), context, witness) or
                _mentions(node.syntax.attribute('thread_binding'), context, witness)):
            return False
        return any(_mentions(node.syntax.attribute(field), context, witness) for field in ('min', 'extent'))
    return False


def consume_bindings(nodes, structure, events, consumed_structures, values=None):
    """Every terminal use must have a real structural/address/effect consumer."""
    from tilelang import tvm
    t = tvm.tirx
    inventory = DefinitionInventory(structure)
    by_source = {}
    definitions = {}
    for node in nodes:
        by_source.setdefault(node.source, []).append(node)
        if node.kind == 'binding' and not node.domain.empty and node.binding_output is not None:
            output = node.binding_output
            definitions.setdefault(output.variable, []).append(output.definition)
    records, gaps = [], []
    for binding in nodes:
        if binding.kind != 'binding' or binding.domain.empty:
            continue
        output = binding.binding_output
        prefix = 'recursive_binding_not_consumed:' + binding.source.node_id
        if output is None or len(binding.event_ids) != 1:
            gaps.append(prefix)
            continue
        witness = output.definition
        materialized = values.captured(witness) if values is not None else None
        if materialized is not None and materialized.record.event_id != binding.event_ids[0]:
            gaps.append(prefix)
            continue
        raw_reads = []
        t.stmt_functor.post_order_visit(binding.syntax.statement.value,
            lambda expr: raw_reads.append(expr) if isinstance(expr, t.BufferLoad) else None)
        context = binding.domain.expression_context
        # Recurrence coordinates deliberately have no executable-definition
        # witness. Consume the recursive scalar state, not a fresh definition.
        if materialized is None and any(not eligible(load.buffer, context)
               or not _same(context.scalar_buffers.get(load.buffer.data), load.buffer)
               or load.buffer.data not in context.loads or load.buffer.data in context.unknown_loads
               or any(constant(index, binding.domain) != 0 for index in load.indices)
               or (getattr(load, 'predicate', None) is not None
                   and constant(load.predicate, binding.domain) != 1)
               for load in raw_reads):
            gaps.append(prefix)
            continue
        # An opaque enclosing declaration before this binding is not an
        # unexamined use of a value that does not yet exist. Scope this inventory
        # limitation to actual invocations where the binding can be referenced.
        incomplete = any(not by_source.get(site) or any(
            output.variable in n.domain.expression_context.vmap or any(
                _contains(d, witness) for d in n.domain.expression_context.definitions.values())
            for n in by_source[site] if not n.domain.empty) for site in inventory.incomplete)
        if incomplete:
            gaps.append(prefix)
            continue
        invalid = []
        tvm.tirx.stmt_functor.post_order_visit(witness.value, lambda expr:
            invalid.append(expr) if isinstance(expr, (t.BufferLoad, t.Call, t.FloatImm)) else None)
        if materialized is None and (invalid or not str(output.variable.dtype).startswith(('int', 'uint', 'bool'))):
            gaps.append(prefix)
            continue
        uses = (inventory.uses.get(output.variable, ()) if materialized is not None
                else inventory.terminal_uses(output.variable))
        staged = []
        if not uses:
            gaps.append(prefix)
            continue
        complete = True
        for use in uses:
            occurrences = by_source.get(use.source, ())
            matched = False
            for node in occurrences:
                if node.domain.empty:
                    continue
                context = node.domain.expression_context
                actual = context.definitions.get(use.variable)
                if not _contains(actual, witness):
                    # A different invocation may own this use, but an orphan
                    # witness must not be skipped by every binding occurrence.
                    if not any(_contains(actual, candidate)
                               for candidate in definitions.get(output.variable, ())):
                        complete = False
                    continue
                matched = True
                basis, effects, product_keys, value_name = '', (), (), None
                if node.interpretation_status == 'interpreted' and not node.gaps:
                    if materialized is not None and use.role in ('value', 'parent') and actual is witness:
                        links = [link for link in values.uses if link.definition is witness
                                 and link.producer_event == binding.event_ids[0]
                                 and link.consumer_event in node.event_ids]
                        checked = []
                        for link in links:
                            if link.value is None:
                                if materialized.value.scalar is not None:
                                    checked.append(link)
                                continue
                            if link.product_keys and all(
                                    eid in node.event_ids and 0 <= ordinal < len(node.products)
                                    and any(a.mode == 'read' and a.value == link.value
                                            and a.storage.storage_id == materialized.value.access.storage.storage_id
                                            for a in node.products[ordinal].accesses)
                                    for eid, ordinal in link.product_keys):
                                checked.append(link)
                            elif not link.product_keys and node.binding_output is not None:
                                alias = values.captured(node.binding_output.definition)
                                if alias is not None and alias.value is materialized.value:
                                    checked.append(link)
                        if len(checked) == 1:
                            basis = 'captured_data_value_use'
                            product_keys, value_name = checked[0].product_keys, checked[0].value
                    if (use.role in ('metadata', 'control', 'predicate') and
                            id(node) in consumed_structures and _structural_use(node, context, witness)):
                        basis = 'interpreted_execution_coordinate'
                    elif use.role == 'address':
                        addresses = []
                        def address(expr):
                            if isinstance(expr, (t.BufferLoad, t.BufferStore)):
                                addresses.extend((expr.buffer.data, index) for index in expr.indices)
                        t.stmt_functor.post_order_visit(node.syntax.statement, address)
                        relevant = [(data, index) for data, index in addresses
                                    if any(_contains(d, witness) for d in context.definition_refs(index))]
                        accesses = [a for product in node.products for a in product.accesses]
                        if relevant and all(any(_same(data, access.storage.data) and
                                any(_expression_equal(index, original) or
                                    _expression_equal(context.symbolic(index), normalized)
                                    for original, normalized in zip(access.index_expressions,
                                                                    access.normalized_expressions))
                                for access in accesses) for data, index in relevant):
                            basis = 'captured_access_coordinate'
                    if not basis and use.role in ('call', 'address') and node.kind == 'evaluate':
                        call = node.syntax.statement.value
                        if isinstance(call, t.Call):
                            args = [(i, arg) for i, arg in enumerate(call.args)
                                    if any(_contains(d, witness) for d in context.definition_refs(arg))]
                            targets = [(eid, ordinal) for eid in node.event_ids
                                for ordinal in events[eid].root_effect_indices
                                if events[eid].effects[ordinal].call == _op_name(call)]
                            if args and len(targets) == 1:
                                eid, ordinal = targets[0]
                                effect = events[eid].effects[ordinal]
                                captured = capture_effect_operands(call, context.fork())
                                if len(effect.operands) == len(call.args) and all(
                                        _expression_equal(captured[i], effect.operands[i])
                                        for i, arg in args):
                                    basis, effects = 'captured_effect_coordinate', ((eid, ordinal),)
                if not basis:
                    complete = False
                else:
                    staged.append(BindingConsumption(binding.event_ids[0], node.source,
                                                     node.event_ids, basis, effects, product_keys, value_name))
            # Entirely inactive source uses need no work, but must exist in the tree.
            if not matched:
                if occurrences and all(n.domain.empty for n in occurrences):
                    staged.append(BindingConsumption(binding.event_ids[0], use.source, (), 'inactive_use'))
                else:
                    complete = False
        if complete:
            records.extend(staged)
        else:
            gaps.append(prefix)
    return tuple(records), tuple(dict.fromkeys(gaps))
