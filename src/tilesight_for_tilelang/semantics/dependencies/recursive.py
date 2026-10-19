"""Scoped domains and occurrence order; no writer/WS resolver or source flattening.

This is an internal pre-cutover seam. Leaf vocabulary is supplied by the caller;
the existing StatementNode tree remains the sole structural input.
"""

from dataclasses import replace

from ..context import ExpressionContext
from ..contracts import EffectiveDomain, ExecutionAxis, OccurrenceOrder, RecursiveNode
from .domains import (constant as _constant, domain_gaps, fork as _fork,
                      partition, resolve, restrict, with_range as _range)


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def root_domain(context=None):
    return EffectiveDomain((context or ExpressionContext({})).fork())


def enter_axis(domain, axis):
    return replace(_range(domain, axis.variable, axis.start, axis.extent),
                   axes=domain.axes + (axis,))


def interpret(tree, leaf, *, domain=None, classify_loop=None):
    """Visit one symbolic body per loop; leaf(node, effective_domain) -> products.

    ``leaf`` receives a private snapshot and the original source occurrence.
    It must not mutate that context or interpret child structure again. Serial
    loops need explicit classification; a raw serial For is otherwise temporal.
    """
    tvm, t = _tir()
    initial = domain or root_domain()

    def bind(node, current):
        nested = _fork(current)
        value = node.attribute('value')
        bound, reason = resolve(value, current)
        if reason:
            return replace(nested, gaps=nested.gaps + ('lexical_value_not_interpreted:' + reason,))
        nested.expression_context.bind_value(node.attribute('var'), bound)
        return nested

    def retained(node, current, path):
        return RecursiveNode(node.kind, node.source, current,
            tuple((role, retained(child, current, path)) for role, child in node.children),
            order=path, gaps=('enclosing_structure_not_interpreted',))

    def visit(node, current, path):
        children, products, gaps = [], (), ()
        kind = node.kind
        if kind == 'sequence':
            sequence_context = _fork(current)
            for position, (role, child) in enumerate(node.children):
                child_path = path + (OccurrenceOrder('sequence', node.source, position),)
                children.append((role, visit(child, _fork(sequence_context), child_path)))
                if child.kind == 'binding' and not child.children:
                    sequence_context = bind(child, sequence_context)
        elif kind == 'loop':
            variable = node.attribute('loop_var')
            start = _constant(node.attribute('min'), current)
            extent = _constant(node.attribute('extent'), current)
            execution = classify_loop(node) if classify_loop else (
                'parallel_element' if node.attribute('kind') == t.ForKind.PARALLEL else 'temporal')
            if execution not in ('serial_element', 'parallel_element', 'temporal', 'thread'):
                gaps = ('loop_execution_class_uninterpreted',)
            elif start is None or extent is None or extent < 0:
                gaps = ('loop_domain_not_constant_in_slice1',)
            else:
                axis = ExecutionAxis(node.source, variable, start, extent, execution)
                nested = enter_axis(current, axis)
                order_kind = 'serial' if execution in ('serial_element', 'temporal') else 'parallel'
                children.append(('body', visit(node.child('body'), nested,
                    path + (OccurrenceOrder(order_kind, node.source, variable),))))
        elif kind == 'branch':
            condition = node.attribute('condition')
            for role, predicate in (('then', condition), ('else', t.Not(condition))):
                split = partition(current, predicate)
                arms = (split.domains or (_fork(current, empty=True),)
                        if split.complete else split.unresolved)
                child = next((child for name, child in node.children if name == role), None)
                order = path + (OccurrenceOrder('choice', node.source, role),)
                for arm in arms:
                    children.append((role, visit(child, arm, order) if child is not None else
                        RecursiveNode('identity', node.source, arm, order=order)))
        elif kind == 'binding':
            # Pure lexical binding only. Mutable private stores are leaf semantics.
            nested = bind(node, current)
            gaps = nested.gaps
            children = [(role, visit(child, nested, path)) for role, child in node.children]
        elif kind in ('store', 'evaluate'):
            # Empty domains preserve the node but never invoke executable work.
            if not current.empty:
                products = tuple(leaf(node, _fork(current)))
        else:
            gaps = ('structure_not_interpreted:' + kind,)
        if gaps and not children and node.children:
            children = [(role, retained(child, current, path)) for role, child in node.children]
        # Unknown structure remains visible, but its descendants are not claimed
        # to execute under a guessed context. No flattening on this route.
        return RecursiveNode(kind, node.source, current, tuple(children), products, path,
                             tuple(dict.fromkeys(gaps + domain_gaps(current))))

    return visit(tree, initial, ())


def leaves(node):
    if node.products:
        yield node
    for _, child in node.children:
        yield from leaves(child)


def precedes(left, right, left_coordinates, right_coordinates):
    """Symbolic issue order only; None means scopes cannot be compared here.

    Coordinate maps are by opaque bound Var. Parallel coordinates must match
    at every enclosing level before ordering is inherited. No thread simulation.
    """
    _, t = _tir()
    ctx = left.domain.expression_context
    # Parallel membership qualifies *all* issue order, even order contributed
    # by an enclosing serial axis or an earlier sequence position.
    la = {step.scope: step.value for step in left.order if step.kind == 'parallel'}
    ra = {step.scope: step.value for step in right.order if step.kind == 'parallel'}
    if la.keys() != ra.keys():
        return None
    participants = t.const(True, 'bool')
    for scope, var in la.items():
        other = ra[scope]
        if var not in left_coordinates or other not in right_coordinates:
            return None
        x, y = left_coordinates[var], right_coordinates[other]
        if type(x) is int: x = t.IntImm(var.dtype, x)
        if type(y) is int: y = t.IntImm(other.dtype, y)
        participants = t.And(participants, t.EQ(x, y))
    def finish(before):
        return ctx.analyzer.simplify(t.And(participants, before))
    prefix, before = t.const(True, 'bool'), t.const(False, 'bool')
    for a, b in zip(left.order, right.order):
        if a.kind != b.kind or a.scope != b.scope:
            return None
        if a.kind in ('serial', 'parallel'):
            if a.value not in left_coordinates or b.value not in right_coordinates:
                return None
            x, y = left_coordinates[a.value], right_coordinates[b.value]
            if type(x) is int: x = t.IntImm(a.value.dtype, x)
            if type(y) is int: y = t.IntImm(b.value.dtype, y)
            if a.kind == 'serial':
                before = t.Or(before, t.And(prefix, x < y))
            prefix = t.And(prefix, t.EQ(x, y))
        elif a.kind == 'sequence':
            if a.value != b.value:
                return finish(t.Or(before, prefix) if a.value < b.value else before)
        elif a.value != b.value:  # mutually conditional arms, not lexical order
            return finish(before)
    return finish(before) if len(left.order) == len(right.order) else None
