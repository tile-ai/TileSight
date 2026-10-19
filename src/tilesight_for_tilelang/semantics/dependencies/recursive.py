"""Scoped domains and occurrence order; no writer/WS resolver or source flattening.

This is an internal pre-cutover seam. Leaf vocabulary is supplied by the caller;
the existing StatementNode tree remains the sole structural input.
"""

from dataclasses import replace

from ..context import ExpressionContext
from ..contracts import EffectiveDomain, ExecutionAxis, OccurrenceOrder, RecursiveNode
from .domains import (constant as _constant, domain_gaps, fork as _fork,
                      partition, resolve, restrict, with_range as _range)
from .participation import THREAD_TAGS, measure_domain
from .regions import _same


CTA_TAGS = ('blockIdx.x', 'blockIdx.y', 'blockIdx.z')
DEFERRED_BLOCK_KEYS = ('layout_map', 'barrier_init')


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
            order=path, gaps=('enclosing_structure_not_interpreted',),syntax=node)

    def physical_axis(node, current, variable, binding, start, extent):
        if not isinstance(binding, t.IterVar) or str(binding.thread_tag) not in THREAD_TAGS + CTA_TAGS:
            return None, ('physical_binding_not_interpreted',)
        if not _same(variable, binding.var):
            return None, ('physical_binding_variable_mismatch',)
        if start is None or extent is None or extent < 0:
            return None, ('physical_binding_range_not_interpreted',)
        if start != 0:
            return None, ('physical_axis_origin_not_interpreted',)
        if binding.dom is not None and (
                _constant(binding.dom.min,current) != start or
                _constant(binding.dom.extent,current) != extent):
            return None, ('physical_binding_domain_mismatch',)
        tag = str(binding.thread_tag)
        if any(a.physical_tag == tag for a in current.axes):
            return None, ('duplicate_physical_axis',)
        if any(_same(a.variable,variable) for a in current.axes):
            return None, ('duplicate_execution_axis',)
        execution = 'coherent_parameter' if tag in CTA_TAGS else 'thread'
        return ExecutionAxis(node.source,variable,start,extent,execution,tag), ()

    def launch_domain(current, axis):
        """Preserve a selected CTA without changing its declared coordinate axis."""
        begin,end = axis.start,axis.start+axis.extent
        bounds = current.expression_context.ranges.get(axis.variable)
        if bounds is not None:
            selected_begin = _constant(bounds.min,current)
            selected_count = _constant(bounds.extent,current)
            if selected_begin is None or selected_count is None or selected_count < 0:
                return None, ('cta_selection_range_not_interpreted',)
            begin,end = max(begin,selected_begin),min(end,selected_begin+selected_count)
        if axis.variable in current.expression_context.vmap:
            value = _constant(axis.variable,current)
            if value is None:
                return None, ('cta_selection_value_not_interpreted',)
            begin,end = max(begin,value),min(end,value+1)
        empty = end <= begin
        begin = max(axis.start,min(begin,axis.start+axis.extent))
        nested = _range(current,axis.variable,begin,0 if empty else end-begin)
        return replace(nested,axes=current.axes+(axis,)), ()

    def thread_body(node, current, path, axis):
        nested,gaps = (launch_domain(current,axis) if axis.physical_tag in CTA_TAGS
                       else (enter_axis(current,axis),()))
        if gaps:
            return None,gaps
        return ('body', visit(node.child('body'),nested,
            path + (OccurrenceOrder('parallel',node.source,axis.variable),))), ()

    def visit(node, current, path):
        children, products, gaps, measure = [], (), (), None
        kind = node.kind
        if kind == 'block_realize':
            if node.attribute('iter_values'):
                gaps = ('block_iterator_binding_not_interpreted',)
            else:
                predicate = _constant(node.attribute('predicate'),current)
                if predicate not in (0,1):
                    gaps = ('block_predicate_not_interpreted',)
                else:
                    nested = _fork(current,empty=current.empty or predicate==0)
                    children = [(role,visit(child,nested,path)) for role,child in node.children]
        elif kind == 'block':
            keys = tuple(str(key) for key in node.attribute('annotations'))
            if (node.attribute('iter_vars') or node.attribute('match_buffers') or
                    any(role=='init' for role,_ in node.children)):
                gaps = ('block_execution_binding_not_interpreted',)
            elif any(key not in DEFERRED_BLOCK_KEYS for key in keys):
                gaps = tuple('block_annotation_not_interpreted:'+key
                             for key in keys if key not in DEFERRED_BLOCK_KEYS)
            else:
                gaps = tuple('block_effect_deferred:'+key for key in keys)
                children = [(role,visit(child,_fork(current),path)) for role,child in node.children]
        elif kind == 'sequence':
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
            binding = node.attribute('thread_binding')
            if binding is not None or node.attribute('kind') == t.ForKind.THREAD_BINDING:
                axis,gaps = physical_axis(node,current,variable,binding,start,extent)
                if axis is not None:
                    body,gaps = thread_body(node,current,path,axis)
                    if body is not None:
                        children.append(body)
                execution = None  # Physical binding is authoritative, not the generic classifier.
            else:
                execution = classify_loop(node) if classify_loop else (
                    'parallel_element' if node.attribute('kind') == t.ForKind.PARALLEL else 'temporal')
            if execution is None:
                pass
            elif execution not in ('serial_element', 'parallel_element', 'temporal', 'thread'):
                gaps = ('loop_execution_class_uninterpreted',)
            elif start is None or extent is None or extent < 0:
                gaps = ('loop_domain_not_constant_in_slice1',)
            else:
                axis = ExecutionAxis(node.source, variable, start, extent, execution)
                nested = enter_axis(current, axis)
                order_kind = 'serial' if execution in ('serial_element', 'temporal') else 'parallel'
                children.append(('body', visit(node.child('body'), nested,
                    path + (OccurrenceOrder(order_kind, node.source, variable),))))
        elif kind == 'attribute' and node.attribute('attr_key') == 'thread_extent':
            binding = node.attribute('node')
            if isinstance(binding,t.IterVar):
                start = _constant(binding.dom.min,current) if binding.dom is not None else 0
                extent = _constant(node.attribute('value'),current)
                axis,gaps = physical_axis(node,current,binding.var,binding,start,extent)
                if axis is not None:
                    body,gaps = thread_body(node,current,path,axis)
                    if body is not None:
                        children.append(body)
            else:
                gaps = ('physical_binding_not_interpreted',)
        elif kind == 'attribute' and node.attribute('attr_key') in ('tl.assume','warp_specialize'):
            key = node.attribute('attr_key')
            condition = node.attribute('node') if key=='tl.assume' else node.attribute('value')
            if _constant(condition,current)==1:
                children = [(role,visit(child,_fork(current),path)) for role,child in node.children]
            else:
                gaps = ('attribute_condition_not_interpreted:'+key,)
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
                        RecursiveNode('identity', node.source, arm, order=order,syntax=node)))
        elif kind == 'binding':
            # Pure lexical binding only. Mutable private stores are leaf semantics.
            nested = bind(node, current)
            gaps = nested.gaps
            children = [(role, visit(child, nested, path)) for role, child in node.children]
        elif kind in ('store', 'evaluate'):
            # Empty domains preserve the node but never invoke executable work.
            measure = measure_domain(current)
            if not current.empty:
                products = tuple(leaf(node, _fork(current)))
        else:
            gaps = ('structure_not_interpreted:' + kind,)
        if gaps and not children and node.children:
            children = [(role, retained(child, current, path)) for role, child in node.children]
        # Unknown structure remains visible, but its descendants are not claimed
        # to execute under a guessed context. No flattening on this route.
        return RecursiveNode(kind, node.source, current, tuple(children), products, path,
                             tuple(dict.fromkeys(gaps + domain_gaps(current))),measure,node)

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
