"""The scoped-context owner; no operation, dependency or target callbacks."""

from dataclasses import dataclass, replace

from ..errors import Refusal
from .context import ExpressionContext
from .contracts import (BranchFact, ContextNode, ContextSnapshot, EffectiveDomain,
                        ExecutionAxis, LoopDomain, ScopedExpr, WSStructureGroup)
from .scoped_context import capture_expression, capture_loop_domain, snapshot_expressions
from .structure import P0_SCOPE_ATTRIBUTES, WS_SCOPE_ATTRIBUTE
from .dispatch import SWIZZLE_ATTRIBUTE
from .dependencies import scalars, recurrences
from .dependencies.domains import partition, with_range


@dataclass(frozen=True)
class _Frame:
    engine: object
    axes: tuple = ()
    predicates: tuple = ()
    empty: bool = False


def _effective(frame):
    # Legacy arithmetic/scalar helpers receive numeric QUERY axes only. The
    # canonical, possibly symbolic domains live exclusively in frame.axes.
    axes = tuple(ExecutionAxis(a.source, a.variable, a.numeric_minimum, a.numeric_extent,
                               a.execution, a.physical_tag) for a in frame.axes
                 if a.numeric_minimum is not None and a.numeric_extent is not None)
    return EffectiveDomain(frame.engine, axes=axes,
                           predicates=tuple(p.value for p in frame.predicates if p.value is not None),
                           empty=frame.empty)


def _snapshot(source, frame):
    return ContextSnapshot(source, snapshot_expressions(frame.engine), frame.axes,
                           frame.predicates, frame.empty)


def _allocations(tree):
    result = set()
    if tree.kind == 'block':
        result.update(b.data for b in tree.attribute('alloc_buffers'))
    if tree.kind == 'declaration' and type(tree.statement).__name__ == 'AllocBuffer':
        result.add(tree.attribute('buffer').data)
    for _, child in tree.children:
        result.update(_allocations(child))
    return result


def normalize_context(tree, context=None):
    """Return immutable context facts; B3 owns public-entry migration."""
    from tilelang import tvm
    t = tvm.tirx

    def capture(value, source, frame):
        return capture_expression(value, frame.engine, scope=source,
                                  protected_variables=tuple(a.variable for a in frame.axes))

    def affected(tree, frame):
        return scalars.effects(tree, frame.engine)

    def unknown(tree, frame, occurrence, reason):
        clean = _Frame(ExpressionContext({}))
        def retain(node, path):
            return ContextNode(node.kind, node.source, path, _snapshot(node.source, clean),
                tuple((role, retain(child, path + (index,)))
                      for index, (role, child) in enumerate(node.children)), syntax=node,
                diagnostics=('enclosing_structure_unknown',), status='unknown_context')
        result = ContextNode(tree.kind, tree.source, occurrence, _snapshot(tree.source, frame),
            tuple((role, retain(child, occurrence + (index,)))
                  for index, (role, child) in enumerate(tree.children)), syntax=tree,
            diagnostics=(reason,), status='unknown_context')
        local = _allocations(tree)
        outgoing = scalars.invalidate(frame.engine,
            (buffer for buffer in affected(tree, frame) if buffer.data not in local
             and buffer.data not in frame.engine.unknown_loads),
            'unknown_scope_scalar_effect')
        return result, outgoing

    def inactive(tree, frame, occurrence):
        return ContextNode(tree.kind, tree.source, occurrence, _snapshot(tree.source, frame),
            tuple((role, inactive(child, frame, occurrence + (index,)))
                  for index, (role, child) in enumerate(tree.children)),
            syntax=tree, status='inactive')

    def visit(tree, frame, occurrence):
        if frame.empty:
            return inactive(tree, frame, occurrence), frame.engine.fork()
        try:
            return handle(tree, frame, occurrence)
        except Refusal as error:
            return unknown(tree, frame, occurrence, 'context_unavailable:' + error.code + ':' + error.message)

    def handle(tree, frame, occurrence):
        kind = tree.kind
        snapshot = _snapshot(tree.source, frame)
        children, diagnostics = [], []
        loop = branch = binding = None
        outgoing = frame.engine.fork()

        def wrapped(nested, excluded=()):
            parsed = []
            state = nested.engine
            for index, (role, child) in enumerate(tree.children):
                node, state = visit(child, replace(nested, engine=state.fork()), occurrence + (index,))
                parsed.append((role, node))
            return parsed, scalars.export(frame.engine, state, excluded=excluded)

        if kind == 'sequence':
            state = frame.engine.fork()
            for index, (role, child) in enumerate(tree.children):
                node, end = visit(child, replace(frame, engine=state.fork()), occurrence + (index,))
                children.append((role, node))
                state = (end if child.kind == 'binding' and not child.children else
                         scalars.export(state, end))
            local = tuple(child.attribute('buffer').data for _, child in tree.children
                          if child.kind == 'declaration' and not child.children
                          and type(child.statement).__name__ == 'AllocBuffer')
            outgoing = scalars.export(frame.engine, state, excluded=local)
        elif kind == 'binding':
            variable, value = tree.attribute('var'), tree.attribute('value')
            state = frame.engine.fork()
            if str(variable.dtype) == 'handle':
                state.vmap[variable] = t.stmt_functor.substitute(value, state.vmap)
                state.definitions[variable] = None
                state = scalars.evaluation_exit(tree, state, (value,))
                diagnostics.append('pointer_binding_retained_for_escape_inventory')
            else:
                binding = capture(value, tree.source, frame)
                if binding.value is None:
                    state.vmap.pop(variable, None)
                    state.definitions.pop(variable, None)
                    state.unknown_values[variable] = ';'.join(binding.diagnostics)
                    state = scalars.evaluation_exit(tree, state, (value,))
                    diagnostics.extend(binding.diagnostics)
                else:
                    state.unknown_values.pop(variable, None)
                    state.bind_value(variable, binding.value, evaluation_scope=tree.source, provenance=value)
            if tree.children:
                children, outgoing = wrapped(replace(frame, engine=state))
            else:
                outgoing = state
        elif kind == 'loop' or kind == 'attribute' and tree.attribute('attr_key') == 'thread_extent':
            if kind == 'loop':
                loop = capture_loop_domain(tree, frame.engine,
                    protected_variables=tuple(a.variable for a in frame.axes))
            else:
                physical = tree.attribute('node')
                if not isinstance(physical, t.IterVar):
                    return unknown(tree, frame, occurrence, 'physical_binding_not_interpreted')
                tag = str(physical.thread_tag)
                minimum = capture(physical.dom.min if physical.dom is not None else 0, tree.source, frame)
                extent = capture(tree.attribute('value'), tree.source, frame)
                loop = LoopDomain(tree.source, physical.var, minimum, extent,
                    'coherent_parameter' if tag.startswith('blockIdx.') else 'thread', tag)
            operands = ((tree.attribute('min'), tree.attribute('extent')) if kind == 'loop'
                        else (tree.attribute('value'),))
            # Capture the header in its entry scope, then apply effects of its
            # actual evaluation even when the body is empty or unavailable.
            frame = replace(frame, engine=scalars.evaluation_exit(tree, frame.engine, operands))
            outgoing = frame.engine.fork()
            def stable_bound(bound):
                reads = []
                if not isinstance(bound.original, (int, bool)):
                    t.stmt_functor.post_order_visit(bound.original,
                        lambda part: reads.append(part.buffer.data) if isinstance(part, t.BufferLoad) else None)
                if any(key in frame.engine.unknown_loads for key in reads):
                    return replace(bound, value=None, status='unresolved',
                        diagnostics=bound.diagnostics + ('loop_header_scalar_effect_order_unavailable',))
                return bound
            # A bound may read a scalar escaped by the other bound. Do not
            # use a stale constant to prune the body or invent evaluation order.
            loop = replace(loop, minimum=stable_bound(loop.minimum), extent=stable_bound(loop.extent))
            diagnostics.extend(loop.minimum.diagnostics + loop.extent.diagnostics)
            start, count = loop.numeric_minimum, loop.numeric_extent
            if count is not None and count < 0:
                result, end = unknown(tree, frame, occurrence, 'negative_loop_extent_not_interpreted')
                return replace(result, loop=loop), end
            state = frame.engine.fork()
            # Query specialization is separate from canonical LoopDomain.
            selected = state.vmap.pop(loop.variable, None)
            selected_range = state.ranges.get(loop.variable)
            state.definitions.pop(loop.variable, None)
            if loop.physical_tag:
                valid_tags = ('threadIdx.x', 'threadIdx.y', 'threadIdx.z',
                              'blockIdx.x', 'blockIdx.y', 'blockIdx.z')
                if loop.physical_tag not in valid_tags or any(a.physical_tag == loop.physical_tag for a in frame.axes):
                    return unknown(tree, frame, occurrence, 'physical_binding_not_interpreted')
                if start != 0 or count is None or count < 0:
                    return unknown(tree, frame, occurrence, 'physical_binding_range_not_interpreted')
                physical = tree.attribute('thread_binding') if kind == 'loop' else tree.attribute('node')
                if not physical.var.same_as(loop.variable):
                    return unknown(tree, frame, occurrence, 'physical_binding_variable_mismatch')
                if physical.dom is not None:
                    lower = capture(physical.dom.min, tree.source, frame).integer_value
                    size = capture(physical.dom.extent, tree.source, frame).integer_value
                    if lower != start or size != count:
                        return unknown(tree, frame, occurrence, 'physical_binding_domain_mismatch')
            nested = replace(frame, engine=state, axes=frame.axes + (loop,), empty=count == 0)
            if start is not None and count is not None and count >= 0:
                query = with_range(_effective(nested), loop.variable, start, count)
                nested = replace(nested, engine=query.expression_context, empty=query.empty)
            if loop.physical_tag and selected_range is not None:
                constraint = t.And(loop.variable >= selected_range.min,
                    loop.variable < selected_range.min + selected_range.extent)
                split = partition(_effective(nested), constraint)
                if split.complete and len(split.domains) <= 1:
                    nested = replace(nested, engine=(split.domains[0].expression_context if split.domains else nested.engine),
                                     empty=nested.empty or not split.domains)
                nested = replace(nested, predicates=nested.predicates + (capture(constraint, tree.source, nested),))
            if loop.physical_tag and selected is not None:
                split = partition(_effective(nested), loop.variable == selected)
                if split.complete and len(split.domains) <= 1:
                    nested = replace(nested, engine=(split.domains[0].expression_context if split.domains else nested.engine),
                                     empty=nested.empty or not split.domains)
                else:
                    diagnostics.append('cta_selection_retained_symbolically')
                nested = replace(nested, predicates=nested.predicates +
                    (capture(loop.variable == selected, tree.source, nested),))
            nested.engine.temporal_vars.add(loop.variable)
            effects = affected(tree.child('body'), nested)
            proofs = ()
            if not loop.physical_tag and (count is None or count > 1):
                nested = replace(nested, engine=scalars.invalidate(nested.engine, effects,
                    'generic_iteration_entry_value_unavailable'))
                if count is not None and start is not None and not loop.physical_tag:
                    axis = ExecutionAxis(loop.source, loop.variable, start, count, loop.execution)
                    state, proofs = recurrences.prepare(tree, axis, _effective(frame), _effective(nested))
                    nested = replace(nested, engine=state)
            body, end = visit(tree.child('body'), nested, occurrence + (0,))
            children.append(('body', body))
            if not nested.empty:
                outgoing = scalars.export(frame.engine, end, leaving_variables=(loop.variable,))
                if count is None or start is None:
                    # Include the zero-trip alternative; never publish one body.
                    local = _allocations(tree.child('body'))
                    outgoing = scalars.invalidate(frame.engine,
                        (b for b in effects if b.data not in local), 'symbolic_loop_exit_value_unavailable')
                elif proofs:
                    outgoing, reasons = recurrences.finish(proofs, axis, _effective(nested), end, outgoing)
                    diagnostics.extend(reasons)
        elif kind == 'branch':
            condition = capture(tree.attribute('condition'), tree.source, frame)
            variables, runtime_values = [], []
            if condition.value is not None:
                def inspect(value):
                    if isinstance(value, t.Var):
                        variables.append(value)
                    elif isinstance(value, (t.BufferLoad, t.Call)):
                        runtime_values.append(value)
                t.stmt_functor.post_order_visit(condition.value, inspect)
            classification = ('unresolved' if condition.value is None or runtime_values else 'participant_partition'
                if any(v.same_as(a.variable) for v in variables for a in frame.axes if a.execution == 'thread') else 'uniform')
            branch = BranchFact(condition, classification)
            evaluated = replace(frame, engine=scalars.evaluation_exit(tree, frame.engine, (tree.attribute('condition'),)))
            ends = []
            for role in ('then', 'else'):
                child = next((child for key, child in tree.children if key == role), None)
                guard = (condition if role == 'then' else ScopedExpr(t.Not(condition.original),
                    None if condition.value is None else t.Not(condition.value), tree.source,
                    condition.definition_refs, condition.protected_variables,
                    'unresolved' if condition.value is None else 'symbolic', condition.diagnostics))
                split = partition(_effective(evaluated), guard.value) if guard.value is not None else None
                queries = (split.domains if split is not None and split.complete else ())
                arms = ([replace(evaluated, engine=q.expression_context, empty=q.empty) for q in queries]
                        if queries else [replace(evaluated, engine=evaluated.engine.fork(),
                            empty=split is not None and split.complete)])
                for arm in arms:
                    arm = replace(arm, predicates=arm.predicates + (guard,))
                    path = occurrence + (len(children),)
                    if child is None:
                        parsed = ContextNode('identity', tree.source, path, _snapshot(tree.source, arm),
                                             status='inactive' if arm.empty else 'interpreted')
                        end = arm.engine
                    else:
                        parsed, end = visit(child, arm, path)
                    children.append((role, parsed))
                    if not arm.empty:
                        ends.append(end)
            outgoing = scalars.merge(frame.engine, ends)
            diagnostics.extend(condition.diagnostics)
        elif kind == 'block_realize':
            if tree.attribute('iter_values'):
                return unknown(tree, frame, occurrence, 'block_iterator_binding_not_interpreted')
            predicate = capture(tree.attribute('predicate'), tree.source, frame)
            frame = replace(frame, engine=scalars.evaluation_exit(
                tree, frame.engine, (tree.attribute('predicate'),)))
            nested = replace(frame, empty=predicate.integer_value == 0,
                             predicates=frame.predicates + (predicate,))
            children, outgoing = wrapped(nested)
            if predicate.integer_value is None:
                outgoing = scalars.merge(frame.engine, (frame.engine, outgoing))
            diagnostics.extend(predicate.diagnostics)
        elif kind == 'block':
            if tree.attribute('iter_vars') or tree.attribute('match_buffers') or any(role == 'init' for role, _ in tree.children):
                return unknown(tree, frame, occurrence, 'block_execution_binding_not_interpreted')
            if any(str(key) not in ('layout_map', 'barrier_init') for key in tree.attribute('annotations')):
                return unknown(tree, frame, occurrence, 'block_annotation_not_interpreted')
            children, outgoing = wrapped(frame, tuple(b.data for b in tree.attribute('alloc_buffers')))
        elif kind == 'declaration':
            if tree.children:
                children, outgoing = wrapped(frame, (tree.attribute('buffer').data,))
        elif kind == 'attribute':
            key = tree.attribute('attr_key')
            if key not in (*P0_SCOPE_ATTRIBUTES, WS_SCOPE_ATTRIBUTE, SWIZZLE_ATTRIBUTE, 'tl.assume', 'warp_specialize'):
                return unknown(tree, frame, occurrence, 'attribute_not_interpreted:' + key)
            children, outgoing = wrapped(frame)
            if key == 'async_scope':
                effects = affected(tree, frame)
                outgoing = scalars.invalidate(outgoing, (b for b in effects
                    if b.data in outgoing.scalar_buffers and b.data not in outgoing.unknown_loads),
                    'async_scope_completion_value_deferred')
        elif kind == 'store':
            outgoing, reasons = scalars.store_exit(tree, _effective(frame))
            diagnostics.extend(reasons)
        elif kind == 'evaluate':
            outgoing = scalars.evaluation_exit(tree, frame.engine, (tree.attribute('value'),))
        else:
            return unknown(tree, frame, occurrence, 'structure_not_interpreted:' + kind)
        return ContextNode(kind, tree.source, occurrence, snapshot, tuple(children), tree,
                           loop, branch, binding, tuple(diagnostics)), outgoing

    return visit(tree, _Frame((context or ExpressionContext({})).fork()), ())[0]


def classify_ws_structure(root):
    """Group marked role partitions; do not infer actor order from tree order."""
    groups = []
    def walk(node):
        if node.syntax is not None and node.kind == 'attribute' and node.syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE:
            parts, common = [], []
            def collect(child, in_role=False):
                if child is not node and child.kind == 'attribute' and child.syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE:
                    walk(child)
                    return
                partitioned = child.branch is not None and child.branch.classification == 'participant_partition'
                if partitioned:
                    parts.append(child)
                if not child.children and not in_role and not partitioned:
                    common.append(child)
                for _, nested in child.children:
                    collect(nested, in_role or partitioned)
            collect(node)
            groups.append(WSStructureGroup(node.source, node.occurrence, tuple(parts), tuple(common)))
        else:
            for _, child in node.children:
                walk(child)
    walk(root)
    return tuple(groups)
