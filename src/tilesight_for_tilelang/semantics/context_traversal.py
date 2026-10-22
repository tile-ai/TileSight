"""Structural domains and occurrences; values belong to the query session.

No assignment evaluation or mutable scalar-state export/merge occurs here.
Definitions, effects and scope exits belong to the shared immutable inventory.
"""

from dataclasses import dataclass, replace

from ..errors import Refusal
from .context import ExpressionContext
from .contracts import (BranchFact, ContextNode, ContextSnapshot, EffectiveDomain,
                        ExecutionAxis, LoopDomain, ScopedExpr, WSStructureGroup)
from .scoped_context import capture_expression, snapshot_expressions, classify_branch_expression
from .structure import WS_SCOPE_ATTRIBUTE
from .scope_support import scope_issue
from .dependencies.domains import partition, with_range
from .structure_queries import StructureQuerySession


@dataclass(frozen=True)
class _Frame:
    engine: object
    axes: tuple = ()
    predicates: tuple = ()
    empty: bool = False


def _effective(frame):
    axes = tuple(ExecutionAxis(a.source, a.variable, a.numeric_minimum, a.numeric_extent,
                               a.execution, a.physical_tag) for a in frame.axes
                 if a.numeric_minimum is not None and a.numeric_extent is not None)
    return EffectiveDomain(frame.engine, axes=axes,
        predicates=tuple(p.value for p in frame.predicates if p.value is not None), empty=frame.empty)


def _snapshot(source, frame):
    return ContextSnapshot(source, snapshot_expressions(frame.engine), frame.axes,
                           frame.predicates, frame.empty)


def normalize_context(tree, context=None, *, queries=None):
    """Build contextual structure without a mutable scalar-state interpreter."""
    from tilelang import tvm
    t = tvm.tirx
    session = queries if queries is not None else StructureQuerySession(tree)

    def capture(node, operand, frame, occurrence):
        return session.capture(node.source, operand, frame.engine, occurrence=occurrence,
                               protected_coordinates=tuple(a.variable for a in frame.axes))

    def selection_predicate(value, source, frame):
        # Derived caller-selection constraint, not a second source value query.
        return capture_expression(value, frame.engine, scope=source,
                                  protected_variables=tuple(a.variable for a in frame.axes))

    def unknown(node, frame, occurrence, reason):
        clean = _Frame(ExpressionContext({}))
        def retain(child, path):
            return ContextNode(child.kind, child.source, path, _snapshot(child.source, clean),
                tuple((role, retain(nested, path + (index,)))
                      for index, (role, nested) in enumerate(child.children)), syntax=child,
                diagnostics=('enclosing_structure_unknown',), status='unknown_context')
        return ContextNode(node.kind, node.source, occurrence, _snapshot(node.source, frame),
            tuple((role, retain(child, occurrence + (index,)))
                  for index, (role, child) in enumerate(node.children)), syntax=node,
            diagnostics=(reason,), status='unknown_context')

    def inactive(node, frame, occurrence):
        return ContextNode(node.kind, node.source, occurrence, _snapshot(node.source, frame),
            tuple((role, inactive(child, frame, occurrence + (index,)))
                  for index, (role, child) in enumerate(node.children)), syntax=node, status='inactive')

    def visit(node, frame, occurrence):
        if frame.empty:
            return inactive(node, frame, occurrence)
        try:
            return handle(node, frame, occurrence)
        except Refusal as error:
            return unknown(node, frame, occurrence, 'context_unavailable:' + error.code + ':' + error.message)

    def handle(node, frame, occurrence):
        kind = node.kind
        issue = scope_issue(node)
        if issue:
            return unknown(node, frame, occurrence, issue)
        children, diagnostics = [], []
        loop = branch = binding = None

        def wrapped(nested):
            return [(role, visit(child, replace(nested, engine=nested.engine.fork()), occurrence + (index,)))
                    for index, (role, child) in enumerate(node.children)]

        if kind == 'binding':
            binding = ScopedExpr(node.attribute('value'), None, node.source,
                protected_variables=tuple(a.variable for a in frame.axes), status='retained')
            children = wrapped(frame)
        elif kind == 'loop' or kind == 'attribute' and node.attribute('attr_key') == 'thread_extent':
            physical = node.attribute('thread_binding') if kind == 'loop' else node.attribute('node')
            if kind != 'loop' and not isinstance(physical, t.IterVar):
                return unknown(node, frame, occurrence, 'physical_binding_not_interpreted')
            tag = str(physical.thread_tag) if physical is not None else None
            variable = node.attribute('loop_var') if kind == 'loop' else physical.var
            minimum = capture(node, 'minimum', frame, occurrence)
            extent = capture(node, 'extent', frame, occurrence)
            execution = ('coherent_parameter' if tag and tag.startswith('blockIdx.') else
                         'thread' if tag else
                         'parallel_element' if node.attribute('kind') == t.ForKind.PARALLEL else 'temporal')
            loop = LoopDomain(node.source, variable, minimum, extent, execution, tag)
            diagnostics.extend(minimum.diagnostics + extent.diagnostics)
            start, count = loop.numeric_minimum, loop.numeric_extent
            if count is not None and count < 0:
                return replace(unknown(node, frame, occurrence, 'negative_loop_extent_not_interpreted'), loop=loop)
            state = frame.engine.fork()
            selected_value = state.vmap.pop(variable, None)
            selected_range = state.ranges.get(variable)
            state.definitions.pop(variable, None)
            if tag:
                valid = ('threadIdx.x', 'threadIdx.y', 'threadIdx.z',
                         'blockIdx.x', 'blockIdx.y', 'blockIdx.z')
                if tag not in valid or any(a.physical_tag == tag for a in frame.axes):
                    return unknown(node, frame, occurrence, 'physical_binding_not_interpreted')
                if start != 0 or count is None or count < 0:
                    return unknown(node, frame, occurrence, 'physical_binding_range_not_interpreted')
                if not physical.var.same_as(variable):
                    return unknown(node, frame, occurrence, 'physical_binding_variable_mismatch')
                if physical.dom is not None:
                    lower = capture(node, 'binding_minimum', frame, occurrence)
                    size = capture(node, 'binding_extent', frame, occurrence)
                    if lower.integer_value != start or size.integer_value != count:
                        return unknown(node, frame, occurrence, 'physical_binding_domain_mismatch')
            nested = replace(frame, engine=state, axes=frame.axes + (loop,), empty=count == 0)
            if start is not None and count is not None:
                ranged = with_range(_effective(nested), variable, start, count)
                nested = replace(nested, engine=ranged.expression_context, empty=ranged.empty)
            constraints = []
            if tag and selected_range is not None:
                constraints.append(t.And(variable >= selected_range.min,
                    variable < selected_range.min + selected_range.extent))
            if tag and selected_value is not None:
                constraints.append(variable == selected_value)
            for constraint in constraints:
                split = partition(_effective(nested), constraint)
                if split.complete and len(split.domains) <= 1:
                    nested = replace(nested,
                        engine=split.domains[0].expression_context if split.domains else nested.engine,
                        empty=nested.empty or not split.domains)
                else:
                    diagnostics.append('cta_selection_retained_symbolically')
                nested = replace(nested, predicates=nested.predicates +
                    (selection_predicate(constraint, node.source, nested),))
            nested.engine.temporal_vars.add(variable)
            children = [('body', visit(node.child('body'), nested, occurrence + (0,)))]
        elif kind == 'branch':
            condition = capture(node, 'condition', frame, occurrence)
            branch = BranchFact(condition, classify_branch_expression(condition, frame.axes))
            diagnostics.extend(condition.diagnostics)
            for role in ('then', 'else'):
                child = next((child for key, child in node.children if key == role), None)
                guard = condition if role == 'then' else replace(condition,
                    original=t.Not(condition.original),
                    value=None if condition.value is None else t.Not(condition.value))
                split = partition(_effective(frame), guard.value) if guard.value is not None else None
                domains = split.domains if split is not None and split.complete else ()
                arms = ([replace(frame, engine=q.expression_context, empty=q.empty) for q in domains]
                        if domains else [replace(frame, engine=frame.engine.fork(),
                            empty=split is not None and split.complete)])
                for arm in arms:
                    arm = replace(arm, predicates=arm.predicates + (guard,))
                    path = occurrence + (len(children),)
                    parsed = (ContextNode('identity', node.source, path, _snapshot(node.source, arm),
                        status='inactive' if arm.empty else 'interpreted') if child is None else visit(child, arm, path))
                    children.append((role, parsed))
        elif kind == 'block_realize':
            predicate = capture(node, 'predicate', frame, occurrence)
            diagnostics.extend(predicate.diagnostics)
            children = wrapped(replace(frame, empty=predicate.integer_value == 0,
                                       predicates=frame.predicates + (predicate,)))
        elif kind in ('block', 'attribute', 'sequence', 'declaration', 'store', 'evaluate'):
            children = wrapped(frame)
        else:
            return unknown(node, frame, occurrence, 'structure_not_interpreted:' + kind)
        return ContextNode(kind, node.source, occurrence, _snapshot(node.source, frame), tuple(children),
                           node, loop, branch, binding, tuple(diagnostics))

    return visit(tree, _Frame((context or ExpressionContext({})).fork()), ())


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
