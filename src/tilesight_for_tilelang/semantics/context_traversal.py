"""Structural domains and occurrences; values belong to the query session.

No assignment evaluation or mutable scalar-state export/merge occurs here.
Definitions, effects and scope exits belong to the shared immutable inventory.
"""

from dataclasses import dataclass, replace

from ..errors import Refusal
from .context import ExpressionContext
from .contracts import (BranchFact, ParticipationFact, ExecutionConditionFact, ContextNode, ContextSnapshot, EffectiveDomain,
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
    scenario_domain: str = 'root'
    participation_reasons: tuple = ()
    preserve_ws: bool = False
    ws_scope: object = None
    domain_route: tuple = ()


def _effective(frame, *, thread_only=False):
    axes = tuple(ExecutionAxis(a.source, a.variable, a.numeric_minimum, a.numeric_extent,
                               a.execution, a.physical_tag) for a in frame.axes
                 if a.numeric_minimum is not None and a.numeric_extent is not None)
    predicates = tuple(p.value for p in frame.predicates if p.value is not None)
    if thread_only:
        from .participation_predicates import thread_terms
        predicates = thread_terms(predicates, frame.axes)
    return EffectiveDomain(frame.engine, axes=axes, predicates=predicates, empty=frame.empty)


def _snapshot(source, frame):
    return ContextSnapshot(source, snapshot_expressions(frame.engine), frame.axes,
                           frame.predicates, frame.empty, participation_reasons=frame.participation_reasons,
                           ws_scope=frame.ws_scope)


def normalize_context(tree, context=None, *, queries=None):
    """Build contextual structure without a mutable scalar-state interpreter."""
    from tilelang import tvm
    t = tvm.tirx
    session = queries if queries is not None else StructureQuerySession(tree)
    selecting = hasattr(session, 'select')

    def capture(node, operand, frame, occurrence):
        return session.capture(node.source, operand, frame.engine, occurrence=occurrence,
                               protected_coordinates=tuple(a.variable for a in frame.axes),
                               assumptions=tuple(p.value for p in frame.predicates if p.value is not None),
                               ws_scope=frame.ws_scope)

    def selection_predicate(value, source, frame):
        # Derived caller-selection constraint, not a second source value query.
        return capture_expression(value, frame.engine, scope=source,
                                  protected_variables=tuple(a.variable for a in frame.axes))

    def unknown(node, frame, occurrence, reason):
        if selecting:
            # Keep the limitation, but normalize descendants under fresh facts.
            # Unknown ancestors must not hide unselected ordinary branches.
            clean = replace(frame, engine=ExpressionContext({}))
            children = tuple((role, visit(child, clean, occurrence + (index,)))
                             for index, (role, child) in enumerate(node.children))
            return ContextNode('sequence', node.source, occurrence, _snapshot(node.source, frame),
                children, syntax=node, diagnostics=(reason,), status='unknown_context')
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
        if session.owns_ws(node, _snapshot(node.source, frame), occurrence):
            frame = replace(frame, ws_scope=node.source)
        if selecting and frame.preserve_ws:
            session.register(occurrence, frame.scenario_domain, node.source,
                             frame.domain_route, transformation='inactive',
                             domain_box=session.placement_domain(frame))
        loop = None
        if frame.preserve_ws and node.kind == 'loop':
            # Keep dead loop syntax without querying runtime data in its header.
            variable = node.attribute('loop_var')
            loop = LoopDomain(node.source, variable,
                ScopedExpr(node.attribute('min'), None, node.source, status='inactive_retained'),
                ScopedExpr(node.attribute('extent'), None, node.source, status='inactive_retained'),
                'parallel_element' if node.attribute('kind') == t.ForKind.PARALLEL else 'temporal')
        return ContextNode(node.kind, node.source, occurrence, _snapshot(node.source, frame),
            tuple((role, inactive(child, frame, occurrence + (index,)))
                  for index, (role, child) in enumerate(node.children)), syntax=node, loop=loop, status='inactive')

    def visit(node, frame, occurrence):
        if session.owns_ws(node, _snapshot(node.source, frame), occurrence):
            frame = replace(frame, ws_scope=node.source)
        if selecting and (frame.ws_scope is not None or frame.empty and any(
                s.path[:len(node.source.path)] == node.source.path for s in session.ws_boundaries)):
            frame = replace(frame, preserve_ws=True)
        if selecting:
            session.register(occurrence, frame.scenario_domain, node.source, frame.domain_route,
                             domain_box=session.placement_domain(frame))
        if frame.empty:
            if selecting and not frame.preserve_ws:
                session.exclude(node, occurrence, 'inactive_domain')
                return ContextNode('identity', node.source, occurrence, _snapshot(node.source, frame),
                                   syntax=node, status='inactive')
            if selecting and frame.preserve_ws:
                from .ws_structure.inactive import project_inactive
                retained = project_inactive(node, occurrence, _snapshot(node.source, frame), session, frame.scenario_domain)
                if retained is not None:
                    return retained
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

        if kind == 'condition_evaluation':
            if selecting:
                return session.condition_node(node, frame, occurrence, _snapshot(node.source, frame))
            return ContextNode('identity', node.source, occurrence, _snapshot(node.source, frame), syntax=node)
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
            selected_value = state.fixed_coordinates.get(variable, selected_value)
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
            if tag and variable in state.fixed_coordinates:
                fixed = int(state.fixed_coordinates[variable])
                if not start <= fixed < start + count:
                    raise ValueError('representative CTA coordinate outside physical launch domain')
                ranged = with_range(_effective(nested), variable, fixed, 1)
                nested = replace(nested, engine=ranged.expression_context)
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
            if selecting and not frame.preserve_ws:
                condition = session.representative_condition(node, condition, frame, occurrence)
            branch = BranchFact(condition, classify_branch_expression(condition, frame.axes))
            diagnostics.extend(condition.diagnostics)
            if selecting:
                arm = (session.preserve(node, frame) if frame.preserve_ws else session.select(node, condition, frame, occurrence))
                mask_only = node.attribute('participant_mask_only', False)
                evaluation = (None if mask_only else
                    session.condition_node(node, frame, occurrence + (0,), _snapshot(node.source, frame)))
                if arm != 'preserve_domain':
                    if evaluation is not None:
                        children.append(('condition', evaluation))
                    child = next((c for role, c in node.children if role == arm), None)
                    if child is not None:
                        route = session.selected_child_route(node, child, arm,
                                                             frame.domain_route)
                        children.append(('selected', visit(child, replace(frame, domain_route=route),
                                                          occurrence + (1,))))
                    # An assumed arm is not a proof of a predicate or a narrowed range.
                    return ContextNode('sequence', node.source, occurrence, _snapshot(node.source, frame),
                                       tuple(children), syntax=node)
                kinds = session.coordinate_kinds(condition)
                kind = 'domain_group' if kinds == ('thread',) else 'execution_group'
                attribution = session.attribution(condition)
                if not attribution.attribution_complete:
                    diagnostics.extend(attribution.attribution_reasons)
                    branch = BranchFact(condition, 'unresolved')
                if (kind == 'domain_group' and branch.classification in ('uniform', 'participant_partition')
                        and not session.thread_domain_available(condition, frame.axes)):
                    branch = BranchFact(condition, 'unresolved')
                    diagnostics.append('thread_domain_range_unresolved')
            for role in ('then', 'else'):
                child = next((child for key, child in node.children if key == role), None)
                guard = condition if role == 'then' else replace(condition,
                    original=t.Not(condition.original),
                    value=None if condition.value is None else t.Not(condition.value),
                    partial_value=None if condition.partial_value is None else t.Not(condition.partial_value))
                from .participation_predicates import thread_terms
                spatial = frame.ws_scope is not None and bool(thread_terms((guard.value,), frame.axes))
                exact_elements = selecting and condition.query_ref in session.exact_element_conditions
                split = (partition(_effective(frame, thread_only=spatial), guard.value)
                         if guard.value is not None and (kind != 'execution_group' or exact_elements
                             or frame.preserve_ws and condition.integer_value is not None) else None)
                domains = split.domains if split is not None and split.complete else ()
                # One union arm owns one tile workload. Its complete guard is
                # already counted by the workload query; do not clone that
                # full-union count once per box.
                if exact_elements and len(domains) > 1:
                    domains = ()
                arms = ([replace(frame, engine=q.expression_context, empty=q.empty) for q in domains]
                        if domains else [replace(frame, engine=frame.engine.fork(),
                            empty=split is not None and split.complete and not split.domains)])
                for arm_ordinal, arm in enumerate(arms):
                    if split is not None and not split.complete:
                        arm = replace(arm, participation_reasons=tuple(dict.fromkeys(
                            (*arm.participation_reasons, *(r for d in split.unresolved for r in d.gaps)))))
                    arm = replace(arm, predicates=arm.predicates + (guard,))
                    route = frame.domain_route + ((node.source.path, role, arm_ordinal),)
                    arm = replace(arm, domain_route=route)
                    path = occurrence + ((1, len(children)) if selecting else (len(children),))
                    if selecting:
                        arm = replace(arm, scenario_domain=session.fork_domain(frame.scenario_domain, path))
                        session.register(path, arm.scenario_domain,
                                         node.source if child is None else child.source,
                                         arm.domain_route,
                                         domain_box=session.placement_domain(arm))
                    parsed = (ContextNode('identity', node.source, path, _snapshot(node.source, arm),
                        status='inactive' if arm.empty else 'interpreted') if child is None else visit(child, arm, path))
                    children.append((role, parsed))
            if selecting:
                group_path = occurrence + (1,)
                session.register(group_path, frame.scenario_domain, node.source,
                                 frame.domain_route, placement_role='group',
                                 domain_box=session.placement_domain(frame))
                attribution = session.attribution(condition)
                group = ContextNode(kind, node.source, group_path, _snapshot(node.source, frame),
                    tuple(children), node,
                    participation=ParticipationFact(condition, branch.classification, tuple(diagnostics))
                        if kind == 'domain_group' else None,
                    execution_condition=ExecutionConditionFact(condition, attribution.coordinate_ids,
                        kinds, attribution.attribution_complete,
                        tuple(dict.fromkeys((*diagnostics, *attribution.attribution_reasons))))
                        if kind == 'execution_group' else None)
                return ContextNode('sequence', node.source, occurrence, _snapshot(node.source, frame),
                                   ((('condition', evaluation),) if evaluation is not None else ()) +
                                   (('domains', group),), syntax=node)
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
                partitioned = child.domain_fact is not None and child.domain_fact.classification == 'participant_partition'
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
