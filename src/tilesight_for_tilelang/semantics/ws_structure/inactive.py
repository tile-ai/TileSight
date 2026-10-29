"""Retain normalized dead structure, with no stale evaluated/query facts."""
from dataclasses import replace
from ..contracts import ContextNode, LoopDomain, ScopedExpr
from ..dependency_pass.geometry import Box
from .recognition import declared_domain


def project_inactive(source, occurrence, snapshot, session, scenario_domain):
    candidates = tuple(n for n in session.original_nodes if n.source == source.source and n.syntax is not None
                       and n.syntax.kind == source.kind)
    candidates = tuple(n for n in candidates if not any(m.occurrence != n.occurrence
                       and n.occurrence[:len(m.occurrence)] == m.occurrence for m in candidates))
    if not candidates:
        return None

    def expr(value):
        return None if value is None else replace(value, value=None, query_ref=None, upper_bound=None,
                                                   diagnostics=(), status='inactive_retained')
    inherited = {a.source: a for a in snapshot.axes}
    axis_cache = {}
    def axis(value):
        if value.source in inherited:
            return inherited[value.source]
        if id(value) not in axis_cache:
            axis_cache[id(value)] = replace(value, minimum=expr(value.minimum), extent=expr(value.extent))
        return axis_cache[id(value)]
    def clone(node, path, extra_axes=()):
        session.register(path, scenario_domain, node.source)
        loop = axis(node.loop) if node.loop is not None else None
        if loop is None and node.syntax is not None and node.syntax.kind == 'loop':
            from tilelang import tvm
            loop = LoopDomain(node.source, node.syntax.attribute('loop_var'),
                ScopedExpr(node.syntax.attribute('min'), None, node.source, status='inactive_retained'),
                ScopedExpr(node.syntax.attribute('extent'), None, node.source, status='inactive_retained'),
                'parallel_element' if node.syntax.attribute('kind') == tvm.tirx.ForKind.PARALLEL else 'temporal')
        declaration = declared_domain(node)
        participants = (replace(declaration, box=Box(tuple((lo, lo) for lo, _ in declaration.box.bounds))
                                if declaration.box is not None else None,
                                empty=True, definite=True, full_cta=False, conditions=(), reasons=())
                        if declaration is not None else None)
        axes = tuple(axis(a) for a in node.context.axes)
        axes += tuple(a for a in extra_axes if not any(b.source == a.source for b in axes))
        context = replace(snapshot, scope=node.source, empty=True, diagnostics=(), predicates=(),
            participation_reasons=(), participants=participants,
            axes=axes, ws_scope=node.context.ws_scope)
        return replace(node, occurrence=path, context=context,
            children=tuple((r, clone(c, path + (i,), extra_axes + ((loop,) if loop is not None else ())))
                           for i, (r, c) in enumerate(node.children)),
            loop=loop,
            branch=replace(node.branch, condition=expr(node.branch.condition)) if node.branch is not None else None,
            participation=replace(node.participation, condition=expr(node.participation.condition), diagnostics=())
                          if node.participation is not None else None,
            execution_condition=replace(node.execution_condition, condition=expr(node.execution_condition.condition), diagnostics=())
                                if node.execution_condition is not None else None,
            binding=expr(node.binding), status='inactive', diagnostics=(), ws=None,
            declaration_participants=declaration)
    if len(candidates) == 1:
        return clone(candidates[0], occurrence)
    return ContextNode('domain_group', source.source, occurrence, replace(snapshot, empty=True),
        tuple(('inactive_domain', clone(n, occurrence + (i,))) for i, n in enumerate(candidates)), status='inactive')
