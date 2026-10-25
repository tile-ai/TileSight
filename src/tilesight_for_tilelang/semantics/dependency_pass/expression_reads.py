"""Dependency-only may-read policy for pure lazy expression operands."""
from dataclasses import dataclass

from ...progress import fact
from ..contracts import ExpressionQuery, StructureQueryLog
from ..expression_query import ExpressionResolver
from ..operations import pure_value_call, _op_name
from ..expression_index import expression_children
from ..scoped_context import restore_expressions
from ..structure_queries import query_reference, structure_query_report


@dataclass(frozen=True)
class ReadActivation:
    state: str = 'active'  # active within enclosing structure | inactive | may_read | retained
    reason: str = 'unguarded'
    query_refs: tuple = ()


def _index_effect_gap(site):
    """Inventory stops at loads; hidden index effects cannot be assumed covered.

    This walks existing operands for effects, not for numeric/address resolution.
    A nested buffer read also needs its own inventory endpoint before admission.
    """
    def check(expression):
        kind = type(expression).__name__
        if kind == 'BufferLoad':
            return 'index_read_not_in_operation_inventory'
        if kind == 'Call' and not pure_value_call(_op_name(expression)):
            return 'index_call_effect_not_interpreted'
        for path, child in expression_children(expression):
            if path.startswith('annotation'):
                continue
            reason = check(child)
            if reason:
                return reason
        return None

    for access in site.accesses:
        for index in access.offsets:
            reason = check(index)
            if reason:
                return reason
    return None


def expression_read_policy(structure, endpoints):
    """Keep original guards; resolve truth only through the common query service.

    No choice is attached to regional Conditions: unresolved arms contribute a
    conservative union, not mutually exclusive symbolic execution paths.
    """
    index = structure.queries.index
    resolver = ExpressionResolver(index)
    uses = {(u.source, u.operand): u for u in index.uses}
    contexts, queries, roots, policies, records = {}, {}, {}, {}, []
    for endpoint in endpoints:
        site, node = endpoint.site, endpoint.node
        if not site.guards:
            continue
        readonly = (site.kind in ('load', 'scalar', 'scalar_use') or
                    site.kind == 'call' and pure_value_call(site.name)) and all(
                        a.mode in ('read', 'intent') for a in site.accesses)
        index_gap = _index_effect_gap(site)
        supported = readonly and not index_gap and all(g.kind == 'lazy_branch' and type(g.polarity) is bool
                                     for g in site.guards)
        refs, unknown, inactive = [], False, False
        if supported:
            key = (site.source, site.occurrence)
            if key not in contexts:
                contexts[key] = restore_expressions(node.context.expressions)
            protected = tuple(a.variable for a in node.context.axes)
            for guard in site.guards:
                use = uses.get((site.source, guard.operand))
                if use is None:
                    unknown = True
                    continue
                request = ExpressionQuery(use.use_id, 'dependency', site.occurrence,
                                          child_path=guard.path)
                ref = query_reference(request)
                refs.append(ref)
                if ref not in queries:
                    queries[ref] = resolver.resolve(request, contexts[key], protected_coordinates=protected)
                    roots[use.use_id] = None
                result = queries[ref]
                value = result.value
                known = result.status == 'constant' and (
                    type(value) in (int, bool) or type(value).__name__ == 'IntImm') and int(value) in (0, 1)
                if known and bool(int(value)) != guard.polarity:
                    inactive = True
                    break  # Do not inspect an inner selector under an inactive outer arm.
                unknown |= not known
        policy = (ReadActivation('retained', index_gap or 'not_pure_lazy_read') if not supported else
                  ReadActivation('inactive', 'constant_false_guard', tuple(refs)) if inactive else
                  ReadActivation('may_read', 'unresolved_guard_read_union', tuple(refs)) if unknown else
                  ReadActivation('active', 'constant_true_guards', tuple(refs)))
        policies[endpoint.endpoint_id] = policy
        records.append(dict(endpoint=endpoint.endpoint_id, activation=fact(policy), guards=fact(site.guards),
                            source=site.source.node_id, occurrence=list(site.occurrence)))
    log = StructureQueryLog(index, tuple(roots), tuple(queries.values()))
    return policies, dict(policy='pure_lazy_may_read_union', records=records,
                          queries=structure_query_report(log), affects_workload=False)
