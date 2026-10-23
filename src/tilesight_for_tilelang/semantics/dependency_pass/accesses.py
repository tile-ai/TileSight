"""Position-aware coordinate queries; no overlap, version or scheduling solver."""
from ..contracts import ExpressionQuery, OperandLocation, StructureQueryLog
from ..expression_query import ExpressionResolver
from ..scoped_context import restore_expressions
from ..structure_queries import query_reference
from .contracts import AccessField, AccessProjection, ProjectedAccess


def project_accesses(structure, endpoints):
    if structure.queries is None:
        return AccessProjection()
    index = structure.queries.index
    resolver = ExpressionResolver(index)
    uses = {(u.source, u.operand): u for u in index.uses}
    queries, roots, accesses = {}, {}, []
    contexts = {}
    for endpoint in endpoints:
        site, node = endpoint.site, endpoint.node
        key = (site.source.path, site.occurrence)
        if key not in contexts:
            contexts[key] = restore_expressions(node.context.expressions)
        context = contexts[key]
        protected = tuple(axis.variable for axis in node.context.axes)

        def query(original, location):
            if location is None:
                return AccessField(original, None, 'unresolved', reasons=('access_query_location_unavailable',))
            use = uses.get((site.source, location.operand))
            if use is None:
                return AccessField(original, None, 'unresolved', reasons=('access_query_operand_unavailable',))
            request = ExpressionQuery(use.use_id, 'dependency', site.occurrence,
                                      child_path=location.child_path)
            ref = query_reference(request)
            if ref not in queries:
                queries[ref] = resolver.resolve(request, context, protected_coordinates=protected)
                roots[use.use_id] = None
            result = queries[ref]
            return AccessField(original, result.value, result.status, ref, result.reasons)

        for reference, description in zip(endpoint.access_refs, site.accesses):
            offsets = tuple(query(value, description.offset_locations[i]
                                  if i < len(description.offset_locations) else None)
                            for i, value in enumerate(description.offsets))
            extents = []
            for i, value in enumerate(description.extents):
                # Point extents are structure-generated facts, not indexed expressions.
                if description.form == 'point' and type(value) is int and value == 1:
                    extents.append(AccessField(value, value, 'constant'))
                else:
                    path = description.extent_paths[i] if i < len(description.extent_paths) else None
                    extents.append(query(value, OperandLocation('value', path) if path is not None else None))
            predicate = None if description.predicate is None else query(
                description.predicate, description.predicate_location)
            selectors = tuple(None if effect.selector is None else
                              query(effect.selector, effect.selector_location)
                              for effect in description.effects)
            accesses.append(ProjectedAccess(endpoint.endpoint_id, reference, description,
                                             offsets, tuple(extents), predicate, selectors))
    return AccessProjection('completed', '', tuple(accesses),
                            StructureQueryLog(index, tuple(roots), tuple(queries.values())))


def unresolved_fields(projection):
    """Retain diagnostics per operand field, not global admission rules."""
    for access in projection.accesses:
        fields = [(f'offset:{i}', value) for i, value in enumerate(access.offsets)]
        fields += [(f'extent:{i}', value) for i, value in enumerate(access.extents)]
        if access.predicate is not None:
            fields.append(('predicate', access.predicate))
        for name, value in fields:
            if value.status not in ('constant', 'symbolic'):
                for reason in value.reasons or ('access_expression_' + value.status,):
                    yield access, name, reason
