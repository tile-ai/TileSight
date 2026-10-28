"""P3 inputs from registered P1 facts; no source traversal or P2 inference."""
from dataclasses import replace

from ...contracts import ExpressionQuery, OperandLocation
from ...expression_query import ExpressionResolver
from ...scoped_context import restore_expressions
from ...participant_domains import integer, participant_domain
from ...dependency_pass.contracts import AccessField, ProjectedAccess, DependencyEndpoint
from ...dependency_pass.access_maps import normalize_access
from ...dependency_pass.relative import SymbolicRegion, IntervalMap, Affine
from ..access_regions.coordinates import parse_coordinate
from ..conditions.simplify import simplify
from .contracts import Effect, OperationInput, SegmentFacts, Relation


def collect_facts(layout):
    """Bind geometry only for P3-owned instances, including headers/conditions.

    Query and coordinate algebra are shared tools. Selection, traversal, memory
    state, synchronization and loop composition remain P3 implementations.
    """
    execution = layout.pipeline_analysis.execution
    selected = execution.selected
    log = getattr(selected, 'queries', None)
    index = log.index if log else None
    resolver = ExpressionResolver(index) if index else None
    uses = {(u.source, u.operand): u for u in index.uses} if index else {}
    sources = {o.operation_id: o for o in execution.operations}
    owners = {o.instance_id: o for o in layout.ownership}
    conditions = {f.instance_id: f for f in execution.conditional_values}
    operations, equal = [], set()
    for instance in execution.instances:
        if owners[instance.instance_id].placement in ('p2_body', 'deferred', 'inactive'):
            continue
        operation = sources[instance.source_operation_id]
        site, node = operation.site, operation.context
        domain = instance.participants or participant_domain(node)
        condition = conditions.get(instance.instance_id)
        active = not domain.empty and (condition.active if condition else True)
        context = restore_expressions(node.context.expressions)
        protected = tuple(a.variable for a in node.context.axes)
        if index:
            for symbol in index.symbols:
                if any(a.execution in ('temporal', 'coherent_parameter') and
                       a.variable.same_as(symbol.variable) for a in node.context.axes):
                    equal.add(symbol.symbol_id)
        from tilelang import tvm
        bindings = {b.variable: tvm.tirx.IntImm(str(b.variable.dtype), b.actual_value)
                    for b in instance.bindings if b.actual_value is not None}
        assumed = []

        def query(value, location):
            if integer(value) is not None:
                return AccessField(value, integer(value), 'constant')
            use = uses.get((site.source, location.operand)) if location else None
            if resolver is None or use is None:
                return AccessField(value, None, 'unresolved', reasons=('coordinate_query_unavailable',))
            result = resolver.resolve(ExpressionQuery(use.use_id, 'region-composition',
                site.occurrence, child_path=location.child_path), context, protected_coordinates=protected)
            resolved = result.value
            if resolved is not None and isinstance(resolved, tvm.tirx.PrimExpr):
                resolved = simplify(resolved, context.analyzer, bindings)
            return AccessField(value, resolved, 'constant' if integer(resolved) is not None else result.status,
                               reasons=result.reasons)

        reads, writes, diagnostics = [], [], []
        for number, description in enumerate(site.accesses):
            if description.mode == 'intent':
                continue
            ref = instance.instance_id + ':access:' + str(number)
            offsets = tuple(query(v, description.offset_locations[n] if n < len(description.offset_locations) else None)
                            for n, v in enumerate(description.offsets))
            extents = tuple(query(v, OperandLocation('value', description.extent_paths[n])
                            if n < len(description.extent_paths) and description.extent_paths[n] is not None else None)
                            for n, v in enumerate(description.extents))
            raw = ProjectedAccess(instance.instance_id, ref, description, offsets, extents)
            endpoint = DependencyEndpoint(instance.instance_id, site, node, '', None, '', (ref,))
            region = (normalize_access(raw, endpoint, index, coordinate_parser=parse_coordinate).region
                      if index else SymbolicRegion(description.storage_ref, description.view_ref, (),
                                                   ('coordinate_query_unavailable',)))
            memory_scope = description.buffer.scope() if description.buffer is not None else ''
            if memory_scope.startswith('local'):
                owner = (tuple(IntervalMap(Affine(constant=lo), hi-lo) for lo, hi in domain.box.bounds)
                         if domain.box is not None else (IntervalMap(None, None),))
                region = replace(region, dimensions=(*owner, *region.dimensions),
                    view=None if region.view is None else region.view + ':owner:' + '|'.join(domain.frame),
                    reasons=(*region.reasons, *(('private_owner_unresolved',) if domain.box is None else ())))
            # Element coordinates denote a family, not one scalar lane. Until
            # reduced to a footprint they must never establish overwrite coverage.
            element = any(a.execution in ('element', 'parallel_element', 'serial_element', 'vectorized_element')
                          for a in node.context.axes)
            representative = any(b.actual_value is None for b in instance.bindings)
            if element or representative:
                region = replace(region, reasons=(*region.reasons, 'family_footprint_conservative'))
            modes = {e.mode for e in description.effects} or {description.mode}
            optional = bool(description.mode == 'conditional_read_write' or description.effects or description.predicate is not None or
                            description.access_mask is not None or site.guards)
            definite = domain.definite and not optional and not element and not representative
            if region.reasons or optional:
                assumed.append((ref, 'possible_access', tuple(region.reasons)))
            for mode in sorted(modes):
                if mode not in ('read', 'write', 'readwrite', 'read_write', 'conditional_read_write'):
                    diagnostics.append((ref, 'access_mode_uninterpreted'))
                if mode in ('read', 'readwrite', 'read_write', 'conditional_read_write'):
                    reads.append(Effect(instance.instance_id, region, 'read', definite, access_ref=ref))
                if mode in ('write', 'readwrite', 'read_write', 'conditional_read_write'):
                    writes.append(Effect(instance.instance_id, region, 'write', definite, access_ref=ref))
        operations.append(OperationInput(instance, operation, domain, tuple(reads), tuple(writes), active,
                                         tuple(assumed), tuple(diagnostics)))
    scalar, gaps = scalar_inputs(tuple(operations), index)
    return SegmentFacts(tuple(operations), tuple(sorted(equal)), scalar, gaps)


def scalar_inputs(operations, index):
    """Use the upstream definition-use index; never bind by printed names."""
    if index is None:
        return (), ()
    definitions = {d.definition_id: d for d in index.definitions}
    uses = {u.use_id: u for u in index.uses}
    producers = {}
    for item in operations:
        if item.operation.site.expression_path == ('value',):
            producers.setdefault(item.operation.site.source, []).append(item)
    edges, diagnostics = set(), set()

    def key(item):
        return tuple((b.source_loop, b.occurrence, b.representative_index, b.actual_value)
                     for b in item.instance.bindings)

    def resolve(definition_id, target, seen):
        if definition_id in seen:
            diagnostics.add((target.endpoint_id, 'scalar_definition_cycle'))
            return
        definition = definitions.get(definition_id)
        if definition is None or definition.kind != 'binding':
            return
        candidates = [p for p in producers.get(definition.source, ())
                      if set(key(p)) <= set(key(target)) and p.active]
        if len(candidates) == 1:
            if candidates[0].endpoint_id != target.endpoint_id:
                edges.add(Relation(candidates[0].endpoint_id, target.endpoint_id, 'scalar_value'))
            return
        if len(candidates) > 1:
            diagnostics.add((target.endpoint_id, 'scalar_definition_instance_ambiguous'))
            return
        use = uses.get(definition.value_use)
        for ref in getattr(use, 'references', ()):
            resolve(ref.definition_id, target, seen | {definition_id})

    for target in operations:
        if not target.active:
            continue
        site = target.operation.site
        operand_names = {location.operand for access in site.accesses
                         for location in (*access.offset_locations, access.predicate_location,
                                          *(e.selector_location for e in access.effects)) if location is not None}
        inputs = [u for u in index.uses if u.use_id == site.use_id or
                  u.source == site.source and u.operand in operand_names]
        for use in inputs:
            for ref in use.references:
                resolve(ref.definition_id, target, set())
    return tuple(sorted(edges, key=lambda e: (e.source, e.target))), tuple(sorted(diagnostics))
