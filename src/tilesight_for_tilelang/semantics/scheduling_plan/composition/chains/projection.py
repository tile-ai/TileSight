"""Bind existing access facts to P1 instances; no operation or branch extraction."""
from dataclasses import dataclass, replace

from ....dependency_pass.contracts import DependencyEndpoint
from ....dependency_pass.accesses import project_accesses
from ....dependency_pass.access_maps import normalize_access
from ....dependency_pass.relative import Affine, IntervalMap
from ....scoped_context import restore_expressions
from .participants import integer, participant_domain
from .state import MemoryUse
from ...conditions.simplify import simplify
from ...access_regions.domains import instance_domains
from ...access_regions.footprints import element_footprint
from ...access_regions.coordinates import parse_coordinate
from ...conservative.contracts import Treatment
from ...conservative.policy import access_treatment


@dataclass(frozen=True, eq=False)
class ProjectedOperation:
    endpoint: object
    domain: object
    reads: tuple = ()
    writes: tuple = ()
    active: bool = True
    definite: bool = True
    findings: tuple = ()
    source_definite: bool = True
    assumptions: tuple = ()
    pending_findings: tuple = ()
    treatments: tuple = ()


@dataclass(frozen=True, eq=False)
class ChainProjection:
    operations: tuple
    accesses: object
    equal_symbols: tuple
    guard_queries: tuple = ()


def project_chain_accesses(layout):
    execution = layout.pipeline_analysis.execution
    from .contracts import Endpoint
    sources = {op.operation_id: op for op in execution.operations}
    required = {o.instance_id for o in layout.ownership if o.placement not in ("p2_body", "deferred", "inactive")}
    items = tuple(Endpoint(i, sources[i.source_operation_id]) for i in execution.instances if i.instance_id in required)
    from tilelang import tvm
    t = tvm.tirx
    selected = execution.selected
    index = selected.queries.index if selected.queries else None
    endpoints = []
    for item in items:
        source, site = item.operation, item.operation.site
        issuer = source.issuer
        endpoints.append(DependencyEndpoint(item.endpoint_id, site, source.context,
            issuer.context_ref if issuer else '', issuer.issuer_ref if issuer else None,
            issuer.status if issuer else 'not_analyzed',
            tuple(item.endpoint_id + ':access:' + str(n) for n in range(len(site.accesses)))))
    projection = project_accesses(selected, endpoints)
    ancestry = element_ancestry(execution.root, required)
    access_rows = {}
    for access in projection.accesses:
        access_rows.setdefault(access.endpoint_id, []).append(access)
    condition_facts = {f.instance_id: f for f in execution.conditional_values}
    equal = set()
    if index:
        for symbol in index.symbols:
            axes = tuple(axis for item in items for axis in item.operation.context.context.axes)
            if any(axis.execution in ('temporal', 'coherent_parameter') and
                   axis.variable.same_as(symbol.variable) for axis in axes):
                equal.add(symbol.symbol_id)

    result, projected, guard_queries = [], [], []
    for item, endpoint in zip(items, endpoints):
        site, node = endpoint.site, endpoint.node
        domain = item.instance.participants or participant_domain(node)
        context = restore_expressions(node.context.expressions)
        bindings = {b.variable: t.IntImm(str(b.variable.dtype), b.actual_value)
                    for b in item.instance.bindings if b.actual_value is not None}
        representatives = tuple(b.variable for b in item.instance.bindings if b.actual_value is None)
        findings, pending, treatments = set(), set(), []

        def bind(field):
            if field is None or field.value is None:
                return field
            value = field.value
            if isinstance(value, t.PrimExpr):
                value = simplify(value, context.analyzer, bindings)
            status = 'constant' if integer(value) is not None else field.status
            return replace(field, value=value, status=status)

        def has_representative(field):
            if field is None or not isinstance(field.value, t.PrimExpr):
                return False
            found = []
            t.stmt_functor.post_order_visit(field.value, lambda n: found.append(n)
                if isinstance(n, t.Var) and any(n.same_as(v) for v in representatives) else None)
            return bool(found)

        condition = condition_facts.get(item.endpoint_id)
        active = (condition.active if condition else True) and not domain.empty
        modeled = condition.modeled_occurrence if condition else not site.guards
        source_definite = condition.source_definite if condition else not site.guards
        definite = domain.definite and modeled
        if condition:
            guard_queries.extend(d.query for d in condition.decisions if d.query is not None)
        if active and not modeled:
            findings.add('operation_guard_unresolved')
            treatments.append(Treatment(item.endpoint_id, 'operation_occurrence', 'assumed',
                'possible_operation', ('operation_guard_unresolved',), (item.endpoint_id,)))

        reads, writes = [], []
        for raw in access_rows.get(item.endpoint_id, ()):
            access_findings = set()
            access = replace(raw, offsets=tuple(bind(f) for f in raw.offsets),
                extents=tuple(bind(f) for f in raw.extents), predicate=bind(raw.predicate),
                effect_selectors=tuple(bind(f) for f in raw.effect_selectors))
            projected.append(access)
            if access.description.mode == 'intent':
                continue  # An address descriptor is not itself a memory access.
            region = normalize_access(access, endpoint, index, coordinate_parser=parse_coordinate).region
            if any(has_representative(field) for field in (*access.offsets, *access.extents)):
                region = replace(region, reasons=(*region.reasons, 'compressed_instance_address_not_concrete'))
            desc = access.description
            adopted_predicate = bool(condition and condition.modeled_occurrence and any(
                d.kind == 'access_predicate' for d in condition.decisions))
            memory_scope = desc.buffer.scope() if desc.buffer is not None else ''
            if memory_scope.startswith('local'):
                owner = (tuple(IntervalMap(Affine(constant=lo), hi-lo) for lo, hi in domain.box.bounds)
                         if domain.box is not None else (IntervalMap(None, None),))
                region = replace(region, dimensions=(*owner, *region.dimensions),
                    view=None if region.view is None else region.view + ':owner:' + '|'.join(domain.frame),
                    reasons=(*region.reasons, *(('private_owner_unresolved',) if domain.box is None else ())))
            coords = instance_domains(item, index, ancestry, domain,
                unguarded=modeled and (access.predicate is None or adopted_predicate) and not access.description.effects)
            region = element_footprint(region, coords)
            access_findings.update(region.reasons)
            for dimension in region.dimensions:
                access_findings.update(dimension.reasons)
                if dimension.start is None or dimension.extent is None:
                    access_findings.add('access_geometry_unresolved')
            predicate = None if access.predicate is None else integer(access.predicate.value)
            if access.predicate is not None and predicate == 0:
                findings.update(access_findings)
                treatments.append(Treatment(access.access_ref, 'memory_access', 'inactive',
                    'false_access_predicate', tuple(sorted(access_findings))))
                continue
            must = definite and (access.predicate is None or predicate is not None or adopted_predicate)
            if access.predicate is not None and predicate is None and not adopted_predicate:
                access_findings.add('access_predicate_unresolved')
            effects = []
            if desc.effects:
                for effect, selector in zip(desc.effects, access.effect_selectors):
                    known = 1 if selector is None else integer(selector.value)
                    if selector is None or known is not None and bool(known) == effect.polarity:
                        effects.append((effect.mode, must))
                    elif known is None:
                        effects.append((effect.mode, False))
                        access_findings.add('access_effect_selector_unresolved')
            elif desc.mode == 'conditional_read_write':
                effects = [('read', False), ('write', must)]
                access_findings.add('conditional_read_selector_unavailable')
            elif desc.mode in ('read_write', 'readwrite'):
                effects = [('read', must), ('write', must)]
            elif desc.mode in ('read', 'write'):
                effects = [(desc.mode, must)]
            elif desc.mode != 'intent':
                access_findings.add('access_mode_uninterpreted')
            supported = (desc.mode in ('read', 'write', 'read_write', 'readwrite', 'conditional_read_write')
                         if not desc.effects else len(desc.effects) == len(access.effect_selectors))
            supported &= all(mode in ('read', 'write') for mode, _ in effects)
            if not supported:
                access_findings.add('access_effect_uninterpreted')
            treatments.append(access_treatment(access.access_ref, access_findings, supported,
                                               active=active, has_effects=bool(effects)))
            findings.update(access_findings)
            if not supported:
                pending.update(access_findings)
            if active:
                for mode, effect_must in effects:
                    if mode not in ('read', 'write'):
                        continue
                    (reads if mode == 'read' else writes).append(MemoryUse(region, access.access_ref, effect_must and source_definite,
                        modeled_occurrence=effect_must,
                        assumptions=tuple(sorted({d.status for d in condition.assumptions})) if condition else ()))
        if site.accesses and projection.execution_status != 'completed':
            findings.add(projection.reason)
            pending.add(projection.reason)
        result.append(ProjectedOperation(item, domain, tuple(reads), tuple(writes), active, definite, tuple(sorted(findings)),
            source_definite, tuple(d.status for d in condition.assumptions) if condition else (),
            tuple(sorted(pending)), tuple(treatments)))
    return ChainProjection(tuple(result), replace(projection, accesses=tuple(projected)), tuple(sorted(equal)), tuple(guard_queries))


def element_ancestry(root, required):
    result = {}
    def visit(node, axes=(), complete=True):
        if node.kind in ('deferred_region', 'excluded'):
            return
        complete = complete and node.kind not in ('guarded_group', 'participant_group')
        if node.kind == 'element_domain' and node.original.loop is not None:
            axes = (*axes, node.original.loop)
        for identity in node.operations:
            if identity in required:
                result[identity] = (axes, complete)
        for _, child in node.children:
            visit(child, axes, complete)
    visit(root)
    return result
