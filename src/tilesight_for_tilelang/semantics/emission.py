"""Public Program relations and provenance, shared by model, joint and reports."""

from dataclasses import replace

from ..errors import Refusal
from .contracts import EmittedSource


def with_residency(emitted, residency):
    """Only the launch execution condition changes; structure is shared."""
    return replace(emitted.program, launches=tuple(replace(launch, residency=residency)
                                                  for launch in emitted.program.launches))


def pipelines(program, sight):
    def visit(region, chain):
        if isinstance(region, sight.Sequence):
            for child in region.children:
                yield from visit(child, chain)
        elif isinstance(region, sight.Loop):
            for section in ('prologue', 'body', 'epilogue'):
                child = getattr(region, section)
                if child is not None:
                    yield from visit(child, chain + ((region.loop_id, section),))
        elif isinstance(region, sight.Pipeline):
            yield chain, region
    for launch in program.launches:
        for chain, pipeline in visit(launch.body, ()):
            yield launch.name, chain, pipeline


def inject_relations(program, relations, sight):
    """Append proved relations through immutable public contracts only."""
    sites = {(site.launch, site.op.op_id): site for site in program.op_sites()}
    additions = {}
    for relation in relations:
        if relation.source.event not in ('start', 'done') or relation.target.event != 'start':
            raise Refusal('TARGET_RELATION_EVENT_UNSUPPORTED', 'dependency must target a start event')
        source = sites.get((relation.launch, relation.source.operation))
        target = sites.get((relation.launch, relation.target.operation))
        if source is None or target is None:
            raise Refusal('TARGET_RELATION_ENDPOINT_MISSING', 'relation references an unrecorded emitted operation')
        if not source.in_pipeline or not target.in_pipeline or source.chain != target.chain or source.chain != relation.scope:
            raise Refusal('TARGET_RELATION_SCOPE_UNSUPPORTED', 'relation endpoints must belong to the declared Pipeline')
        dep = sight.Dependency(sight.EventRef(source.op.op_id, relation.source.event),
                               sight.EventRef(target.op.op_id, relation.target.event),
                               distance=relation.distance, lag_s=relation.lag_s, name=relation.name)
        additions.setdefault((relation.launch, relation.scope), []).append(dep)

    def rewrite(region, launch, chain):
        if isinstance(region, sight.Sequence):
            return replace(region, children=tuple(rewrite(x, launch, chain) for x in region.children))
        if isinstance(region, sight.Loop):
            return replace(region, **{section: None if getattr(region, section) is None else
                rewrite(getattr(region, section), launch, chain + ((region.loop_id, section),))
                for section in ('prologue', 'body', 'epilogue')})
        if isinstance(region, sight.Pipeline):
            dependencies = list(region.dependencies)
            for dep in additions.get((launch, chain), ()):
                if dep not in dependencies:
                    dependencies.append(dep)
            return replace(region, dependencies=tuple(dependencies))
        return region
    return replace(program, launches=tuple(replace(launch, body=rewrite(launch.body, launch.name, ()))
                                          for launch in program.launches))


def source_map(program, products, sight):
    """Products were recorded from Builder return values, never inferred by names."""
    sites = {(site.launch, site.op.op_id): site for site in program.op_sites()}
    result = {}
    for op_id, (adapter_op, origin) in products.items():
        key = ('main', op_id)
        site = sites.get(key)
        if site is None:
            raise Refusal('EMITTED_SOURCE_MISSING', 'Builder product %s has no operation site' % op_id)
        result[key] = EmittedSource(site.launch, op_id, site.path, site.chain, adapter_op.name,
                                   tuple(s.node_id for s in adapter_op.sources), origin)
    for launch, chain, pipeline in pipelines(program, sight):
        for slot in pipeline.buffer_slots:
            key = (launch, slot.release.op_id)
            if key in result:
                continue  # a real reader completion, not an added source barrier
            site = sites[key]
            if not isinstance(site.op, sight.Sync):
                raise Refusal('EMITTED_SOURCE_MISSING', 'unattributed slot release is not a public Sync')
            readers = [dep.source.op_id for dep in pipeline.dependencies
                       if dep.target.op_id == site.op.op_id and dep.source.kind == 'done']
            if not readers or any((launch, reader) not in result for reader in readers):
                raise Refusal('EMITTED_SOURCE_MISSING', 'derived release has unattributed reader endpoints')
            sources = tuple(dict.fromkeys(s for reader in readers for s in result[(launch, reader)].source_nodes))
            result[key] = EmittedSource(launch, site.op.op_id, site.path, chain, None, sources, 'derived_buffer_release')
    if result.keys() != sites.keys():
        raise Refusal('EMITTED_SOURCE_MISSING', 'official operations lack explicit source or lifetime attribution: %s'
                      % sorted(sites.keys() - result.keys()))
    return tuple(result[(site.launch, site.op.op_id)] for site in program.op_sites())


def resolve_slot_release(emitted, neutral, sight, scope, storage_id, launch='main'):
    """Return actual slot/site/incoming edges; caller still must prove its protocol."""
    names = {name for name, buf in neutral.buffers.items()
             if buf.origin is not None and buf.origin.storage_id == storage_id}
    sites = {(site.launch, site.op.op_id): site for site in emitted.program.op_sites()}
    matches = []
    for owner, chain, pipeline in pipelines(emitted.program, sight):
        if owner != launch or chain != scope:
            continue
        for slot in pipeline.buffer_slots:
            if slot.buffer in names:
                site = sites[(launch, slot.release.op_id)]
                incoming = tuple(dep for dep in pipeline.dependencies if dep.target.op_id == site.op.op_id)
                matches.append((slot, site, incoming))
    if len(matches) != 1:
        raise Refusal('TARGET_SLOT_RELEASE_UNSUPPORTED', 'storage has %d matching slot lifetimes in this scope' % len(matches))
    return matches[0]


def source_payload(source):
    return {'launch': source.launch, 'operation': source.operation, 'path': source.path,
            'scope': [list(item) for item in source.scope], 'adapter_operation': source.adapter_operation,
            'source_nodes': list(source.source_nodes), 'origin': source.origin}


def emitted_payload(emitted):
    from .protocols import protocol_payload
    from .dependencies.ordinary_projection import ordinary_payload
    from .product_bindings import binding_payload
    return {'sources': [source_payload(s) for s in emitted.sources],
            'source_coverage': {'gaps': list(emitted.source_limitations)},
            'operand_bindings': binding_payload(emitted.operand_bindings),
            'ordinary_data': ordinary_payload(emitted.ordinary),
            'protocol': protocol_payload(emitted.protocol),
            'mechanisms': [{'operation': name, 'engine': value.engine, 'basis': value.basis,
                            'assumption': value.assumption} for name, value in emitted.mechanisms],
            'relations': [{'launch': r.launch, 'scope': [list(x) for x in r.scope],
                           'source': {'operation': r.source.operation, 'event': r.source.event},
                           'target': {'operation': r.target.operation, 'event': r.target.event},
                           'distance': r.distance, 'lag_s': r.lag_s, 'kind': r.kind, 'rule': r.rule, 'name': r.name,
                           'sources': [s.node_id for s in r.sources]} for r in emitted.relations]}


def annotate_trace(trace, result, emitted):
    """Resolve trace intervals by actual operation identity, not path suffixes."""
    from .protocols import protocol_payload
    from .dependencies.ordinary_projection import ordinary_payload
    from .product_bindings import binding_payload
    bindings = binding_payload(emitted.operand_bindings)
    if bindings is not None:
        trace['adapter_operand_bindings'] = bindings
    ordinary = ordinary_payload(emitted.ordinary)
    if ordinary is not None:
        trace['adapter_ordinary_data'] = ordinary
    protocol = protocol_payload(emitted.protocol) or {}
    sources = {(s.launch, s.operation): source_payload(s) for s in emitted.sources}
    aliases = {}
    for launch in emitted.program.launches:
        region = result.regions.get(launch.name)
        if region is None:
            continue
        for group in region.groups:
            for interval in group.service_trace + group.completion_trace:
                source = sources.get((launch.name, interval.op_id))
                if source is None:
                    continue
                old = aliases.get(interval.path)
                if old is not None and old != source:
                    raise Refusal('TRACE_SOURCE_AMBIGUOUS', 'trace interval path has conflicting operation identities')
                aliases[interval.path] = source
    for event in trace['traceEvents']:
        args = event.get('args', {})
        source = aliases.get(args.get('path'))
        if source is not None:
            args['adapter_source'] = source
            if bindings is not None:
                key = (source['launch'], source['operation'])
                args['adapter_operand_bindings'] = [b for b in bindings['operands']
                    if key in b['representation_sites']]
            if ordinary is not None:
                args['ordinary_data_consumer'] = ordinary['consumer']
                args['ordinary_data_gaps'] = ordinary['gaps']
                args['ordinary_data_relations'] = [c for c in ordinary['consumed']
                    if source['operation'] in (c['source_site'], c['target_site'])]
                args['ordinary_empty_relations'] = [c for c in ordinary.get('empty_relations', ())
                    if source['operation'] in (c['source_site'], c['target_site'])]
            effects = [effect for effect in protocol.get('effects', ())
                       if effect['source_node'] in source['source_nodes']]
            if effects:
                args['adapter_effects'] = effects
            if protocol.get('boundary_approximations'):
                args['adapter_boundary_assumptions'] = [
                    {'actor': item['actor'], 'policy': item['policy'], 'limitation': item['limitation']}
                    for item in protocol['boundary_approximations']]
    return trace
