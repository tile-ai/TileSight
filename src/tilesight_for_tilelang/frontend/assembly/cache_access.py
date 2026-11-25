"""Launch-wide cache identities from frozen operands and S6 placement facts.

No Query, dependency inference, loop expansion or workload scaling occurs here.
Representative CTA addresses must never stand in for a launch-wide footprint.
Unsupported maps retain the existing byte-only transfer with a local reason.
"""
from dataclasses import replace
from math import prod

from ...semantics.cache_geometry import CacheAxis, project_cache_geometry
from .structure import integer


def bind_cache_access(module, operand, event, enclosing_axes, access):
    if access.storage != 'global':
        return access

    def unavailable(reason):
        return replace(access, issues=tuple(dict.fromkeys((*access.issues, reason))))

    frozen = operand.launch_access if operand is not None else None
    if frozen is None or frozen.state != 'known':
        return unavailable('cache_launch_access_unavailable')
    fact = frozen.value['address']
    if fact.state != 'known' or fact.value.get('storage_ref') != access.buffer:
        return unavailable('cache_launch_geometry_unresolved')
    from tilelang import tvm
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    address, axes = fact.value, frozen.value['axes']
    retained = {a['axis_id']: a for a in enclosing_axes}
    allocation = event.work_allocation
    domains = allocation.get('source_domains', ())
    normalized = allocation.get('normalized_axis_id')
    source_axes = {d['axis_id'] for d in domains if d['axis_id'] is not None}
    aliases = {sid: sid for sid in retained}
    if normalized in retained and len(source_axes) == 1:
        sid = next(iter(source_axes))
        original = next((a for a in axes if a['axis_id'] == sid), None)
        target = retained[normalized]
        # Common axis is usable only for an unchanged source coordinate domain.
        # Averaged tasks and shifted/trimmed boundaries need a richer map.
        if (original is not None and integer(original['lower']) == integer(target['lower'])
                and integer(original['extent']) == integer(target['extent'])
                and integer(target['extent']) == allocation.get('normalization_count')):
            aliases[sid] = normalized

    fixed = dict(event.bindings)
    for item in event.inner_iterations:
        scale = item.get('unit_repeat_scale', (1, 1))
        if scale[0] != scale[1] or item.get('variable_count'):
            fixed.pop(item['axis_id'], None)
    # Folded slot variants may have distinct bindings. Only a unanimous exact
    # binding is a value; the first representative alone is not authoritative.
    if domains:
        for sid in tuple(fixed):
            spans = [d['allocation'].get('restrictions', {}).get(sid) for d in domains]
            if any(span is None or tuple(span) != (fixed[sid], fixed[sid]+1) for span in spans):
                fixed.pop(sid)
    substitutions, cache_axes = {}, []
    for axis in axes:
        sid = axis['axis_id']
        variable = module.symbol_objects.get(sid)
        if variable is None:
            continue
        if axis.get('step', 1) != 1:
            continue
        if axis['kind'] == 'CTA':
            reference = axis['tag'].replace('blockIdx.', 'b')
        elif sid in aliases:
            reference = aliases[sid]
        elif sid in fixed and type(fixed[sid]) is int:
            substitutions[variable] = t.const(fixed[sid], variable.dtype)
            continue
        else:
            continue
        cache_axes.append(CacheAxis(reference, variable, integer(axis['lower']), integer(axis['extent'])))

    def simplify(value):
        if type(value) is int:
            return value
        return analyzer.simplify(t.stmt_functor.substitute(value, substitutions))

    def numeric(value):
        value = simplify(value)
        return int(value) if type(value).__name__ in ('int', 'IntImm') else None

    shape = tuple(numeric(v) for v in module.storages[access.buffer]['shape'])
    extents = tuple(numeric(v) for v in address.get('extents', ()))
    offsets = tuple(simplify(v) for v in address.get('offsets', ()))
    strides = tuple(numeric(v) for v in address.get('strides', ())) or tuple(
        prod(shape[i+1:]) if all(type(n) is int for n in shape[i+1:]) else None
        for i in range(len(shape)))
    base = numeric(address.get('element_offset', 0))
    projection, identity, issues, assumptions = project_cache_geometry(
        access.buffer, shape, extents, strides, offsets, base, access.element_bytes, cache_axes)
    # Keep selected-scenario addresses intact. Only the cache projection and
    # physical identity travel to the detached cost consumer.
    if shape != access.shape or extents != access.extents:
        return unavailable('cache_selected_geometry_differs')
    return replace(access, projection=projection, cache_identity=identity,
                   issues=tuple(dict.fromkeys((*access.issues, *issues))),
                   assumptions=access.assumptions + assumptions)
