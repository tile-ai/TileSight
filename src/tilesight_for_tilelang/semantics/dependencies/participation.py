"""Exact effective-domain cardinalities and explicit work units, not scheduling."""

from dataclasses import replace
from math import isfinite

from ..contracts import DomainMeasure, WorkMeasure
from .domains import box_key, domain_gaps
from .regions import _integer, _same


THREAD_TAGS = ('threadIdx.x', 'threadIdx.y', 'threadIdx.z')
ELEMENT_KINDS = ('serial_element', 'parallel_element')
AXIS_KINDS = ELEMENT_KINDS + ('temporal', 'coherent_parameter', 'thread')


def bound_lane_coordinates(participation, domain, elements):
    """Validate recorded affine origins against their actual source owners.

    A physical lane is not a declared CTA-size multiplier: it must be present
    in this access's execution lanes and match its effective thread interval.
    Producer and consumer accesses may carry different scratch lane Vars.
    """
    result = []
    for original, lane, start, count in participation.lane_coordinates:
        if any(_same(original, o) or _same(lane, l) for o, l, *_ in result):
            return None
        axis = next((a for a in elements if _same(a.variable, original)
                     and (a.start, a.extent) == (start, count)), None)
        if axis is None:
            axis = next((a for a in domain.axes if a.execution == 'thread'
                         and _same(a.variable, original)), None)
            bounds = domain.expression_context.ranges.get(original)
            if (axis is None or participation.thread_selection is not None
                    or not _same(participation.physical_binding, original)
                    or participation.physical_threads != (start, start + count)
                    or bounds is None or (_integer(bounds.min), _integer(bounds.extent)) != (start, count)
                    or not axis.start <= start < start + count <= axis.start + axis.extent
                    or sum(_same(v, lane) and n == count and kind == 'thread'
                           for v, n, kind in participation.lane_bindings) != 1):
                return None
        result.append((original, lane, start, count, axis))
    return tuple(result)


def refine_node(node, domain):
    """Keep a leaf's count snapshot paired with its current effective domain."""
    return replace(node, domain=domain,
                   measure=measure_domain(domain) if node.measure is not None else None)


def measure_domain(domain):
    """One exact box; configuration and temporal coordinates are not multiplied."""
    if domain.empty:
        return DomainMeasure(domain, 0, 0, domain.gaps)
    gaps = list(domain_gaps(domain))
    elements, threads, has_threads = 1, 1, False
    variables, sources, tags = [], set(), set()
    for axis in domain.axes:
        if axis.source in sources or any(_same(axis.variable,v) for v in variables):
            gaps.append('duplicate_execution_axis')
        sources.add(axis.source)
        variables.append(axis.variable)
        if axis.execution not in AXIS_KINDS:
            gaps.append('axis_execution_not_interpreted')
        bounds = domain.expression_context.ranges.get(axis.variable)
        begin = _integer(bounds.min) if bounds is not None else None
        count = _integer(bounds.extent) if bounds is not None else None
        if (begin is None or count is None or count < 0 or
                not axis.start <= begin <= begin+count <= axis.start+axis.extent):
            gaps.append('effective_axis_range_not_interpreted')
            continue
        if axis.execution in ELEMENT_KINDS:
            elements *= count
        elif axis.execution == 'thread':
            has_threads = True
            if axis.physical_tag not in THREAD_TAGS:
                gaps.append('physical_axis_tag_not_interpreted')
            elif axis.physical_tag in tags:
                gaps.append('duplicate_physical_axis')
            tags.add(axis.physical_tag)
            if axis.start != 0:
                gaps.append('physical_axis_origin_not_interpreted')
            threads *= count
    if any(not any(_same(var,v) for v in variables)
           for var in domain.expression_context.ranges):
        gaps.append('ranged_coordinate_not_classified')
    gaps = tuple(dict.fromkeys(gaps))
    return DomainMeasure(domain, None if gaps else elements,
                         None if gaps or not has_threads else threads, gaps)


def _same_owner(left, right):
    if left.empty != right.empty or domain_gaps(left) or domain_gaps(right):
        return False
    a,b = box_key(left),box_key(right)
    if a is None or b is None or a != b or len(left.axes) != len(right.axes):
        return False
    return all(x.source==y.source and _same(x.variable,y.variable) and
               (x.start,x.extent,x.execution,x.physical_tag)==
               (y.start,y.extent,y.execution,y.physical_tag)
               for x,y in zip(left.axes,right.axes))


def scale_work(measure, units, basis, *, unit_domain=None):
    """Caller declares unscaled units; aggregate ownership must be explicit."""
    gaps = list(measure.gaps)
    value = None
    numeric = ((type(units) is int and units >= 0) or
               (type(units) is float and isfinite(units) and units >= 0))
    if not numeric:
        gaps.append('work_units_not_interpreted')
    if basis not in ('per_tile','per_element','per_thread','per_thread_element'):
        gaps.append('work_basis_not_interpreted')
    if basis == 'per_tile' and (unit_domain is None or
                               not _same_owner(measure.domain,unit_domain)):
        gaps.append('aggregate_work_domain_mismatch')
    if not gaps:
        if measure.domain.empty:
            value = 0
        else:
            scale = {'per_tile':1, 'per_element':measure.logical_elements,
                     'per_thread':measure.physical_threads,
                     'per_thread_element':(measure.logical_elements * measure.physical_threads
                         if measure.logical_elements is not None and measure.physical_threads is not None else None)}[basis]
            if scale is None:
                gaps.append('work_participation_not_interpreted')
            else:
                try:
                    value = units * scale
                except OverflowError:
                    gaps.append('work_total_not_finite')
                if type(value) is float and not isfinite(value):
                    value = None
                    gaps.append('work_total_not_finite')
    return WorkMeasure(measure,basis,units,value,tuple(dict.fromkeys(gaps)),unit_domain)
