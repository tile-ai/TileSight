"""Partition independently executed operations; never duplicate source work.

Only P1 participant boxes and the central operation vocabulary are consumed.
Non-pointwise calls spanning multiple cells remain local pending protocol work.
"""
from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import prod
from .contracts import ThreadEvent
from ...dependency_pass.geometry import Box
from ...operations import pure_value_call


def pointwise(site):
    return site.kind in ('scalar', 'load', 'store') or (
        site.kind == 'call' and pure_value_call(site.name))


def partition_events(endpoints):
    cuts = {}
    for e in endpoints:
        p = e.operation.participants
        if e.disposition != 'active' or p is None or not p.reliable or p.box is None:
            continue
        axes = cuts.setdefault(p.frame, [set() for _ in p.box.bounds])
        for axis, (lo, hi) in zip(axes, p.box.bounds):
            axis.update((lo, hi))
    events, findings = [], []
    for e in endpoints:
        p = e.operation.participants
        def pending(code):
            events.append(ThreadEvent(e.endpoint_id, e.endpoint_id, p,
                'unresolved' if e.disposition == 'active' else e.disposition,
                code, None, e))
            if e.disposition == 'active':
                findings.append((e.endpoint_id, code))
        if e.disposition != 'active':
            pending('source_' + e.disposition)
            continue
        if p is None or not p.exact_membership or p.box.empty:
            pending('event_thread_partition_unresolved')
            continue
        ranges = []
        for axis, (lo, hi) in zip(cuts[p.frame], p.box.bounds):
            points = sorted({lo, hi, *(x for x in axis if lo < x < hi)})
            ranges.append(tuple(zip(points, points[1:])))
        cells = tuple(Box(tuple(bounds)) for bounds in product(*ranges))
        scalar = pointwise(e.operation.site)
        if not scalar and len(cells) > 1:
            pending('event_call_partition_pending')
            continue
        total = prod(hi-lo for lo, hi in p.box.bounds)
        for cell in cells:
            identity = e.endpoint_id if len(cells) == 1 else e.endpoint_id + ':threads:' + ','.join(
                str(lo) + '-' + str(hi) for lo, hi in cell.bounds)
            fraction = Fraction(prod(hi-lo for lo, hi in cell.bounds), total) if scalar else None
            events.append(ThreadEvent(identity, e.endpoint_id,
                replace(p, box=cell, full_cta=p.full_cta and len(cells)==1,
                        membership_full_cta=p.membership_full_cta and len(cells)==1),
                'active', 'per_thread' if scalar else 'single_cell_call',
                (fraction.numerator, fraction.denominator) if fraction is not None else None, e))
    return tuple(events), tuple(findings)
