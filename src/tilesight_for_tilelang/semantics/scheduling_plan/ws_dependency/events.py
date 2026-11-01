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
        site.kind == 'call' and (pure_value_call(site.name) or site.name.split('.')[-1] in (
            'mbarrier_wait_parity', 'ptx_wait_barrier', 'mbarrier_arrive',
            'ptx_arrive_barrier', 'ptx_cp_async_barrier_noinc', 'ptx_commit_group',
            'warpgroup_fence_operand', 'fence_proxy_async', 'named_barrier_arrive',
            'tvm_storage_sync')))


def closed_tile_copy(site):
    """Ordinary copy owns its internal completion; explicit async stays protocol work.

    The compiler's implicit TMA store includes store_wait(0). This does not
    make the copy pointwise: only the ALL-of set of its events publishes the
    tile access, and work remains owned once by the source operation.
    """
    if site.name != 'tl.tileop.copy':
        return False
    annotations = dict(getattr(getattr(site, 'expression', None), 'annotations', {}) or {})
    return not any(str(key) in ('no_implicit_async_commit_wait', 'is_async',
        'is_async_copy', 'is_tma', 'is_tma_copy', 'force_cp_async',
        'is_gather4', 'is_scatter4', 'cluster_mask')
        for key in annotations)


def partition_events(endpoints, protocol_inputs=()):
    protocols = {p.operation_ref:p for p in protocol_inputs}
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
        # setmaxnreg.sync is warp-synchronous, with a separate requirement that
        # all four warps in each warpgroup execute the same instruction.
        # Do not create a warpgroup completion barrier or per-thread copies.
        register_control = e.operation.site.name == 'tl.set_max_nreg'
        if register_control and (not p.frame or p.frame[0] != 'threadIdx.x' or
                any(bounds != (0,1) for bounds in p.box.bounds[1:]) or
                any(x % 128 for x in p.box.bounds[0])):
            pending('register_control_warpgroup_membership_pending')
            continue
        ranges = []
        for dimension,(axis, (lo, hi)) in enumerate(zip(cuts[p.frame], p.box.bounds)):
            points = sorted({lo, hi, *(x for x in axis if lo < x < hi)})
            if register_control and dimension==0:
                points = list(range(lo,hi+1,32))
            ranges.append(tuple(zip(points, points[1:])))
        cells = tuple(Box(tuple(bounds)) for bounds in product(*ranges))
        scalar = pointwise(e.operation.site)
        tile_copy = closed_tile_copy(e.operation.site)
        name = e.operation.site.name.split('.')[-1]
        collective = ''
        if name in ('wgmma_gemm', 'wait_wgmma'):
            if (not p.frame or p.frame[0] != 'threadIdx.x' or
                    any(b != (0,1) for b in p.box.bounds[1:]) or
                    any(x % 128 for x in p.box.bounds[0])):
                pending('WGMMA_warpgroup_membership_pending')
                continue
            if len(cells) > 1 or p.box.bounds[0][1]-p.box.bounds[0][0] > 128:
                width = 128 if name == 'wgmma_gemm' else 32
                cells = tuple(Box(((x,x+width),)+p.box.bounds[1:])
                              for x in range(*p.box.bounds[0], width))
            collective = 'warpgroup_compute' if name == 'wgmma_gemm' else 'warp_synchronous_wait'
        elif name == 'tma_copy':
            protocol = protocols.get(e.endpoint_id)
            if protocol is not None and protocol.election and len(protocol.election[1]) == 1:
                cells = (p.box,)
                collective = 'single_leader_transaction'
        if not scalar and not tile_copy and not register_control and not collective and len(cells) > 1:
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
                'active', 'per_thread' if scalar else ('tile_copy_participant' if tile_copy else
                    (collective or ('warp_register_control' if register_control else 'single_cell_call'))),
                (fraction.numerator, fraction.denominator) if fraction is not None else None, e))
    return tuple(events), tuple(findings)
