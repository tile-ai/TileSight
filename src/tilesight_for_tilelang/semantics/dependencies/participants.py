"""Source-boundary participant partitions sharing the single transfer visitor.

Cells qualify data state. Original owners, never cell references, own work.
No cross-role writer matching or synchronization completion is inferred here.
"""

from dataclasses import replace
from itertools import product

from ..contracts import (OperationOwner, ParticipantBox, ParticipantCell,
                         ParticipantTransfer, TileRegion, ConditionalTransfer,
                         TransferCase, SequenceTransfer, SequenceState)
from .domains import domain_gaps, with_range
from .participation import THREAD_TAGS
from .regions import _integer, _same, normalize
from .sequence import _gap, _operation


def _nodes(root):
    yield root
    for _, child in root.children:
        yield from _nodes(child)


def _shared_address_space(storage):
    return storage.scope in ('shared', 'shared.dyn', 'global')


def _bounds(domain, axis):
    r = domain.expression_context.ranges.get(axis.variable)
    if r is None:
        return None
    lo, count = _integer(r.min), _integer(r.extent)
    return None if lo is None or count is None else (lo, lo + count)


def _partition(root):
    axes = {}
    cuts = {}
    for node in _nodes(root):
        if node.domain.empty:
            continue
        for axis in node.domain.axes:
            if axis.execution != 'thread':
                continue
            if axis.physical_tag not in THREAD_TAGS:
                return (), (_gap(node.source, 'physical_axis_tag_not_interpreted'),)
            previous = axes.get(axis.physical_tag)
            if previous is not None and (previous.source != axis.source or
                                         not _same(previous.variable, axis.variable)):
                return (), (_gap(root.source, 'multiple_physical_scopes_not_composed'),)
            axes[axis.physical_tag] = axis
            bounds = _bounds(node.domain, axis)
            if bounds is None or not axis.start <= bounds[0] <= bounds[1] <= axis.start + axis.extent:
                return (), (_gap(node.source, 'participant_bounds_not_interpreted'),)
            cuts.setdefault(axis.physical_tag, {axis.start, axis.start + axis.extent}).update(bounds)
    ordered = tuple(axes[tag] for tag in sorted(axes))
    # Different tags describe one launch only when their actual binding
    # occurrences are nested. Sibling x/y scopes are not a 2-D launch.
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            a, b = left.source.path, right.source.path
            if not (a == b[:len(a)] or b == a[:len(b)]):
                return (), (_gap(root.source, 'multiple_physical_scopes_not_composed'),)
    intervals = []
    for axis in ordered:
        points = sorted(cuts[axis.physical_tag])
        intervals.append(tuple((a, b) for a, b in zip(points, points[1:]) if a < b))
    return tuple(ParticipantBox(ordered, tuple(box)) for box in product(*intervals)), ()


def _owner_union_gaps(owners):
    """A disjoint participant union is not several complete tile operations.

    Keep the original records, but do not certify their work as independently
    countable. Distinct coherent/temporal instances are not merged by source.
    """
    groups = {}
    gaps = []
    for owner in owners:
        if not any(a.participant_semantics == 'collective_tile'
                   for a in getattr(owner.product, 'accesses', ())):
            continue
        key = (owner.source, owner.product_index)
        for previous in groups.get(key, ()):
            axes = tuple(a for a in owner.domain.axes if a.execution == 'thread')
            if all(_bounds(owner.domain, a) == _bounds(previous.domain, a) for a in axes):
                continue
            # An exact nonphysical interval separation proves these are
            # different executions, not fragments of the same collective.
            disjoint = False
            for axis in owner.domain.axes:
                if axis.execution == 'thread':
                    continue
                a, b = _bounds(owner.domain, axis), _bounds(previous.domain, axis)
                if a is not None and b is not None and (a[1] <= b[0] or b[1] <= a[0]):
                    disjoint = True
                    break
            if not disjoint:
                gaps.append(_gap(owner.source, 'collective_owner_domain_union_not_interpreted'))
                break
        groups.setdefault(key, []).append(owner)
    return tuple(dict.fromkeys(gaps))


def participant_region(access, domain, owner_domain):
    """One explicit access interpretation; this does not establish completion."""
    from tilelang import tvm
    t = tvm.tirx
    physical = tuple(a for a in domain.axes if a.execution == 'thread')
    basis = access.participant_semantics
    if basis == 'collective_tile':
        if any(_bounds(domain, a) != _bounds(owner_domain, a) for a in physical):
            return TileRegion(access, 'physical', reason='collective_participant_join_required')
        region = normalize(access, domain)
        if region.bounds is not None:
            variables = []
            for pair in region.bounds:
                for value in pair:
                    if not isinstance(value, int):
                        t.stmt_functor.post_order_visit(value,
                            lambda v: variables.append(v) if isinstance(v, t.Var) else None)
            if any(any(_same(v, a.variable) for a in physical) for v in variables):
                return replace(region, bounds=None, reason='collective_address_varies_with_participant')
        return region
    if basis != 'thread_indexed':
        return TileRegion(access, 'physical', reason='participant_access_semantics_not_interpreted')
    if not _shared_address_space(access.storage):
        return TileRegion(access, 'logical', reason='private_participant_image_not_interpreted')
    p = access.participation
    if p.thread_selection is not None:
        return TileRegion(access, 'physical', reason='thread_selection_image_not_interpreted')
    lanes = list(p.lane_bindings)
    for axis in physical:
        if not any(_same(axis.variable, item[0]) for item in lanes):
            lanes.append((axis.variable, axis.extent, 'physical_participant'))
    projected = replace(access, participation=replace(p, lane_bindings=tuple(lanes)))
    region = normalize(projected, domain)
    # Keep the original operand identity/units. Only its computed image changes.
    return replace(region, access=access)


def select_participants(domain, box):
    """Intersect an already interpreted domain with one physical cell."""
    result = domain
    for axis, (lo, hi) in zip(box.axes, box.intervals):
        old = _bounds(result, axis)
        if old is None:
            continue
        begin, end = max(lo, old[0]), min(hi, old[1])
        result = with_range(result, axis.variable, begin, max(0, end-begin))
    return result


class _Selection:
    """One cell's state and references; no source expression evaluation."""
    def __init__(self, box, owners):
        self.box = box
        self.owner_map = owners
        self.references = set()
        self.physical_accesses = []
        self.local_demands = []
        self.deferred = []

    def select(self, domain):
        return select_participants(domain, self.box)

    def reasons(self, node, reasons):
        remaining = []
        for reason in reasons:
            if node.kind == 'block' and reason in (
                    'block_effect_deferred:layout_map', 'block_effect_deferred:barrier_init'):
                self.deferred.append((node.source, reason))
            else:
                remaining.append(reason)
        return tuple(remaining)

    def operation(self, node, domain):
        from .participation import refine_node
        owners = self.owner_map[id(node)]
        self.references.update(o.owner_id for o in owners)
        # Projected groups have one child per product and its exact owner.
        # Unprojected multi-product vocabulary must not borrow owners[0].
        if len(owners) != 1:
            return SequenceTransfer(SequenceState(unknown_effects=True),
                gaps=(_gap(node.source, 'operation_group_not_projected'),))
        return _operation(refine_node(node, domain), owner=owners[0],
                          participants=self.box, physical_accesses=self.physical_accesses)

    def export(self, node, result, parent):
        """Remove scope-local frontiers, never their diagnostics/internal edges."""
        if result.domain.empty and not result.cases:
            return ConditionalTransfer(parent,(TransferCase(parent,SequenceTransfer(SequenceState())),),result.gaps)
        allocations = node.syntax.attribute('alloc_buffers', ()) if node.kind == 'block' else ()
        def local(storage):
            return any(storage.data is not None and _same(storage.data, b.data) for b in allocations)
        cases = []
        for case in result.cases:
            domain = parent
            for axis in parent.axes:
                bounds = _bounds(case.domain, axis)
                if bounds is not None:
                    domain = with_range(domain, axis.variable, bounds[0], bounds[1]-bounds[0])
            domain = replace(domain, gaps=tuple(dict.fromkeys(domain.gaps + domain_gaps(case.domain))))
            transfer = case.transfer
            demands = tuple(f for f in transfer.entry_reads if local(f.region.access.storage))
            self.local_demands.extend(demands)
            transfer = replace(transfer,
                state=replace(transfer.state, allocations=tuple(
                    a for a in transfer.state.allocations if not local(a.storage))),
                entry_reads=tuple(f for f in transfer.entry_reads if not local(f.region.access.storage)),
                first_writes=tuple(f for f in transfer.first_writes if not local(f.region.access.storage)),
                gaps=transfer.gaps + ((_gap(node.source, 'scope_local_read_unresolved'),) if demands else ()))
            cases.append(replace(case, domain=domain, transfer=transfer))
        return replace(result, domain=parent, cases=tuple(cases))


def summarize_participants(root):
    """Partition references, not work; shared obligations remain for sync closure."""
    from .choices import summarize_cases
    owners, mapping = [], {}
    for node in _nodes(root):
        if node.domain.empty or not node.products:
            continue
        references = []
        for index, item in enumerate(node.products):
            key = node.product_keys[index] if len(node.product_keys) == len(node.products) else None
            owner = OperationOwner(len(owners), node.source, key[1] if key is not None else index,
                                   node.domain, item, node.measure, key)
            owners.append(owner)
            references.append(owner)
        mapping[id(node)] = tuple(references)
    boxes, gaps = _partition(root)
    gaps += _owner_union_gaps(owners)
    cells, deferred = [], []
    for box in boxes:
        selection = _Selection(box, mapping)
        result = summarize_cases(root, _participants=selection)
        cells.append(ParticipantCell(box, result, tuple(sorted(selection.references)),
            tuple(selection.physical_accesses), tuple(selection.local_demands)))
        deferred.extend(selection.deferred)
    return ParticipantTransfer(root, tuple(cells), tuple(owners),
                               tuple(dict.fromkeys(deferred)), gaps)
