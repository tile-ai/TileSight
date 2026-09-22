"""Bounded finite access proof for exact concrete rectangles.

The frontier proves completion ordering; it never inserts scheduling edges.
Unsupported geometry or a broken frontier explicitly requests another proof.
"""

from bisect import bisect_left
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise, product
from math import prod

from tilesight_for_tilelang.contracts.source.access import access_rectangles

_PRIVATE = {"fragment", "scalar_state", "local", "register"}
_READS = {"read", "read_write", "atomic"}
_WRITES = {"write", "read_write", "atomic"}


@dataclass(frozen=True)
class AccessFrontierResult:
    applicable: bool
    read_versions: tuple[tuple[str, str, tuple[str, ...]], ...]
    unresolved: tuple[str, ...]
    reason: str
    statistics: tuple[tuple[str, int], ...]


class _QueryBudgetExceeded(ValueError):
    pass


class EndpointReachability:
    """Actual endpoint DAG with rank-pruned DFS and a bounded query LRU.

    No per-node ancestor sets or transitive bitsets are retained. A total visit
    budget also prevents an adversarial sequence of uncached quadratic queries.
    """

    def __init__(
        self, projection, *, max_cached_queries=4096, max_query_visits=20_000_000
    ):
        if max_cached_queries < 0 or max_query_visits < 0:
            raise ValueError("frontier query budgets must be nonnegative")
        self.projection = projection
        predecessors = {}
        for instance in projection.instances:
            start, done = (instance.id, "start"), (instance.id, "done")
            if start in predecessors:
                raise ValueError("duplicate finite source instance")
            predecessors[start] = set()
            predecessors[done] = {start}
        for edge in projection.edges:
            source = (edge.source_id, edge.source_endpoint)
            target = (edge.target_id, "start")
            if source not in predecessors or target not in predecessors:
                raise ValueError("unknown finite source endpoint")
            predecessors[target].add(source)
        try:
            order = tuple(TopologicalSorter(predecessors).static_order())
        except CycleError as exc:
            raise ValueError("cyclic finite source endpoint graph") from exc
        self.rank = {endpoint: i for i, endpoint in enumerate(order)}
        self.predecessors = tuple(
            tuple(sorted((self.rank[p] for p in predecessors[node]), reverse=True))
            for node in order
        )
        self.max_cached_queries = max_cached_queries
        self.max_query_visits = max_query_visits
        self.cache = OrderedDict()
        self.query_count = 0
        self.visited_count = 0
        self.cache_hits = 0
        self.cache_peak = 0

    def precedes(self, before, after):
        """Whether before.done reaches after.start in the real source graph."""
        return self._reaches(self.rank[(before, "done")], self.rank[(after, "start")])

    def issue_precedes(self, before, after):
        """Source issue order only; this does not imply completion order."""
        return self._reaches(self.rank[(before, "start")], self.rank[(after, "start")])

    def _reaches(self, source, target):
        self.query_count += 1
        if source >= target:
            return False
        key = (source, target)
        if key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        pending, seen = [target], {target}
        answer = False
        while pending:
            current = pending.pop()
            if self.visited_count >= self.max_query_visits:
                raise _QueryBudgetExceeded("endpoint_reachability_visit_budget")
            self.visited_count += 1
            for predecessor in self.predecessors[current]:
                if predecessor == source:
                    answer = True
                    break
                if predecessor > source and predecessor not in seen:
                    seen.add(predecessor)
                    pending.append(predecessor)
            if answer:
                break
        if self.max_cached_queries:
            self.cache[key] = answer
            if len(self.cache) > self.max_cached_queries:
                self.cache.popitem(last=False)
            self.cache_peak = max(self.cache_peak, len(self.cache))
        return answer

    def statistics(self):
        return (
            ("endpoint_count", len(self.rank)),
            ("reachability_queries", self.query_count),
            ("reachability_visits", self.visited_count),
            ("cache_hits", self.cache_hits),
            ("cache_peak", self.cache_peak),
        )


def _prove_disjoint_rectangles(rectangles, pair_budget):
    """Split nonoverlapping interval bands, then bound ambiguous comparisons.

    Identical rectangles have already been coalesced. Regular tiled layouts
    separate along their dimensions in O(rank * n log n). Unseparable layouts
    use a shared finite pair budget; exhausting it is not a disjointness proof.
    """
    if len(rectangles) < 2:
        return None
    rank = len(rectangles[0])
    if any(len(rectangle) != rank for rectangle in rectangles):
        return "mixed_access_rectangle_rank"
    pending = [(rectangles, 0)]
    while pending:
        group, axis = pending.pop()
        if len(group) < 2:
            continue
        if axis == rank:
            for i, left in enumerate(group):
                for j in range(i + 1, len(group)):
                    if pair_budget[0] <= 0:
                        return "access_rectangle_comparison_budget"
                    pair_budget[0] -= 1
                    right = group[j]
                    if all(a < d and c < b for (a, b), (c, d) in zip(left, right)):
                        return "non_equal_overlapping_rectangles"
            continue
        ordered = sorted(group, key=lambda rectangle: rectangle[axis])
        band, end = [], None
        for rectangle in ordered:
            start, stop = rectangle[axis]
            if end is not None and start >= end:
                pending.append((band, axis + 1))
                band = []
                end = None
            band.append(rectangle)
            end = stop if end is None else max(end, stop)
        pending.append((band, axis + 1))
    return None


def _partition_rectangles(rectangles, budget):
    """Cut exact rectangles into disjoint cells, retaining original accesses.

    ``budget`` is shared across buffer/private domains: unique cells and
    original-access/cell memberships. No tensor elements are enumerated.
    """
    rank = len(next(iter(rectangles)))
    boundaries = [sorted({x for r in rectangles for x in r[axis]}) for axis in range(rank)]
    prepared = []
    memberships = 0
    for rectangle, group in rectangles.items():
        segments = tuple(
            tuple(pairwise(points[bisect_left(points, low):bisect_left(points, high) + 1]))
            for points, (low, high) in zip(boundaries, rectangle)
        )
        memberships += prod(map(len, segments)) * len(group)
        if memberships > budget[1]:
            raise _QueryBudgetExceeded("access_partition_membership_budget")
        prepared.append((segments, group))
    cells = {}
    for segments, group in prepared:
        for cell in product(*segments):
            if cell not in cells:
                if len(cells) >= budget[0]:
                    raise _QueryBudgetExceeded("access_partition_cell_budget")
                cells[cell] = []
            cells[cell].extend(group)
    budget[0] -= len(cells)
    budget[1] -= memberships
    return cells


def prove_access_frontier(
    projection,
    accesses,
    buffers,
    *,
    access_precedes=None,
    reachability=None,
    max_cached_queries=4096,
    max_query_visits=20_000_000,
    max_rectangle_pairs=4096,
    max_access_order_checks=2_000_000,
    max_partition_cells=4096,
    max_partition_memberships=200_000,
):
    """Prove all conflicts and latest read versions using ordered frontiers.

    ``buffers`` maps source buffer IDs to records with a ``scope``. Accesses
    already carry the validated global-input ``entry_version`` flag. A false
    ``applicable`` result is never a proof of safety: callers must preserve its
    reason/witness and bound any alternative proof, especially on large graphs.

    ``access_precedes(a, b)`` may supply a separately proven, transitive order
    for the two exact access records, consistent with source issue order. It
    supplements done-to-start reachability only for those accesses; no phase
    edge or global completion relation is added. The caller owns this source
    protocol proof. A provided ``reachability`` must belong to the same exact
    projection object; its existing cache and visit budget are reused.
    """
    if reachability is None:
        reach = EndpointReachability(
            projection,
            max_cached_queries=max_cached_queries,
            max_query_visits=max_query_visits,
        )
    elif reachability.projection is not projection:
        raise ValueError("frontier reachability projection identity mismatch")
    else:
        reach = reachability
    accesses = tuple(accesses)
    by_buffer = defaultdict(list)
    versions = {}
    unresolved = []
    pair_budget = [max_rectangle_pairs]
    access_order_checks = 0
    if max_partition_cells < 0 or max_partition_memberships < 0:
        raise ValueError("access partition budgets must be nonnegative")
    partition_budget = [max_partition_cells, max_partition_memberships]
    sparse_memberships = 0

    def result(applicable, reason="", witnesses=()):
        # Match the original proof's buffer-first, source-access-order records.
        reads = (
            tuple(
                (access.instance_id, access.access_id, tuple(sorted(versions[position])))
                for group in by_buffer.values()
                for position, access in group
                if position in versions
            )
            if applicable
            else ()
        )
        return AccessFrontierResult(
            applicable,
            reads,
            tuple(sorted({*unresolved, *witnesses})),
            reason,
            (
                *reach.statistics(),
                ("access_count", len(accesses)),
                ("rectangle_pairs", max_rectangle_pairs - pair_budget[0]),
                ("access_order_checks", access_order_checks),
                ("partition_cells", max_partition_cells - partition_budget[0]),
                ("partition_memberships", max_partition_memberships - partition_budget[1]),
            ),
        )

    for position, access in enumerate(accesses):
        if (access.instance_id, "start") not in reach.rank:
            raise ValueError("access references an unknown finite source instance")
        if access.buffer_id not in buffers:
            raise ValueError("access references an unknown source buffer")
        if access.access_kind not in _READS | _WRITES:
            return result(False, "unsupported_access_kind")
        pieces = access_rectangles(access)
        if access.interval_pieces:
            if buffers[access.buffer_id].scope not in {"shared", "dynamic_shared"}:
                return result(False, "sparse_access_scope_unsupported")
            sparse_memberships += len(pieces)
            if sparse_memberships > max_partition_memberships:
                return result(False, "access_partition_membership_budget")
        if any(
            type(lo) is not int or type(hi) is not int or lo >= hi
            for piece in pieces for lo, hi in piece
        ):
            return result(False, "nonconcrete_access_rectangle")
        by_buffer[access.buffer_id].append((position, access))

    def record_read(position, read, previous):
        # One read may cover cells with different latest writers. A later
        # cell must not overwrite earlier provenance or erase an empty cell.
        sources = versions.setdefault(position, set())
        if previous is not None:
            sources.add(previous.instance_id)
        elif read.entry_version:
            sources.add("external_entry")
        else:
            sources.add("unresolved")
            unresolved.append(
                f"read_version_unresolved:{read.instance_id}:{read.access_id}"
            )

    def conflict(before, after):
        return (
            "unordered_access_conflict:"
            f"{before.instance_id}:{before.access_id}:{after.instance_id}:{after.access_id}"
        )

    def order_conflict(before_group, after_group):
        nonlocal access_order_checks
        if reach.precedes(before_group[0].instance_id, after_group[0].instance_id):
            return None
        if access_precedes is None:
            return conflict(before_group[0], after_group[0])
        # Completion orders all accesses in an instance, but an async protocol
        # may order just one access. Preserve every access in both groups.
        for before in before_group:
            for after in after_group:
                if access_order_checks >= max_access_order_checks:
                    raise _QueryBudgetExceeded("access_order_check_budget")
                access_order_checks += 1
                if not access_precedes(before, after):
                    return conflict(before, after)
        return None

    try:
        for buffer_id, buffer_accesses in by_buffer.items():
            sparse = any(a.interval_pieces for _, a in buffer_accesses)
            if not any(a.access_kind in _WRITES for _, a in buffer_accesses):
                if sparse:
                    pieces = [p for _, a in buffer_accesses for p in access_rectangles(a)]
                    if len(pieces) > partition_budget[1]:
                        raise _QueryBudgetExceeded("access_partition_membership_budget")
                    cells = len(set(pieces))
                    if cells > partition_budget[0]:
                        raise _QueryBudgetExceeded("access_partition_cell_budget")
                    partition_budget[0] -= cells
                    partition_budget[1] -= len(pieces)
                for position, read in buffer_accesses:
                    record_read(position, read, None)
                continue
            private = buffers[buffer_id].scope in _PRIVATE
            actors = {a.actor_id for _, a in buffer_accesses}
            if private and "actor:generic" in actors and len(actors) > 2:
                return result(False, "generic_private_actor_mixed_domain")
            # With exactly one concrete actor, the original same_state rule
            # relates every pair (including generic reads). This is one state
            # domain, without duplicating generic Work or adding source edges.
            split_actor_domains = private and "actor:generic" not in actors
            domains = defaultdict(lambda: defaultdict(list))
            memberships = 0
            for position, access in buffer_accesses:
                for piece in access_rectangles(access):
                    memberships += 1
                    if sparse and memberships > partition_budget[1]:
                        raise _QueryBudgetExceeded("access_partition_membership_budget")
                    domains[access.actor_id if split_actor_domains else None][piece].append((position, access))
            for rectangles in domains.values():
                reason = _prove_disjoint_rectangles(tuple(rectangles), pair_budget)
                if reason == "non_equal_overlapping_rectangles":
                    rectangles = _partition_rectangles(rectangles, partition_budget)
                    reason = None
                elif not reason and sparse:
                    count = sum(map(len, rectangles.values()))
                    if len(rectangles) > partition_budget[0]:
                        raise _QueryBudgetExceeded("access_partition_cell_budget")
                    if count > partition_budget[1]:
                        raise _QueryBudgetExceeded("access_partition_membership_budget")
                    partition_budget[0] -= len(rectangles)
                    partition_budget[1] -= count
                if reason:
                    return result(False, reason)
                for group in rectangles.values():
                    writes_by_instance = defaultdict(list)
                    for _, access in group:
                        if access.access_kind in _WRITES:
                            writes_by_instance[access.instance_id].append(access)
                    writes = sorted(
                        writes_by_instance.values(),
                        key=lambda accesses: reach.rank[
                            (accesses[0].instance_id, "start")
                        ],
                    )
                    for i in range(1, len(writes)):
                        before, after = writes[i - 1], writes[i]
                        witness = order_conflict(before, after)
                        if witness is not None:
                            return result(
                                False,
                                "unordered_write_frontier",
                                (witness,),
                            )
                    starts = [
                        reach.rank[(write[0].instance_id, "start")] for write in writes
                    ]
                    for position, read in group:
                        if read.access_kind not in _READS:
                            continue
                        split = bisect_left(
                            starts, reach.rank[(read.instance_id, "start")]
                        )
                        previous = writes[split - 1] if split else None
                        following_index = split
                        if (
                            split < len(writes)
                            and writes[split][0].instance_id == read.instance_id
                        ):
                            following_index += 1
                        following = (
                            writes[following_index]
                            if following_index < len(writes)
                            else None
                        )
                        witness = (
                            None
                            if previous is None
                            else order_conflict(previous, (read,))
                        )
                        if witness is not None:
                            return result(
                                False,
                                "unordered_read_frontier",
                                (witness,),
                            )
                        witness = (
                            None
                            if following is None
                            else order_conflict((read,), following)
                        )
                        if witness is not None:
                            return result(
                                False,
                                "unordered_read_frontier",
                                (witness,),
                            )
                        record_read(
                            position, read, None if previous is None else previous[0]
                        )
    except _QueryBudgetExceeded as exc:
        return result(False, str(exc))
    return result(True)
