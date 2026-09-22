"""Source-guaranteed async accumulator order, scoped to actual accesses.

The registered WGMMA rule is deliberately narrower than general async memory:
one source operation, one aligned warpgroup and one identical register region.
It preserves source register versions, not host/actor completion ordering.
"""

from collections import defaultdict
from itertools import pairwise

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.access import OrderedAsyncAccessRelation
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface

ORDERED_WGMMA_PROTOCOL = "cuda.wgmma.same_shape_accumulator.v1"
WGMMA_ORDER_SOURCE = (
    "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html"
    "#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence"
)


def _single_warpgroup(semantic, domain):
    """Prove 128 consecutive, warpgroup-aligned physical thread coordinates."""
    if domain is None or semantic.launch is None:
        return False
    block = semantic.launch.block
    if len(block) != 3 or any(type(n) is not int or n <= 0 for n in block):
        return False
    axes = {axis.id: axis for axis in semantic.axes}
    tags = [axes[a].binding_tag for a in domain.axis_ids if a in axes]
    if len(tags) != len(domain.axis_ids) or len(set(tags)) != len(tags):
        return False
    if set(tags) - {"threadIdx.x", "threadIdx.y", "threadIdx.z"}:
        return False
    required = {"threadIdx." + d for d, n in zip("xyz", block) if n > 1}
    if not required <= set(tags):
        return False
    lanes = []
    for coordinate in domain.participating_coordinates:
        if len(coordinate) != len(tags):
            return False
        values = dict(zip(tags, coordinate))
        xyz = tuple(values.get("threadIdx." + d, 0) for d in "xyz")
        if any(type(v) is not int or not 0 <= v < n for v, n in zip(xyz, block)):
            return False
        lanes.append(xyz[0] + block[0] * (xyz[1] + block[1] * xyz[2]))
    return (
        len(lanes) == 128
        and len(set(lanes)) == 128
        and min(lanes) % 128 == 0
        and sorted(lanes) == list(range(min(lanes), min(lanes) + 128))
    )


def _operation_contract(semantic, operation, calls, accesses, buffers):
    if operation is None or operation.kind != "contraction":
        return None
    call = calls.get(operation.call_occurrence_id)
    payload = operation.primitive_payload
    if (
        call is None
        or call.resolution != "exact"
        or payload is None
        or call.operator_identity != "tl.tileop.wgmma_gemm"
        or operation.primitive_identity != call.operator_identity
        or payload.call_identity != call.operator_identity
        or payload.schema_id != "tilelang.call/tl.tileop.wgmma_gemm/v1"
    ):
        return None
    surface = resolve_call_surface(call.operator_identity)
    if (
        surface is None
        or surface.synchronization_protocol != "wgmma_submit_group"
        or call.call_surface_id != surface.surface_id
    ):
        return None
    arguments = {arg.name: arg for arg in payload.arguments}
    if len(arguments) != len(payload.arguments):
        return None
    if any(
        name not in arguments
        or type(arguments[name].literal) is not int
        or arguments[name].literal <= 0
        for name in ("m", "n", "k")
    ):
        return None
    variant = arguments.get("mma_variant")
    acc = arguments.get("accumulator")
    if (
        variant is None
        or variant.literal != "wgmma"
        or acc is None
        or acc.role not in {"write", "read_write"}
        or len(acc.semantic_fact_ids) != 1
    ):
        return None
    aid = acc.semantic_fact_ids[0]
    if aid not in operation.access_ids or aid not in accesses:
        return None
    access = accesses[aid]
    buffer = buffers[access.buffer_id]
    if buffer.scope not in {"fragment", "register", "local"}:
        return None
    # Same source call fixes the lowering shape/layout and operand types. Keep
    # its full descriptor and operand facts in the evidence signature; do not
    # equate two different source calls merely because their tile sizes match.
    operands = tuple(
        (accesses[k], buffers[accesses[k].buffer_id]) for k in operation.access_ids
    )
    signature = content_digest((operation, call, operands, semantic.annotations))
    return (
        aid,
        signature,
        (surface.surface_id, call.id, operation.id, WGMMA_ORDER_SOURCE),
    )


def build_ordered_async_relations(
    semantic, synchronization, projection, accesses, *, issue_precedes
):
    """Prove adjacent source-issue links, with transitive access-chain meaning.

    Unrecognized operations remain ordinary accesses and cannot discharge a
    conflict. The caller still validates completion ordering for every other
    access, including an intervening ordinary register read or write.
    """
    operations = {op.id: op for op in semantic.operations}
    calls = {call.id: call for call in semantic.calls}
    facts = {access.id: access for access in semantic.accesses}
    buffers = {buffer.id: buffer for buffer in semantic.buffers}
    domains = {domain.actor_id: domain for domain in synchronization.actor_domains}
    nodes = {node.id: node for node in projection.instances}
    actions = {action.id: action for action in synchronization.actions}
    action_rank = {action.id: i for i, action in enumerate(synchronization.actions)}
    contracts, group_domains, groups = {}, {}, defaultdict(list)
    for access in accesses:
        node = nodes[access.instance_id]
        action = actions.get(access.instance_id)
        if (
            access.interval_pieces
            or not node.workload_owner
            or action is None
            or action.kind != "wgmma_submit_group"
            or action.source_fact_id != node.source_fact_id
            or action.actor_id != access.actor_id
            or node.actor_id != access.actor_id
            or action.iteration_coordinates != node.iteration_coordinates
            or access.access_kind not in {"write", "read_write"}
        ):
            continue
        if node.source_fact_id not in contracts:
            contracts[node.source_fact_id] = _operation_contract(
                semantic, operations.get(node.source_fact_id), calls, facts, buffers
            )
        contract = contracts[node.source_fact_id]
        if (
            contract is None
            or access.access_id != contract[0]
            or access.buffer_id != facts[access.access_id].buffer_id
        ):
            continue
        if access.actor_id not in group_domains:
            domain = domains.get(access.actor_id)
            group_domains[access.actor_id] = (
                content_digest(domain) if _single_warpgroup(semantic, domain) else None
            )
        domain_digest = group_domains[access.actor_id]
        if domain_digest is None:
            continue
        key = (
            node.source_fact_id,
            access.actor_id,
            access.access_id,
            access.buffer_id,
            access.intervals,
            contract[1],
            domain_digest,
        )
        groups[key].append(access)
    relations = []
    for key, group in groups.items():
        group.sort(key=lambda access: action_rank[access.instance_id])
        if len({a.instance_id for a in group}) != len(group):
            raise ValueError("duplicate ordered async accumulator access")
        for before, after in pairwise(group):
            if not issue_precedes(before.instance_id, after.instance_id):
                continue
            operation_id, actor, aid, bid, intervals, signature, domain_digest = key
            relations.append(
                OrderedAsyncAccessRelation(
                    before.instance_id,
                    aid,
                    after.instance_id,
                    aid,
                    operation_id,
                    actor,
                    bid,
                    intervals,
                    signature,
                    domain_digest,
                    (*contracts[operation_id][2], *domains[actor].evidence_ids),
                )
            )
    return tuple(relations)


class OrderedAsyncAccessIndex:
    """Constant-time transitive queries within the proved access-only chains."""

    def __init__(self, relations):
        groups = defaultdict(list)
        for relation in relations:
            if (
                relation.protocol != ORDERED_WGMMA_PROTOCOL
                or relation.source_access_id != relation.target_access_id
            ):
                raise ValueError("unsupported ordered async access contract")
            key = (
                relation.source_operation_id,
                relation.actor_id,
                relation.buffer_id,
                relation.intervals,
                relation.operation_signature,
                relation.actor_domain_digest,
                relation.source_access_id,
            )
            groups[key].append(relation)
        self.positions = {}
        chain_number = 0
        for key, group in groups.items():
            successors, predecessors = {}, {}
            for relation in group:
                before, after = relation.source_instance_id, relation.target_instance_id
                if before == after or before in successors or after in predecessors:
                    raise ValueError("ordered async relation is not a unique chain")
                successors[before], predecessors[after] = after, before
            nodes = set(successors) | set(predecessors)
            visited = set()
            for start in sorted(nodes - set(predecessors)):
                current, rank = start, 0
                while current is not None:
                    index_key = (current, key[-1])
                    if index_key in self.positions:
                        raise ValueError("ordered async access has multiple owners")
                    self.positions[index_key] = (chain_number, rank, key[1:4])
                    visited.add(current)
                    rank += 1
                    current = successors.get(current)
                chain_number += 1
            if visited != nodes:
                raise ValueError("ordered async access relation contains a cycle")

    def precedes(self, before, after):
        if before.interval_pieces or after.interval_pieces:
            return False
        left = self.positions.get((before.instance_id, before.access_id))
        right = self.positions.get((after.instance_id, after.access_id))
        if left is None or right is None:
            return False
        return (
            left[0] == right[0]
            and left[1] < right[1]
            and (before.actor_id, before.buffer_id, before.intervals) == left[2]
            and (after.actor_id, after.buffer_id, after.intervals) == right[2]
        )
