"""TileLang TMA annotation semantics, independent of application/kernel names."""

from tilesight_for_tilelang.contracts.schema import PrimitiveArgument


def tma_arrival_arguments(annotations, literal):
    """Preserve requested arrival/election attributes, not compiled behavior."""
    arguments = []
    leader = annotations.get("leader_scope_threads") if annotations is not None else None
    if leader is not None:
        value = literal(leader)
        if type(value) is not int or value <= 0 or value % 32:
            raise ValueError("tma_leader_scope_requires_positive_warp_multiple")
        arguments.append(PrimitiveArgument(
            "leader_scope_threads", "synchronization_attribute", literal=value))
    raw = annotations.get("emit_arrive") if annotations is not None else None
    if raw is None:
        return tuple(arguments)
    value = literal(raw)
    if type(value) not in (int, bool) or value not in (0, 1):
        raise ValueError("tma_emit_arrive_requires_boolean_literal")
    return (*arguments,
        PrimitiveArgument(
            "emit_arrive", "synchronization_attribute", literal=int(value)
        ),
    )


def tma_emits_arrival(operation):
    """Whether an arrival was requested; this does not prove an actual arrival."""
    payload = operation.primitive_payload
    values = (
        [a.literal for a in payload.arguments if a.name == "emit_arrive"]
        if payload
        else []
    )
    if not values:
        return False
    if (
        len(values) != 1
        or type(values[0]) not in (int, bool)
        or values[0] not in (0, 1)
    ):
        raise ValueError("invalid_tma_emit_arrive_contract")
    return bool(values[0])
