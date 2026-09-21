"""Explicit commit ownership on a compiler-managed tile copy."""

from tilesight_for_tilelang.contracts.schema import PrimitiveArgument


def managed_copy_arguments(annotations, literal):
    raw = annotations.get("no_implicit_async_commit_wait")
    if raw is None:
        return ()
    value = literal(raw)
    if type(value) not in (int, bool) or value not in (0, 1):
        raise ValueError("copy_commit_policy_requires_boolean_literal")
    return (
        PrimitiveArgument(
            "no_implicit_async_commit_wait",
            "synchronization_attribute",
            literal=int(value),
        ),
    )


def is_managed_async_copy(operation):
    """Identify a managed-copy request, not evidence of actual async lowering."""
    if operation is None or operation.call_identity != "tl.tileop.copy":
        return False
    payload = operation.primitive_payload
    values = (
        [
            a.literal
            for a in payload.arguments
            if a.name == "no_implicit_async_commit_wait"
        ]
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
        raise ValueError("invalid_copy_commit_policy")
    return bool(values[0])
