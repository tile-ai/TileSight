"""Exact source async-scope membership shared by action and event consumers."""

ASYNC_SCOPE_OPERATIONS = "tilelang.async_scope.operations.v1"


def async_scope_operations(semantic):
    """Return scoped operation IDs and the unsupported subset, without guessing regions.

    Only a direct, same-dtype global BufferLoad to shared BufferStore is a copy.
    Arithmetic inside an async attribute is not automatically an async copy.
    """
    operations = {o.id: o for o in semantic.operations}
    buffers = {b.id: b for b in semantic.buffers}
    accesses = {a.id: a for a in semantic.accesses}
    expressions = {e.id: e for e in semantic.expressions}
    scopes = [a for a in semantic.annotations if a.key == ASYNC_SCOPE_OPERATIONS]
    scoped = {oid for a in scopes for oid in a.target_fact_ids}
    # The pinned upstream rejects nested scopes and does not define value=0 as
    # a disable switch. Our supported source contract is non-nested literal 1.
    unsupported = {oid for a in scopes if type(a.literal) is not int or a.literal != 1
                   for oid in a.target_fact_ids}
    unsupported.update(oid for oid in scoped if sum(oid in a.target_fact_ids for a in scopes) > 1)
    for oid in scoped:
        operation = operations.get(oid)
        owned = () if operation is None else [accesses[a] for a in operation.access_ids]
        writes = [a for a in owned if a.access_kind != "read"]
        if len(writes) != 1 or writes[0].access_kind != "write":
            unsupported.add(oid)
            continue
        write = writes[0]
        value = expressions.get(write.value_root_id)
        read = accesses.get(None if value is None else value.access_leaf_id)
        if (read is None or read.access_kind != "read"
                or buffers[read.buffer_id].scope != "global"
                or buffers[write.buffer_id].scope not in {"shared", "dynamic_shared"}
                or buffers[read.buffer_id].dtype != buffers[write.buffer_id].dtype):
            unsupported.add(oid)
    return frozenset(scoped), frozenset(unsupported)
