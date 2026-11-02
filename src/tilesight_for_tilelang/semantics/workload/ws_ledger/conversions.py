"""Explicit numeric cost decomposition for a register-to-memory converting copy."""
from dataclasses import replace
from ...model_facts import Quantity


def converting_stores(operations, dependencies):
    # This is cost lowering, not dependency inference: the source operation's
    # start and completion map to the first and last implementation primitives.
    from ...scheduling_plan.composition.program_table.contracts import Dependency
    rows, starts, finishes, internal, records = [], {}, {}, [], []
    for op in operations:
        if op.family != 'copy' or len(op.accesses) != 2:
            rows.append(op); continue
        src, dst = op.accesses
        if src.dtype == dst.dtype or src.storage != 'register' or dst.storage not in ('smem', 'global'):
            rows.append(op); continue
        quantities = {q.metric:q.value for q in op.quantities}
        read, write = quantities.get('declared_read_bytes'), quantities.get('declared_write_bytes')
        if read is None or write is None or not src.element_bytes or not dst.element_bytes or read/src.element_bytes != write/dst.element_bytes:
            rows.append(replace(op, issues=op.issues + ('converting_copy_element_count_mismatch',))); continue
        count = read/src.element_bytes
        cast_id = op.instance_id + ':cast'
        cast = replace(op, instance_id=cast_id, family='scalar', name='cast', dtype=dst.dtype,
            quantities=(Quantity('operation_count', 'operations', count, 'conversion_elements'),),
            accesses=(), attributes=(('source_copy',op.instance_id),('input_dtype',src.dtype),('compute_dtype',dst.dtype)))
        transfer = replace(op, dtype=dst.dtype,
            accesses=(replace(src, buffer='derived:' + cast_id, view_ref='derived:' + cast_id,
                cache_identity=None, dtype=dst.dtype, element_bytes=dst.element_bytes), dst),
            quantities=tuple(replace(q,value=write) if q.metric=='declared_read_bytes' else q for q in op.quantities))
        rows.extend((cast, transfer))
        starts[op.instance_id], finishes[op.instance_id] = cast_id, op.instance_id
        internal.append(Dependency(cast_id, 'done', op.instance_id, 'start', 0))
        records.append((op.instance_id, 'cast_then_store', src.dtype, dst.dtype, count))
    def endpoint(identity, event):
        return (starts if event=='start' else finishes).get(identity, identity)
    edges = tuple(replace(e, source=endpoint(e.source,e.source_event), target=endpoint(e.target,e.target_event))
                  for e in dependencies) + tuple(internal)
    return tuple(rows), edges, tuple(records)
