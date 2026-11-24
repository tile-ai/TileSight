"""Common cost implementations; source effects and provenance remain explicit."""
from dataclasses import replace

from ....model_facts import Access, Dependency, Quantity


def _register(access, identity, mode):
    return replace(access, buffer='derived:' + identity, view_ref='derived:' + identity,
                   storage='register', mode=mode, cache_identity=None, projection=None,
                   issues=(), assumptions=())


def decompose_operations(operations, dependencies):
    """Expand supported costs once, retaining original done IDs and edge distances."""
    rows, starts, links, records = [], {}, [], []
    reserved = {o.instance_id for o in operations}
    for op in operations:
        implementation, policy = None, None
        if op.disposition == 'inactive':
            rows.append(op)
            continue
        quantities = {q.metric: q for q in op.quantities}
        if (op.family == 'scan' and all(k in quantities and quantities[k].value == 0
                for k in ('implementation_add_count', 'declared_read_bytes', 'declared_write_bytes'))):
            rows.append(replace(op, family='control', attributes=op.attributes +
                (('implementation_source', op.instance_id), ('cost_approximation', 'empty_scan_zero_work'))))
            records.append((op.instance_id, op.source_id, 'empty_scan_zero_work', (op.instance_id,)))
            continue

        def derived(suffix, family, name, accesses, work, dtype=None):
            identity = op.instance_id + suffix
            if suffix and identity in reserved:
                raise ValueError('implementation operation ID collision: ' + identity)
            if suffix:
                reserved.add(identity)
            return replace(op, instance_id=identity, family=family, name=name,
                           dtype=dtype or op.dtype, accesses=tuple(accesses), quantities=tuple(work),
                           attributes=op.attributes + (('implementation_source', op.instance_id),
                                                       ('cost_approximation', policy or 'copy_via_register')))

        if op.family == 'collective_work' and not op.issues:
            # S7 already detached each S5 quantity with its cost disposition.
            # These are serial cost components, not a new shuffle/sync graph.
            # Preserve the original completion ID and remap start endpoints
            # using the same machinery as other compound cost implementations.
            policy = 'hardware_collective_serial_cost_components_no_internal_sync'
            components = []
            for i, part in enumerate(dict(op.attributes)['cost_components']):
                part = dict(part)
                dtype = part['dtype']
                if part['kind'] == 'compute':
                    row = derived(':collective:' + str(i), 'scalar', part['op_class'], (),
                        (Quantity('operation_count', 'operations', part['count'], 'closed_tile'),), dtype)
                else:
                    read = part['direction'] == 'read_bytes'
                    access = Access('collective-staging:' + op.source_id, 'smem',
                                    'read' if read else 'write', dtype, (), (), ())
                    row = derived(':collective:' + str(i), 'scalar', 'load' if read else 'store',
                        (access,), (Quantity(part['direction'], 'bytes', part['bytes'], 'closed_tile'),), dtype)
                row = replace(row, attributes=row.attributes + (
                    ('cost_component_profile', part['profile_ref']),
                    ('cost_component_index', part.get('component_index'))))
                components.append(row)
            if components:
                components[-1] = replace(components[-1], instance_id=op.instance_id)
                implementation = tuple(components)
            else:
                # A one-lane reduction can have no arithmetic/shared work.
                implementation = (derived('', 'control', 'collective_value_endpoint', (), ()),)
        elif (dict(op.attributes).get('cost_implementation') == 'w4a16_dequant_word/source_invocation/v1'
                and all(k in quantities for k in ('integer_ops', 'flops', 'select_count'))):
            policy = 'w4a16_dequant_word/source_invocation/v1'
            # S5 supplied the complete amounts. This is only cost translation;
            # no invocation/participant recounting and no cross-call CSE.
            components = []
            for suffix, name, metric, dtype in ((':bits', 'bitwise_and', 'integer_ops', 'uint32'),
                    (':subtract', 'sub', 'flops', 'float16'), ('', 'select', 'select_count', 'float16')):
                count = quantities[metric]
                work = (replace(count, metric='operation_count', unit='operations'),)
                if metric == 'flops':
                    work += (count,)
                row = derived(suffix, 'scalar', name, (), work, dtype)
                attrs = dict(row.attributes)
                attrs.update(input_dtype=dtype, compute_dtype=dtype)
                components.append(replace(row, attributes=tuple(attrs.items())))
            implementation = tuple(components)
        elif (op.family == 'copy' and len(op.accesses) == 2 and
                op.accesses[0].storage == 'global' and
                (op.accesses[1].storage == 'global' or
                 (op.accesses[1].storage == 'smem' and op.accesses[0].dtype != op.accesses[1].dtype))):
            src, dst = op.accesses
            if all(k in quantities for k in ('declared_read_bytes', 'declared_write_bytes')):
                read, write = quantities['declared_read_bytes'], quantities['declared_write_bytes']
                register = _register(src, op.instance_id + ':load', 'write')
                load = derived(':load', 'copy', 'load', (src, register),
                               (read, replace(read, metric='declared_write_bytes')), src.dtype)
                store = derived('', 'copy', 'store', (replace(register, mode='read'), dst),
                                (read, write), dst.dtype)
                implementation = (load, store)
        elif (op.family == 'reduction' and op.name in ('absmax', 'abssum') and
                len(op.accesses) == 2 and all(a.storage == 'register' for a in op.accesses) and
                'abs_count' in quantities and 'combine_count' in quantities):
            # Counts are already closed/scaled upstream.  This is a cost
            # implementation, not another workload or participation analysis.
            policy = 'absolute_reduction_via_abs'
            src, dst = op.accesses
            intermediate = _register(src, op.instance_id + ':abs', 'write')
            absolute = derived(':abs', 'scalar', 'abs', (src, intermediate),
                (replace(quantities['abs_count'], metric='operation_count'),), src.dtype)
            reduction = derived('', 'reduction', 'max' if op.name == 'absmax' else 'sum',
                (replace(intermediate, mode='read'), dst),
                tuple(q for q in op.quantities if q.metric in ('combine_count', 'flops')))
            implementation = (absolute, reduction)
        elif op.family in ('atomic_scalar', 'atomic_tile', 'scan'):
            atomic = op.family.startswith('atomic')
            known_atomic = op.name in ('tl.atomic_add_elem_op', 'tl.atomic_add_ret_elem_op',
                                      'tl.tileop.atomicadd', 'tl.atomic_max_elem_op')
            count_key = 'atomic_update_count' if atomic else 'implementation_add_count'
            if count_key in quantities and (not atomic or known_atomic):
                count = quantities[count_key]
                target = next((a for a in op.accesses if 'write' in a.mode), None)
                source = next((a for a in op.accesses if a.mode == 'read'), None)
                if target is not None and target.storage in ('smem', 'global'):
                    policy = ('atomic_rmw_no_contention' if atomic else
                              'segmented_scan_memory_arithmetic_only')
                    writes = [q for q in op.quantities if q.metric == 'declared_write_bytes']
                    target_reads = [q for q in op.quantities if q.metric == 'declared_read_bytes'
                                    and (not atomic or q.buffer == count.buffer)]
                    # Buffer identity, rather than metric alone, distinguishes
                    # atomic-tile update operands from the destination RMW read.
                    if len(writes) == 1 and len(target_reads) == 1:
                        read_access = target if atomic else source
                        if read_access is not None:
                            loads = [derived(':read', 'scalar', 'load',
                                (replace(read_access, mode='read'),),
                                (replace(target_reads[0], metric='read_bytes'),), read_access.dtype)]
                            if atomic and source is not None and source.storage in ('smem', 'global'):
                                operand_reads = [q for q in op.quantities
                                    if q.metric == 'declared_read_bytes' and q.buffer != count.buffer]
                                if len(operand_reads) != 1:
                                    rows.append(op)
                                    continue
                                loads.append(derived(':operand_read', 'scalar', 'load', (source,),
                                    (replace(operand_reads[0], metric='read_bytes'),), source.dtype))
                            work = [replace(count, metric='operation_count')]
                            if target.dtype.startswith(('float', 'bfloat')):
                                work.append(replace(count, metric='flops', unit='flops'))
                            compute = derived(':update', 'scalar',
                                'max' if op.name == 'tl.atomic_max_elem_op' else 'add', (), work, target.dtype)
                            store = derived('', 'scalar', 'store', (replace(target, mode='write'),),
                                (replace(writes[0], metric='write_bytes'),), target.dtype)
                            implementation = (*loads, compute, store)
        if implementation is None:
            rows.append(op)
            continue
        rows.extend(implementation)
        starts[op.instance_id] = implementation[0].instance_id
        links.extend(Dependency(a.instance_id, 'done', b.instance_id, 'start', 0)
                     for a, b in zip(implementation, implementation[1:]))
        records.append((op.instance_id, op.source_id, policy or 'copy_via_register',
                        tuple(o.instance_id for o in implementation)))
    def endpoint(identity, event):
        return starts.get(identity, identity) if event == 'start' else identity
    edges = tuple(replace(e, source=endpoint(e.source, e.source_event),
                          target=endpoint(e.target, e.target_event)) for e in dependencies)
    return tuple(rows), tuple(dict.fromkeys((*edges, *links))), tuple(records)
