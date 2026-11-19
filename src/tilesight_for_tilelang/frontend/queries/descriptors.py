"""Descriptor provenance, not simulation of encoded register bits.

The register containing a descriptor and its shared payload are distinct reads.
Keep both identities and the byte displacement. Swizzled matrix footprints stay
storage-conservative until their geometry is proved; arithmetic work does not
depend on decoding that footprint.
"""
from ..contracts import Fact
from ..semantics import describe


def descriptor_payload(q, ref, ctx):
    locator = q.address(ref, ctx)
    register = locator.value if isinstance(locator.value, dict) else {}
    storage = q.m.storages.get(register.get('storage_ref'), {})
    shape = storage.get('shape', ())
    if (storage.get('dtype') != 'uint64' or not storage.get('scope', '').startswith('local')
            or len(shape) != 1 or type(shape[0]).__name__ != 'IntImm' or int(shape[0]) != 1):
        return Fact.unresolved('wgmma_descriptor_register_unresolved', ctx.context_id,
                               dict(descriptor_source=register))
    sr = register['storage_ref']
    view = next((r for r, v in q.m.views.items() if v['storage_ref'] == sr), None)
    register = dict(register, view_ref=view, offsets=(q.t.const(0, 'int32'),),
                    extents=(q.t.const(1, 'int32'),))

    def walk(did, assumptions, seen):
        if not did or did in seen or len(seen) >= q.session.budget.definitions:
            return None
        d = q.m.definitions[did]
        seen = seen | {did}
        writer = q.session.writer_context(d.context_ref, assumptions, inherit_facts=True)
        if d.kind == 'guarded_merge':
            node = q.sources.node(did, None, assumptions)
            if len(node.edges) == 1:
                return walk(node.edges[0].ref, assumptions, seen)
            return None
        if d.kind != 'effect' or not d.rhs_ref:
            return None
        call = q.m.expressions[d.rhs_ref]
        semantic, _ = describe(call.raw) if call.opcode == 'Call' else ({}, {})
        spec = semantic.get('descriptor') or {}
        if spec.get('kind') != 'wgmma_shared':
            return None
        args = dict(call.children)
        target = q.address(args['arg:' + str(spec['destination_argument'])], writer)
        row = target.value if isinstance(target.value, dict) else {}
        offsets = row.get('offsets', ())
        if (row.get('storage_ref') != sr or target.state != 'known' or len(offsets) != 1
                or type(offsets[0]).__name__ != 'IntImm' or int(offsets[0]) != 0):
            return None
        if spec['action'] == 'initialize':
            payload = q.address(args['arg:' + str(spec['address_argument'])], writer)
            if not isinstance(payload.value, dict) or not payload.value.get('storage_ref'):
                return None
            return dict(payload=payload, byte_offset=Fact.known(q.t.const(0, 'int32')),
                        layout={str(i): q.resolve(args['arg:' + str(i)], writer) for i in (2, 3, 4)},
                        definition_refs=(did,))
        previous = walk(q.m.contexts[d.context_ref].memory_env.get(sr), writer, seen)
        if previous is None:
            return None
        offset = q.resolve(args['arg:' + str(spec['offset_argument'])], writer)
        prior = previous['byte_offset']
        total = Fact.known(q.simplify(prior.value + offset.value, writer)) if prior.state == offset.state == 'known' else Fact.unresolved('descriptor_offset_unresolved')
        return dict(previous, byte_offset=total, definition_refs=previous['definition_refs'] + (did,))

    result = walk(ctx.memory_env.get(sr), ctx, set())
    if result is None:
        return Fact.unresolved('wgmma_descriptor_source_unresolved', ctx.context_id,
                               dict(descriptor_source=register))
    payload = result['payload'].value
    # Pointer length is not a swizzled matrix's footprint. Do not expose a
    # precise scalar/contiguous access merely because its base is resolved.
    return Fact.known(dict(payload, offsets=(), extents=(), wrapper=None,
        descriptor_source=register, descriptor_payload_base=payload,
        descriptor_byte_offset=result['byte_offset'], descriptor_layout=result['layout'],
        descriptor_definition_refs=result['definition_refs'],
        footprint_precision='storage_conservative'), ctx.context_id, result['definition_refs'])


def operand_address(q, op, operand, ctx):
    matrix = op.semantics.get('matrix_instruction') or {}
    fragment = next((f for f in matrix.get('fragments', ())
                     if operand.operand_id.endswith('/arg:' + str(f['pointer_argument']))), None)
    if matrix.get('scope') != 'warpgroup' or fragment is None:
        return q.address(operand.expr_ref, ctx)
    offset_operand = next(p for p in op.operands if p.operand_id.endswith('/arg:' + str(fragment['index_argument'])))
    offset = q.resolve(offset_operand.expr_ref, ctx, 'address')
    if fragment['representation'] == 'descriptor':
        address = descriptor_payload(q, operand.expr_ref, ctx)
        if isinstance(address.value, dict) and 'descriptor_byte_offset' in address.value:
            prior = address.value['descriptor_byte_offset']
            total = Fact.known(q.simplify(prior.value + 16 * offset.value, ctx)) if prior.state == offset.state == 'known' else Fact.unresolved('descriptor_offset_unresolved')
            address.value['descriptor_byte_offset'] = total
        return address
    address = q.address(operand.expr_ref, ctx)
    if not isinstance(address.value, dict):
        return address
    row = address.value
    shape = q.m.storages.get(row.get('storage_ref'), {}).get('shape', ())
    # Per-thread register fragments are linear. The pointer offset uses the
    # allocation's element unit, not a 16-byte descriptor unit.
    m, n, k = matrix['shape']
    label = matrix['fragments'].index(fragment)
    elements = (m*k, k*n, m*n)[label]
    precision = matrix['precisions'][label]
    element_dtype = {'fp16': 'float16', 'fp32': 'float32', 'bf16': 'bfloat16'}.get(precision, precision)
    if (len(shape) == 1 and offset.state == 'known' and row.get('pointer_base')
            and elements % matrix['group_size'] == 0 and row.get('element_dtype') == element_dtype):
        view = next((r for r, v in q.m.views.items() if v['storage_ref'] == row.get('storage_ref')), None)
        return Fact.known(dict(row, view_ref=view, offsets=(offset.value,),
                               extents=(q.t.const(elements // matrix['group_size'], 'int32'),)), ctx.context_id)
    return address
