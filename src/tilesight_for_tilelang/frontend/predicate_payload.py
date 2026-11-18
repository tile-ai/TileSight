"""Role-only fallback for ordinary numerical conditions, not value evaluation.

Inspect all potentially reaching payloads. Address/issuer coordinates do not
become value coordinates. A no-write predecessor is not an unknown writer.
This proves a payload role, never initialization, visibility or a static value.
Unknown effects and genuinely missing definitions still stop classification.
"""
from .semantics import describe


def payload_kinds(query, ref, ctx, budget=4096):
    module = query.m
    pending, seen, kinds = [('expr', ref, ctx.context_id, None, None)], set(), set()
    while pending:
        mode, identity, cid, read, read_cid = pending.pop()
        token = (mode, identity, cid, read, read_cid)
        if token in seen:
            continue
        seen.add(token)
        if len(seen) > budget:
            return {'unknown'}
        context = module.contexts[cid]
        if mode == 'no_write':
            kinds.add('no_write')
            continue
        if mode == 'expr':
            e = module.expressions[identity]
            if e.opcode in ('IntImm', 'FloatImm', 'StringImm'):
                kinds.add('constant')
            elif e.opcode == 'BufferLoad':
                storage = module.storages[e.storage_ref]
                if storage.get('input'):
                    kinds.add('data')
                else:
                    pending.append(('definition', context.memory_env.get(e.storage_ref), cid, identity, cid))
            elif e.symbol_ref:
                if any(a['axis_id'] == e.symbol_ref for a in context.axes):
                    kinds.add('coordinate')
                elif module.symbols.get(e.symbol_ref, {}).get('input'):
                    kinds.add('constant')
                else:
                    pending.append(('definition', context.lexical_env.get(e.symbol_ref), cid, None, None))
            elif e.opcode == 'Call':
                semantic, _ = describe(e.raw)
                if semantic.get('result_read_argument') is not None:
                    kinds.add('data')
                elif semantic.get('result_value_arguments') is not None:
                    children = dict(e.children)
                    pending.extend(('expr', children['arg:' + str(p)], cid, None, None)
                                   for p in semantic['result_value_arguments'])
                elif semantic['kind'] == 'compute' and semantic['completion'] == 'immediate':
                    pending.extend(('expr', child, cid, None, None) for _, child in e.children)
                else:
                    kinds.add('unknown')
            elif e.children:
                pending.extend(('expr', child, cid, None, None) for _, child in e.children)
            else:
                kinds.add('unknown')
        else:
            d = module.definitions.get(identity)
            if d is None:
                kinds.add('unknown')
                continue
            dmode = 'region_definition' if mode == 'region_definition' else 'definition'
            if d.kind in ('bind', 'store'):
                matched = True
                if d.kind == 'store':
                    from .queries.access import match
                    matched = match(query, read, module.contexts[read_cid], d.address_ref,
                                    module.contexts[d.context_ref], independent_threads=
                                    module.storages[d.symbol_ref]['scope'].startswith('shared')) if read and mode != 'region_definition' else None
                if matched is not False:
                    if d.rhs_ref:
                        pending.append(('expr', d.rhs_ref, d.context_ref, None, None))
                    else:
                        kinds.add('unknown')
                if d.kind == 'store' and matched is not True:
                    prior = module.contexts[d.context_ref].memory_env.get(d.symbol_ref)
                    pending.append((dmode if prior else 'no_write', prior, d.context_ref, read, read_cid))
            elif d.kind == 'effect':
                source = query.sources.node(identity, read, module.contexts[read_cid or cid],
                                            region=mode == 'region_definition')
                for edge in source.edges:
                    if not edge.expression:
                        pending.append((dmode if edge.ref else 'no_write', edge.ref,
                                        edge.context_ref or d.context_ref, read, read_cid))
                if source.kind == 'forward':
                    continue
                call = module.expressions.get(d.rhs_ref)
                semantic, _ = describe(call.raw) if call and call.opcode == 'Call' else ({}, {})
                name = semantic.get('opcode', '')
                numerical_result = (name.startswith('tl.atomic_') or
                    name in ('tl.tileop.gemm', 'tl.tileop.wgmma_gemm', 'tl.tileop.reduce',
                             'tirx.ptx_mma', 'tirx.tvm_thread_allreduce'))
                if numerical_result and not semantic.get('memory_effects_unresolved', True):
                    # A collective/matrix result is numerical data. Its input
                    # masks and coordinates remain provenance, not a range
                    # restriction on the operation consuming that result.
                    kinds.add('data' if name.startswith('tl.atomic_') else 'aggregate')
                elif name == 'tl.tileop.fill':
                    pending.append(('expr', dict(call.children)['arg:1'], d.context_ref, None, None))
                elif name == 'tl.tileop.copy':
                    # Copy transports source payloads, not only the first
                    # element at its region locator. Inspect all reaching
                    # definitions; scalar coordinate copies remain coordinates.
                    from .effects import storage_target
                    storage = storage_target(module, dict(call.children)['arg:0'])
                    if storage and module.storages[storage].get('input'):
                        kinds.add('data')
                    elif storage:
                        origin = module.contexts[d.context_ref]
                        pending.append(('region_definition', origin.memory_env.get(storage),
                                        d.context_ref, None, None))
                    else:
                        kinds.add('unknown')
                else:
                    kinds.add('unknown')
            elif d.kind in ('publication', 'loop_header', 'loop_exit', 'guarded_merge'):
                refs = list(d.input_refs) + [r for _, r in d.alternatives]
                pending.extend((dmode if r else 'no_write', r, d.context_ref, read, read_cid) for r in refs)
                if not refs:
                    kinds.add('unknown')
            else:
                kinds.add('unknown')
    return kinds or {'unknown'}
