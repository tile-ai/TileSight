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
            if d.kind in ('bind', 'store'):
                matched = True
                if d.kind == 'store':
                    from .queries.access import match
                    matched = match(query, read, module.contexts[read_cid], d.address_ref,
                                    module.contexts[d.context_ref], independent_threads=
                                    module.storages[d.symbol_ref]['scope'].startswith('shared')) if read else None
                if matched is not False:
                    if d.rhs_ref:
                        pending.append(('expr', d.rhs_ref, d.context_ref, None, None))
                    else:
                        kinds.add('unknown')
                if d.kind == 'store' and matched is not True:
                    prior = module.contexts[d.context_ref].memory_env.get(d.symbol_ref)
                    pending.append(('definition' if prior else 'no_write', prior, d.context_ref, read, read_cid))
            elif d.kind == 'effect':
                call = module.expressions.get(d.rhs_ref)
                semantic, _ = describe(call.raw) if call and call.opcode == 'Call' else ({}, {})
                if semantic.get('opcode', '').startswith('tl.atomic_') and not semantic.get('memory_effects_unresolved', True):
                    kinds.add('data')
                else:
                    kinds.add('unknown')
            elif d.kind in ('publication', 'loop_header', 'loop_exit', 'guarded_merge'):
                refs = list(d.input_refs) + [r for _, r in d.alternatives]
                pending.extend(('definition' if r else 'no_write', r, d.context_ref, read, read_cid) for r in refs)
                if not refs:
                    kinds.add('unknown')
            else:
                kinds.add('unknown')
    return kinds or {'unknown'}
