"""Explicit pricing approximation for statically located private elements.

Consume S4 storage, expression-use and loop facts. No CUDA inspection, loop
execution, register-allocation prediction, or operator-name special cases.
"""
from .integrate import number

POLICY = 'static_private_element_index/v1'
_DIRECT = frozenset(('buffer_load', 'buffer_store', 'buffer_locator'))
_PURE = frozenset(('IntImm', 'Add', 'Sub', 'Mul', 'Cast', 'Min', 'Max'))


def candidates(module):
    from tilelang import tvm
    kinds = {str(tvm.tirx.ForKind.UNROLLED), str(tvm.tirx.ForKind.VECTORIZED)}
    roots, escaped = {}, set()
    for op in module.operations.values():
        if not op.active:
            continue
        for operand in op.operands:
            fact = operand.address
            # Partial address facts can still establish escape, even when they
            # cannot establish a statically located direct access.
            address = fact.value if isinstance(fact.value, dict) else {}
            storage = address.get('storage_ref')
            if address.get('address_space') != 'local' or not storage:
                continue
            if op.semantics['opcode'] not in _DIRECT:
                escaped.add(storage)
            expr = module.expressions.get(operand.expr_ref)
            if fact.state == 'known' and expr is not None and expr.opcode == 'BufferLoad':
                for label, ref in expr.children:
                    if label.startswith('index:'):
                        roots[(ref, op.execution_context_ref)] = storage
    eligible = {}
    for (root, context), storage in roots.items():
        if storage in escaped:
            continue
        ctx = module.contexts[context]
        axes = {a['axis_id'] for a in ctx.axes if a.get('source_kind') in kinds
                and a['lower'].state == a['extent'].state == 'known'
                and isinstance(number(a['lower'].value), int)
                and isinstance(number(a['extent'].value), int)
                and number(a['extent'].value) > 0}
        seen = set()

        def static(ref):
            if ref in seen or len(seen) >= 128:
                return False
            seen.add(ref)
            e = module.expressions[ref]
            dtype = tvm.DataType(e.dtype)
            if dtype.lanes != 1 or not e.dtype.startswith(('int', 'uint')):
                return False
            if e.symbol_ref:
                return e.symbol_ref in axes
            return e.opcode in _PURE and all(static(child) for _, child in e.children)

        if static(root):
            proof = dict(policy=POLICY, index_ref=root, storage_ref=storage,
                         context_ref=context, coordinate_ids=tuple(sorted(axes)),
                         proof_refs=tuple(sorted(seen)),
                         proof='direct_private_index_constants_and_finite_unrolled_or_vector_axes')
            for ref in seen:
                eligible[ref] = proof
    return {op.instance_id: eligible[result['result_id']]
            for op in module.operations.values() if op.active
            for result in op.result_specs if result['result_id'] in eligible}


def apply(builder, op, profile):
    proof = builder.static_index_candidates.get(op.instance_id)
    q = profile['quantity']
    if (proof is None or op.semantics['kind'] != 'compute' or op.semantics.get('effects')
            or q['metric'] != 'integer_ops' or q['basis'] != 'scalar_invocation'
            or number(q['value_expr']) != 1 or profile['unresolved_fields']):
        return False
    profile['materialization'] = dict(proof, operand_refs=tuple(p.expr_ref for p in op.operands))
    profile['source_integrand'] = profile['integrand']
    profile['integrand'] = builder.q.t.const(0, str(profile['integrand'].dtype))
    profile['assumptions'].append(POLICY)
    q['work_cost_assumptions'] = tuple(q.get('work_cost_assumptions', ())) + (POLICY,)
    return True


def discard_changed_model(profile):
    """S6 supplies a rebuilt unpriced formula: never reuse S4's static proof."""
    result = dict(profile, quantity=dict(profile['quantity']))
    result.pop('materialization', None)
    result['assumptions'] = [x for x in result.get('assumptions', ()) if x != POLICY]
    result['quantity']['work_cost_assumptions'] = tuple(
        x for x in result['quantity'].get('work_cost_assumptions', ()) if x != POLICY
    ) + ('static_private_index_proof_invalidated_by_model_change',)
    return result
