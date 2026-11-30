"""S5 pricing of pure shared-address expressions over finite U/V axes.

Reuse and immediate-offset folding are explicit cost assumptions, not IR
rewrites or claims about nvcc instruction selection. Unknown proofs retain
literal work. S6 must discard these certificates when it rebuilds a model.
"""
from collections import defaultdict
from functools import lru_cache
from math import prod

from .integrate import Integrator, number

POLICY = 'shared_address_materialization/v1'
_DIRECT = {'buffer_load', 'buffer_store', 'buffer_locator'}
_BITS = {'bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_not',
         'shift_left', 'shift_right'}


class AddressProof:
    """Pure expression dependencies and bounded static displacement, per use."""
    def __init__(self, expressions, context):
        from tilelang import tvm
        self.tvm, self.es = tvm, expressions
        self.axes = {a['axis_id']: a for a in context.axes}
        self.finite = {}
        kinds = {str(tvm.tirx.ForKind.UNROLLED), str(tvm.tirx.ForKind.VECTORIZED)}
        for aid, a in self.axes.items():
            if (a.get('source_kind') in kinds and a.get('step', 1) == 1 and
                    a['lower'].state == a['extent'].state == 'known'):
                lo, n = number(a['lower'].value), number(a['extent'].value)
                if type(lo) is int and type(n) is int and n > 0:
                    self.finite[aid] = (lo, n)
        self.deps = lru_cache(None)(self._deps)
        self.affine = lru_cache(None)(self._affine)

    def _deps(self, ref):
        e = self.es[ref]
        dt = self.tvm.DataType(e.dtype)
        if dt.lanes != 1 or not e.dtype.startswith(('int', 'uint')):
            raise ValueError('non_scalar_integer')
        if e.opcode == 'IntImm':
            return frozenset()
        if e.symbol_ref in self.axes:
            return frozenset((e.symbol_ref,))
        if e.opcode == 'Cast':
            child = self.tvm.DataType(self.es[e.children[0][1]].dtype)
            if dt.bits < child.bits or str(dt).startswith('uint') != str(child).startswith('uint'):
                raise ValueError('wrapping_cast')
        elif e.opcode not in ('Add', 'Sub', 'Mul', 'FloorDiv', 'FloorMod', 'Min', 'Max'):
            if e.opcode != 'Call' or str(getattr(e.raw.op, 'name', '')).rsplit('.', 1)[-1] not in _BITS:
                raise ValueError('data_or_unknown_expression')
        return frozenset().union(*(self.deps(c) for _, c in e.children))

    def _affine(self, ref):
        e = self.es[ref]
        dependencies = self.deps(ref)
        if e.opcode == 'IntImm':
            return {}, int(e.raw.value)
        if e.symbol_ref in self.axes:
            return {e.symbol_ref: 1}, 0
        # Expose constants inside runtime bases too. An opaque runtime Add
        # must not hide a large displacement from the immediate bound.
        if e.opcode in ('Add', 'Sub', 'Mul'):
            a, b = [self.affine(c) for _, c in e.children]
            if e.opcode == 'Mul':
                if a[0] and b[0]:
                    if not dependencies.intersection(self.finite):
                        return {'base:' + ref: 1}, 0
                    raise ValueError('coordinate_product')
                if not a[0]:
                    a, b = b, a
                return {k: v * b[1] for k, v in a[0].items()}, a[1] * b[1]
            sign = 1 if e.opcode == 'Add' else -1
            co = dict(a[0])
            for k, v in b[0].items():
                co[k] = co.get(k, 0) + sign * v
            return {k: v for k, v in co.items() if v}, a[1] + sign * b[1]
        if e.opcode == 'Cast':
            return self.affine(e.children[0][1])
        if not dependencies.intersection(self.finite):
            return {'base:' + ref: 1}, 0
        raise ValueError('non_affine_finite_offset')

    def displacement(self, ref):
        co, constant = self.affine(ref)
        lo = hi = constant
        for aid, coefficient in co.items():
            if aid in self.finite:
                start, n = self.finite[aid]
                ends = (coefficient * start, coefficient * (start + n - 1))
                lo += min(ends)
                hi += max(ends)
        return lo, hi

    def foldable(self, root, refs, width):
        # Check EVERY decomposed subexpression, not just the final sum: large
        # cancelling constants and narrowing casts cannot borrow a small bound.
        try:
            for ref in refs:
                lo, hi = self.displacement(ref)
                if not -32768 <= lo * width <= hi * width <= 32767:
                    return False
            self.affine(root)
            return True
        except ValueError:
            return False


def candidates(module):
    """Collect use certificates once; never merge operations by source name."""
    from tilelang import tvm
    es = module.expressions
    parents, users = defaultdict(list), defaultdict(list)
    for ref, e in es.items():
        for label, child in e.children:
            parents[child].append((ref, label))
    for op in module.operations.values():
        if op.active:
            for result in op.result_specs:
                users[result['result_id']].append(op.instance_id)

    @lru_cache(None)
    def descendants(ref):
        return frozenset((ref,)).union(*(descendants(c) for _, c in es[ref].children))

    roots, indexed, permitted = [], set(), set()
    for op in module.operations.values():
        if not op.active:
            continue
        for operand in op.operands:
            a = operand.address.value
            if not isinstance(a, dict) or a.get('address_space', '').split('.')[0] != 'shared':
                continue
            if op.semantics['opcode'] not in _DIRECT:
                continue
            e = es.get(operand.expr_ref)
            if operand.address.state != 'known' or e is None or e.opcode != 'BufferLoad':
                continue
            indices = [(label, ref) for label, ref in e.children if label.startswith('index:')]
            for label, ref in indices:
                refs = descendants(ref)
                indexed.update(refs)
                permitted.add((ref, operand.expr_ref, label))
                roots.append((ref, op, a, refs, len(indices) == 1))
    escaped = {ref for ref in indexed for parent, label in parents[ref]
               if parent not in indexed and (ref, parent, label) not in permitted}
    for op in module.operations.values():
        if not op.active:
            continue
        results = {v['result_id'] for v in op.result_specs}
        for operand in op.operands:
            if (operand.expr_ref in indexed and operand.address.state != 'known' and
                    not results.intersection(indexed) and not any(
                        (operand.expr_ref, parent, label) in permitted
                        for parent in results for label, _ in es[parent].children)):
                escaped.add(operand.expr_ref)

    direct = {(root, op.execution_context_ref) for root, op, _, _, _ in roots
              if op.semantics['opcode'] in ('buffer_load', 'buffer_store')}
    proposals = defaultdict(list)
    for root, access, address, refs, flat in roots:
        proof = AddressProof(es, module.contexts[access.execution_context_ref])
        # This prices the pure index expression, not storage allocation or
        # contents. Other calls using the same buffer do not invalidate it;
        # a non-address use of THIS expression does (the escape set above).
        valid = not refs.intersection(escaped)
        try:
            proof.deps(root)
        except ValueError:
            valid = False
        dtype = tvm.DataType(address['element_dtype'])
        fold = (valid and flat and (root, access.execution_context_ref) in direct and
                proof.foldable(root, refs, dtype.bits * dtype.lanes / 8))
        for ref in refs:
            for oid in users[ref]:
                proposals[oid].append(dict(valid=valid, expression_ref=ref, index_ref=root,
                    context_ref=access.execution_context_ref, storage_ref=address.get('storage_ref'),
                    proof=proof, fold=fold))
    return proposals


def apply(builder, op, profile):
    rows = builder.shared_index_candidates.get(op.instance_id, ())
    q = profile['quantity']
    if (not rows or op.semantics['kind'] != 'compute' or op.semantics.get('effects') or
            q['metric'] != 'integer_ops' or q['basis'] != 'scalar_invocation' or
            number(q['value_expr']) != 1 or profile['unresolved_fields'] or
            profile.get('grid_average')):
        return
    paid = set(profile.get('materialization', {}).get('logical_axis_ids', ()))
    domains = {d['axis_id']: d for d in profile['domains']}
    integrator = Integrator(builder.m.symbol_objects)
    factors, evidence = [], []
    for row in rows:
        if not row['valid'] or row['context_ref'] != op.execution_context_ref:
            return
        proof, ref = row['proof'], row['expression_ref']
        finite = {aid: bounds for aid, bounds in proof.finite.items() if aid in domains
                  and (number(domains[aid]['lower']), number(domains[aid]['extent'])) == bounds}
        if not finite:
            return
        deps = proof.deps(ref)
        reusable = set(finite) - deps - paid

        def independent(ids):
            return not any(integrator.uses(profile['activation_expr'], builder.m.symbol_objects[k]) for k in ids)

        factor = 1 / prod(finite[k][1] for k in reusable) if independent(reusable) else 1
        folded = False
        if row['fold'] and independent(finite):
            e = proof.es[ref]
            runtime = deps - proof.finite.keys()
            static_child = (e.opcode in ('Add', 'Sub') and any(
                not (proof.affine(c)[0].keys() - proof.finite.keys()) for _, c in e.children))
            if not runtime or static_child:
                factor, folded = 0, True
            else:
                factor = 1 / prod(finite[k][1] for k in finite.keys() - paid)
        factors.append(factor)
        evidence.append(dict(index_ref=row['index_ref'], expression_ref=ref,
            storage_ref=row['storage_ref'], context_ref=row['context_ref'],
            finite_axes=tuple((k, *v) for k, v in sorted(finite.items())),
            dependencies=tuple(sorted(deps)), reused_axes=tuple(sorted(reusable)),
            fixed_offset=folded, factor=factor))
    factor = max(factors)  # Every use must allow the reduction.
    if factor >= 1:
        return
    t = builder.q.t
    profile['shared_address_materialization'] = dict(policy=POLICY, factor=factor,
        evidence=tuple(evidence), displacement_assumption='signed_16_bit_byte_offset')
    profile.setdefault('source_integrand', profile['integrand'])
    profile['shared_address_source_integrand'] = profile['integrand']
    profile['integrand'] = builder.q.tvm.arith.Analyzer().simplify(t.Cast('float64', profile['integrand']) * factor)
    profile['assumptions'].append(POLICY)
    q['work_cost_assumptions'] = tuple(q.get('work_cost_assumptions', ())) + (POLICY,)


def discard_changed_model(profile):
    """Input formula is rebuilt by S6; an earlier use proof is not transferable."""
    if 'shared_address_materialization' not in profile:
        return profile
    result = dict(profile, quantity=dict(profile['quantity']))
    result.pop('shared_address_materialization')
    result.pop('shared_address_source_integrand', None)
    result['assumptions'] = [x for x in result.get('assumptions', ()) if x != POLICY]
    result['quantity']['work_cost_assumptions'] = tuple(
        x for x in result['quantity'].get('work_cost_assumptions', ()) if x != POLICY
    ) + ('shared_address_proof_invalidated_by_model_change',)
    return result
