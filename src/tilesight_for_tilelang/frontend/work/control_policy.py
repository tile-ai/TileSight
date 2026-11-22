"""Explicit WS coordinate bookkeeping cost policy over frozen S3/S4 facts.

This is the narrow structural subset of the predecessor's control-cost policy.
Runtime data comparisons and all ordinary-path operations retain their costs.
"""


POLICY = 'ws_coordinate_condition_cost_omitted/v1'
BOOKKEEPING_POLICY = 'ws_integer_bookkeeping_cost_omitted/v1'


def bookkeeping_operations(module):
    """Two demand slices over frozen expressions and versioned definitions.

    Only integer arithmetic demanded exclusively by addresses/protocol/control
    is eligible. Any numerical or unknown use vetoes the policy. No values,
    branch decisions or loop states are evaluated by this classification.
    """
    from collections import defaultdict
    from .integrate import number
    from ...semantics.operations import TILE_FAMILIES
    deps, parents = defaultdict(set), defaultdict(set)
    controls, numeric, unsafe = set(), set(), set()
    def edge(a, b):
        if b is None:
            unsafe.add(a)
        else:
            deps[a].add(b); parents[b].add(a)
    def integer(dtype):
        return dtype == 'bool' or dtype.startswith(('int', 'uint')) and 'x' not in dtype
    private = {ref for ref, s in module.storages.items()
               if s['scope'].startswith('local') and integer(s['dtype'])
               and len(s['shape']) == 1 and number(s['shape'][0]) == 1}
    arithmetic = {'Add','Sub','Mul','Div','FloorDiv','FloorMod','Mod','Min','Max',
                  'EQ','NE','LT','LE','GT','GE','And','Or','Not','Cast','Select',
                  'tirx.if_then_else','tir.if_then_else',
                  'tirx.bitwise_and','tirx.bitwise_or','tirx.bitwise_xor',
                  'tirx.bitwise_not','tirx.shift_left','tirx.shift_right'}
    producer = {r['result_id']: o for o in module.operations.values() if o.active for r in o.result_specs}
    for ref, expr in module.expressions.items():
        children = [r for _, r in expr.children]
        op = producer.get(ref)
        context_ref = module.expression_contexts.get(ref)
        context = module.contexts.get(context_ref)
        if expr.opcode == 'BufferLoad':
            controls.update(children)
            definitions = {d for operand in (op.operands if op else ())
                           if operand.expr_ref == ref for d in operand.definition_refs}
            if expr.storage_ref in private and definitions:
                for d in definitions:
                    edge(ref, d)
            else:
                unsafe.add(ref)
                numeric.update(definitions)
        elif expr.opcode in ('Var', 'SizeVar'):
            definition = context.lexical_env.get(expr.symbol_ref) if context else None
            if definition:
                edge(ref, definition)
            elif not context or expr.symbol_ref not in {a['axis_id'] for a in context.axes}:
                # Input scalars are immutable but arbitrary runtime tensor
                # contents must never acquire this status through a load.
                if not module.symbols.get(expr.symbol_ref, {}).get('input'):
                    unsafe.add(ref)
            if not integer(expr.dtype):
                unsafe.add(ref)
        elif expr.opcode in arithmetic or op and op.semantics['opcode'] in arithmetic:
            for child in children:
                edge(ref, child)
            if not integer(expr.dtype):
                unsafe.add(ref); numeric.update(children)
        elif expr.opcode == 'IntImm':
            pass
        elif op and op.semantics.get('thread_election'):
            # Election is a participant selector, not runtime tensor data.
            # Its unresolved winning lane must not taint a guarded definition
            # whose value is used only for coordinate bookkeeping. Mask/data
            # inputs and numerical escapes still participate in both slices.
            for child in children:
                edge(ref, child)
        else:
            unsafe.add(ref)
            semantic = op.semantics if op else {}
            tile_control = TILE_FAMILIES.get(semantic.get('opcode'), (None,))[0] in ('copy','gemm')
            if semantic.get('kind') in ('address','control','synchronization') or semantic.get('transfer') or tile_control:
                controls.update(children)
            else:
                numeric.update(children)
    for ref, definition in module.definitions.items():
        if definition.kind == 'bind' or definition.kind == 'store' and definition.symbol_ref in private:
            edge(ref, definition.rhs_ref)
        elif definition.kind in ('loop_header','loop_exit','guarded_merge','scope_exit'):
            for child in definition.input_refs:
                edge(ref, child)
            for guards, child in definition.alternatives:
                edge(ref, child)
                for guard, _ in guards:
                    controls.add(guard)
                    parents[guard].add(ref)
        else:
            unsafe.add(ref)
            if definition.rhs_ref:
                numeric.add(definition.rhs_ref)
            numeric.update(r for r in definition.input_refs if r)
    for node in module.nodes.values():
        if node.kind in ('branch','loop','while'):
            controls.update(node.expr_refs.values())
    for op in module.operations.values():
        if not op.active:
            continue
        semantic = op.semantics
        tile_control = TILE_FAMILIES.get(semantic['opcode'], (None,))[0] in ('copy','gemm')
        if semantic['kind'] in ('address','control','synchronization') or semantic.get('transfer') or tile_control:
            controls.update(p.expr_ref for p in op.operands)
        # Pointer arithmetic is control, but the content read through a tile
        # argument is numerical. Do not erase a private counter whose value
        # escapes through copy/GEMM or another effectful call.
        if semantic['opcode'] != 'buffer_load':
            operands = {p.operand_id.rsplit('/', 1)[-1]: p for p in op.operands}
            for position, mode in semantic['effects']:
                if mode not in ('read', 'read_write'):
                    continue
                operand = operands.get('address' if position in ('self','address') else 'arg:'+str(position))
                if operand is not None:
                    numeric.update(operand.definition_refs)
        if semantic['opcode'] == 'buffer_store':
            address = next((p.address.value for p in op.operands if p.role == 'address'), {}) or {}
            if address.get('storage_ref') not in private:
                numeric.update(p.expr_ref for p in op.operands if p.role == 'value_in')
    def closure(seeds, graph):
        seen, pending = set(seeds), list(seeds)
        while pending:
            for child in graph.get(pending.pop(), ()):
                if child not in seen:
                    seen.add(child); pending.append(child)
        return seen
    demanded = closure(controls, deps)
    tainted = closure(unsafe, parents)
    numerical = closure(numeric | tainted, deps)
    return {op.instance_id for op in module.operations.values() if op.active
            and module.contexts[op.execution_context_ref].ws_scope
            and op.semantics['opcode'] in arithmetic
            and op.semantics['completion'] == 'immediate' and not op.semantics['effects']
            and op.result_specs and all(integer(r['dtype']) and r['result_id'] in demanded
                                        and r['result_id'] not in numerical for r in op.result_specs)}


def coordinate_condition(module, operation):
    context = module.contexts[operation.execution_context_ref]
    if not context.ws_scope:
        return False
    node = module.nodes[operation.owner_node_ref]
    semantic = operation.semantics
    if (node.kind != 'branch' or semantic['completion'] != 'immediate' or semantic['effects']
            or node.expr_refs.get('predicate') not in {r['result_id'] for r in operation.result_specs}):
        return False
    attribution = node.attributes.get('predicate_attribution', {})
    axes = set(attribution.get('value_axis_ids', ()))
    coordinates = {a['axis_id'] for a in context.axes}
    return bool(axes and axes <= coordinates and attribution.get('complete')
                and not attribution.get('data_refs') and not attribution.get('unresolved_refs')
                and not attribution.get('recurrence_refs') and not attribution.get('numerical_memory_refs'))
