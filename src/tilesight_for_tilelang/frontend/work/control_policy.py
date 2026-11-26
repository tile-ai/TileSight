"""WS cost ownership over frozen S3/S4 facts, independent of value solving."""


BOOKKEEPING_POLICY = 'ws_protocol_bookkeeping_cost_omitted/v2'
CONDITION_POLICY = 'ws_condition_cost_omitted/v1'


def protocol_slot_indices(module):
    """Recognize explicit shared tile slot/barrier bindings, without querying S6.

    A tile transfer binds a barrier index and a singleton leading shared tile
    dimension to the same immutable coordinate expression. Only that storage's
    matching index is bookkeeping; the remaining address dimensions stay priced.
    Mutable load values and merely equal expression strings are not evidence.
    """
    from .integrate import number
    signatures = {}
    producers = {r['result_id']: o for o in module.operations.values() if o.active for r in o.result_specs}
    def signature(ref):
        if ref in signatures:
            return signatures[ref]
        e = module.expressions[ref]
        ctx = module.contexts.get(module.expression_contexts.get(ref))
        result = None
        if e.opcode == 'IntImm':
            value = number(e.raw)
            if value is not None:
                result = ('constant', e.dtype, value)
        elif e.opcode in ('Var', 'SizeVar'):
            if ctx and e.symbol_ref in {a['axis_id'] for a in ctx.axes}:
                result = ('axis', e.dtype, e.symbol_ref)
        elif e.opcode in ('Add', 'Sub', 'FloorMod', 'Mod', 'FloorDiv', 'Cast'):
            children = tuple(signature(r) for _, r in e.children)
            if children and all(c is not None for c in children):
                result = (e.opcode, e.dtype, children)
        signatures[ref] = result
        return result

    slots = set()
    for op in module.operations.values():
        if not op.active or not module.contexts[op.execution_context_ref].ws_scope:
            continue
        if op.semantics.get('tile_family') != 'copy':
            continue
        barriers = set()
        for p in op.operands:
            e = module.expressions[p.expr_ref]
            if p.role == 'resource' and e.opcode == 'BufferLoad' and len(e.children) == 1:
                if 'barrier' in module.storages.get(e.storage_ref, {}).get('scope', ''):
                    barriers.add(signature(e.children[0][1]))
        barriers.discard(None)
        if not barriers:
            continue
        for p in op.operands:
            e = module.expressions[p.expr_ref]
            # The region signature is (buffer locator, access mode, extents...).
            region = producers.get(p.expr_ref)
            if (p.role != 'address' or region is None
                    or region.semantics['opcode'] != 'tl.tileop.region' or len(e.children) < 4):
                continue
            locator = module.expressions[e.children[0][1]]
            storage = module.storages.get(locator.storage_ref, {})
            if (locator.opcode != 'BufferLoad' or len(locator.children) < 2
                    or not storage.get('scope', '').startswith('shared')
                    or number(module.expressions[e.children[2][1]].raw) != 1):
                continue
            key = signature(locator.children[0][1])
            if key in barriers:
                slots.add((locator.storage_ref, key))
    return {e.children[0][1] for e in module.expressions.values()
            if e.opcode == 'BufferLoad' and e.children
            and (e.storage_ref, signature(e.children[0][1])) in slots}


def work_cost_omissions(module):
    """Classify pure control expressions by use, without erasing their effects.

    Conditions need not be solvable to have no performance cost. Their loads,
    floating point computations and unknown calls retain normal semantics/costs.
    Actual address/data uses veto omission, including uses shared with a guard.
    Protocol bookkeeping additionally requires the existing provenance proof.
    """
    from collections import defaultdict
    from .integrate import number
    deps, parents = defaultdict(set), defaultdict(set)
    controls, conditions, numeric, unsafe = set(), set(), set(), set()
    slot_indices = protocol_slot_indices(module)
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
            barrier = 'barrier' in module.storages.get(expr.storage_ref, {}).get('scope', '')
            for child in children:
                (controls if barrier or child in slot_indices else numeric).add(child)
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
            opcode = op.semantics['opcode'] if op else expr.opcode
            if opcode in ('Select', 'tirx.if_then_else', 'tir.if_then_else') and len(children) == 3:
                # A data selection consumes two payloads and one control input.
                # A numerical use of its result must not price the predicate.
                conditions.add(children[0])
                parents[children[0]].add(ref)
                children = children[1:]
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
            if op is not None and (semantic.get('kind') in ('synchronization', 'address', 'control')
                                   or semantic.get('transfer') or semantic.get('tile_family')):
                # Operand roles below include protocol annotations. Do not
                # seed all Call children again as numerical inputs here.
                pass
            else:
                # Address formation, copy/GEMM inputs and unknown calls do not
                # become free merely because their consumer is in a WS scope.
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
                    # A guard controls which definition reaches us; it is not
                    # the numerical payload written by that definition.
                    parents[guard].add(ref)
        else:
            unsafe.add(ref)
            if definition.rhs_ref:
                numeric.add(definition.rhs_ref)
            numeric.update(r for r in definition.input_refs if r)
    for node in module.nodes.values():
        if node.kind in ('branch', 'while'):
            predicate = node.expr_refs.get('predicate' if node.kind == 'branch' else 'condition')
            if predicate is not None:
                conditions.add(predicate)
        elif node.kind == 'loop':
            # Loop geometry is still a work-domain input, not a branch guard.
            numeric.update(node.expr_refs.values())
    for op in module.operations.values():
        if not op.active:
            continue
        semantic = op.semantics
        if semantic['opcode'] == 'buffer_locator':
            # BufferLoad indices were classified above, including barrier slots.
            pass
        elif semantic['kind'] == 'synchronization':
            controls.update(p.expr_ref for p in op.operands)
        elif semantic['kind'] in ('address', 'control') or semantic.get('transfer') or semantic.get('tile_family'):
            for p in op.operands:
                protocol_operand = (p.role == 'resource' or p.operand_id.endswith(
                    '/annotation/tl.pipeline_mbar_phase_expr'))
                (controls if protocol_operand else numeric).add(p.expr_ref)
        # Tile contents are numerical. Do not erase a private counter whose value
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
    conditional = closure(conditions, deps)
    tainted = closure(unsafe, parents)
    numerical = closure(numeric, deps)
    protocol_unproven = closure(tainted, deps)
    eligible = [op for op in module.operations.values() if op.active
            and module.contexts[op.execution_context_ref].ws_scope
            and op.semantics['opcode'] in arithmetic
            and op.semantics['completion'] == 'immediate' and not op.semantics['effects']
            and op.result_specs and all(integer(r['dtype'])
                                        and r['result_id'] not in numerical for r in op.result_specs)]
    omissions = {}
    for op in eligible:
        if all(r['result_id'] in conditional for r in op.result_specs):
            omissions[op.instance_id] = CONDITION_POLICY
        elif all(r['result_id'] in demanded and r['result_id'] not in protocol_unproven
                 for r in op.result_specs):
            omissions[op.instance_id] = BOOKKEEPING_POLICY
    return omissions
