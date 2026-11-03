"""P1-owned protocol facts. Barrier storage contents are never value queries."""
from .contracts import (BarrierAddress, BarrierDeclaration, ProtocolInput,
                        ProtocolScalar)
from ...contracts import ExpressionQuery
from ...expression_index import expression_children
from ...expression_query import ExpressionResolver
from ...operations import _SYNC_CALLS
from ...scoped_context import restore_expressions
from ...ws_structure.associations import ADDRESSED_BARRIERS
from .tma_facts import prepare_tma_facts


def is_protocol_call(site):
    return (site.name in _SYNC_CALLS | ADDRESSED_BARRIERS | {'tl.tileop.wgmma_gemm'} or
            'barrier' in dict(getattr(site.expression, 'annotations', {}) or {}))


def carries_protocol_state(site):
    """Whether a call may leave protocol state for a later structural region.

    Storage sync is an arrive-and-wait rendezvous owned by its source position;
    it orders the following region structurally but does not initialize a later
    WS barrier generation.  Open arrivals/submissions keep using the existing
    incoming-protocol path.
    """
    return is_protocol_call(site) and site.name != 'tirx.tvm_storage_sync'


def prepare_protocol_inputs(scope, structure_nodes=(), query_index=None, *, compiler_layout_facts=()):
    """Bind indexed protocol operands and lexically visible declarations.

    Only captured contextual nodes and P1 instances are consumed. Identity is
    based on TVM objects, never buffer names. Paths remain query-index paths.
    """
    from tilelang import tvm
    t = tvm.tirx
    storage, views = {}, {}
    for ref in scope.barrier_references:
        if ref.arguments and isinstance(ref.arguments[0], t.BufferLoad):
            storage[ref.arguments[0].buffer.data] = scope.scope_id + ':' + ref.storage_ref

    def storage_identity(variable):
        return storage.setdefault(variable, scope.scope_id + ':protocol-storage:' + str(len(storage)))

    def identity(buffer):
        sr = storage_identity(buffer.data)
        vr = views.setdefault(buffer, scope.scope_id + ':protocol-view:' + str(len(views)))
        return sr, vr

    declarations = []
    seen = set()
    for node in structure_nodes:
        path = node.occurrence
        # Ancestors and declarations inside this WS scope are visible here;
        # sibling blocks are not. Operations retain their lexical occurrence.
        root = scope.root.occurrence
        if not (root[:len(path)] == path or path[:len(root)] == root):
            continue
        if node.syntax is None or node.syntax.kind != 'block':
            continue
        annotation = dict(node.syntax.attribute('annotations', {}) or {}).get('barrier_init')
        if annotation is None:
            continue
        for handle, counts in annotation.items():
            if not isinstance(handle, (t.Buffer, t.Var)):
                continue
            variable = handle.data if isinstance(handle, t.Buffer) else handle
            key = (path, variable)
            if key in seen:
                continue
            seen.add(key)
            sr, vr = identity(handle) if isinstance(handle, t.Buffer) else (storage_identity(variable), None)
            declarations.append(BarrierDeclaration(
                scope.scope_id + ':barrier-init:' + str(len(declarations)), sr, vr,
                path, tuple(counts)))

    resolver = ExpressionResolver(query_index) if query_index is not None else None
    results = []
    for op in scope.operations:
        expression = op.site.expression
        if not isinstance(expression, t.Call):
            continue
        annotations = dict(getattr(expression, 'annotations', {}) or {})
        addressed = op.site.name in ADDRESSED_BARRIERS
        if not is_protocol_call(op.site):
            continue
        context = restore_expressions(op.context.context.expressions)
        env = {b.variable: t.IntImm(b.variable.dtype, b.actual_value)
               for b in op.bindings if b.actual_value is not None}
        base = tuple(op.site.expression_path[1:])
        scalars, addresses, issues, resources = [], [], [], []

        def scalar(value, path):
            query = None
            result = None
            status, reasons = 'inactive', ()
            if op.activation != 'inactive':
                if resolver is None or op.site.use_id is None:
                    status, reasons = 'unresolved', ('protocol_query_unavailable',)
                    issues.append(('protocol_operand_unresolved', path, reasons))
                else:
                    query = resolver.resolve(ExpressionQuery(op.site.use_id,
                        'ws-protocol', op.site.occurrence, child_path=base + path,
                        ws_scope=op.context.context.ws_scope), context,
                        protected_coordinates=tuple(a.variable for a in op.context.context.axes),
                        assumptions=tuple(p.value for p in op.context.context.predicates))
                    status, reasons = query.status, tuple(query.reasons)
                    if status in ('constant', 'symbolic') and query.value is not None:
                        result = query.value
                        if isinstance(result, t.PrimExpr):
                            result = tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result, env))
                    else:
                        issues.append(('protocol_operand_unresolved', path, reasons))
            fact = ProtocolScalar(base + path, value, result, status, reasons, query)
            scalars.append(fact)
            return fact

        def address(value, path):
            if not isinstance(value, t.BufferLoad):
                if op.activation != 'inactive':
                    issues.append(('barrier_address_unavailable', path, ()))
                return
            sr, vr = identity(value.buffer)
            indices = tuple(scalar(x, path + ('index:' + str(i),))
                            for i, x in enumerate(value.indices))
            addresses.append((path, BarrierAddress(sr, vr, indices,
                tuple(value.buffer.strides), value.buffer.elem_offset,
                tuple(value.buffer.shape))))
            visible = [d for d in declarations if d.storage_ref == sr and
                       op.site.occurrence[:len(d.occurrence)] == d.occurrence]
            if not visible and op.activation != 'inactive':
                issues.append(('barrier_declaration_unavailable', path, ()))

        if addressed and expression.args:
            address(expression.args[0], ('arg:0',))
        if 'barrier' in annotations:
            address(annotations['barrier'], ('annotation/barrier',))
        if addressed or op.site.name in _SYNC_CALLS:
            for i, argument in enumerate(expression.args):
                if addressed and i == 0 or isinstance(argument, t.StringImm):
                    continue
                if op.site.name == 'tl.warpgroup_fence_operand' and i == 1:
                    # builtin.py emits (dtype, data_ptr, offset, num_regs).
                    # The pointer denotes storage; it is not a scalar value.
                    if isinstance(argument, t.Var) and str(argument.dtype) == 'handle':
                        resources.append((('arg:1',), storage_identity(argument), argument))
                    elif op.activation != 'inactive':
                        issues.append(('protocol_resource_unresolved', ('arg:1',), ()))
                    continue
                scalar(argument, ('arg:' + str(i),))
        # Explicit WGMMA lowering commits one group per tile GEMM. This is
        # distinct from generic GEMM, whose implementation is chosen later.
        if op.site.name == 'tl.tileop.wgmma_gemm':
            if len(expression.args) > 15:
                scalar(expression.args[15], ('arg:15',))
            elif op.activation != 'inactive':
                issues.append(('wgmma_wait_operand_missing', ('arg:15',), ()))
        # Scalar protocol annotations carry issue/count intent. Data operands
        # of copy/GEMM are deliberately not evaluated by this adapter.
        for path, value in expression_children(expression):
            if path.startswith('annotation/') and path != 'annotation/barrier':
                scalar(value, (path,))
        election, arrival_rule = prepare_tma_facts(op, compiler_layout_facts)
        results.append(ProtocolInput(op.instance_id, op.site.name, op.activation,
                                    tuple(scalars), tuple(addresses), tuple(issues), tuple(resources),
                                    int(op.site.name == 'tl.tileop.wgmma_gemm'), election, arrival_rule))
    return tuple(declarations), tuple(results)
