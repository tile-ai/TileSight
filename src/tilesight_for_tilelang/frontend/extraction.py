"""S1 inventories the original tree and expression occurrences, without evaluation."""
from copy import deepcopy
from .contracts import Expression, Node, Operand, Operation
from .semantics import call_name, describe
from .attributes import attribute_value_role


def key(obj):
    # TVM-FFI can return fresh Python wrappers for one native node. IntImm's
    # Python hash is its numeric value, so bool(1)/int32(1)/uint32(1) collide.
    native = getattr(obj, 'id_', None)
    if native is not None:
        return int(native)
    handle = getattr(obj, 'handle', None)
    if handle is not None:
        return int(handle.value)
    return (type(obj).__name__, obj)


class Extractor:
    def __init__(self, module):
        self.m = module
        self.symbol_ids = {}
        self.storage_ids = {}
        self.view_ids = {}

    def symbol(self, var):
        k = key(var)
        if k not in self.symbol_ids:
            ref = 'symbol:' + str(len(self.symbol_ids))
            self.symbol_ids[k] = ref
            self.m.symbols[ref] = dict(name=str(getattr(var, 'name', var)), dtype=str(var.dtype))
            self.m.symbol_objects[ref] = var
        return self.symbol_ids[k]

    def storage(self, buffer):
        k = key(buffer.data)
        if k not in self.storage_ids:
            ref = 'storage:' + str(len(self.storage_ids))
            self.storage_ids[k] = ref
            self.m.storages[ref] = dict(name=str(buffer.name), dtype=str(buffer.dtype),
                scope=str(buffer.scope()), shape=tuple(buffer.shape), strides=tuple(buffer.strides),
                element_offset=buffer.elem_offset, symbol_ref=self.symbol(buffer.data))
            self.m.buffer_objects[ref] = buffer
        if key(buffer) not in self.view_ids:
            view = 'view:' + str(len(self.view_ids))
            self.view_ids[key(buffer)] = view
            self.m.views[view] = dict(storage_ref=self.storage_ids[k], dtype=str(buffer.dtype),
                shape=tuple(buffer.shape), strides=tuple(buffer.strides), element_offset=buffer.elem_offset,
                scope=str(buffer.scope()))
        return self.storage_ids[k]

    def allocation(self, buffer, node):
        ref = self.storage(buffer)
        # Declaration identity is the underlying storage, never the view/name.
        # Repeated declarations of one handle retain one allocation record.
        row = dict(storage_ref=ref, owner_node_ref=node.node_id, shape=tuple(buffer.shape),
                   dtype=str(buffer.dtype), scope=str(buffer.scope()))
        existing = self.m.allocations.get(ref)
        if existing is not None:
            from tilelang import tvm
            if (existing['dtype'] != row['dtype'] or existing['scope'] != row['scope']
                    or len(existing['shape']) != len(row['shape'])
                    or not all(tvm.ir.structural_equal(a, b) for a, b in zip(existing['shape'], row['shape']))):
                existing['conflict'] = True
            return
        row['extent_refs'] = tuple(self.expression(v, node.node_id + '/allocation:' + ref + '/' + str(i),
                                                  node, runtime=False) for i, v in enumerate(buffer.shape))
        self.m.allocations[ref] = row

    def expression(self, expr, path, node, *, locator=False, guards=(), syntax=None, runtime=True):
        if syntax is not None:
            expr, path = syntax.raw, syntax.path
        if expr is None:
            return None
        ref = 'expr:' + path
        self.m.expression_origins[ref] = syntax.original if syntax is not None and syntax.original is not None else expr
        name = type(expr).__name__
        dtype = str(getattr(expr, 'dtype', ''))
        children, roles = [], {}
        semantic = dict(kind='compute', opcode=name, rule_ref='frontend-expression/v1:' + name,
                        effects=[], completion='immediate', protocol=None)
        symbol = self.symbol(expr) if name in ('Var', 'SizeVar') else None
        storage = self.storage(expr.buffer) if name == 'BufferLoad' else None

        def add(label, value, address=False, extra_guards=()):
            child = self.expression(value, path + '/' + label, node,
                                    locator=address, guards=guards + extra_guards, runtime=runtime,
                                    syntax=syntax.children.get(label) if syntax is not None else None)
            if child is not None:
                children.append((label, child))
            return child

        if name == 'Call':
            semantic, roles = describe(expr)
            lazy = call_name(expr) in ('tirx.if_then_else', 'tir.if_then_else')
            condition_ref = None
            for i, arg in enumerate(expr.args):
                extra = ((condition_ref, i == 1),) if lazy and i in (1, 2) else ()
                child = add('arg:' + str(i), arg, roles.get(i) in ('address', 'resource'), extra)
                if i == 0:
                    condition_ref = child
            # Annotations include barrier identities and transfer parameters.
            def annotation(value, label):
                if hasattr(value, 'dtype'):
                    add(label, value, label.endswith('/barrier'))
                elif hasattr(value, 'items'):
                    for k, v in sorted(value.items(), key=lambda p: str(p[0])):
                        annotation(v, label + '/' + str(k))
                elif isinstance(value, (tuple, list)) or type(value).__name__ == 'Array':
                    for i, v in enumerate(value):
                        annotation(v, label + '/' + str(i))
            annotation(getattr(expr, 'annotations', None), 'annotation')
        elif name == 'BufferLoad':
            for i, index in enumerate(expr.indices):
                add('index:' + str(i), index)
            add('predicate', getattr(expr, 'predicate', None))
            semantic.update(kind='address' if locator else 'memory',
                            opcode='buffer_locator' if locator else 'buffer_load',
                            effects=[] if locator else [('self', 'read')], completion='synchronous')
        elif name == 'Let':
            self.symbol(expr.var)
            add('value', expr.value)
            add('body', expr.body)
            semantic.update(kind='value')
        elif name == 'Select':
            add('condition', expr.condition)
            # Eager select: both operands are evaluated without local guards.
            add('true', expr.true_value)
            add('false', expr.false_value)
        elif name in ('Cast', 'Broadcast'):
            add('value', expr.value, address=locator)
            if locator:
                semantic.update(kind='address', completion='immediate')
        elif name == 'Ramp':
            add('base', expr.base)
            add('stride', expr.stride)
        elif name == 'Not':
            add('value', expr.a)
        elif hasattr(expr, 'a') and hasattr(expr, 'b'):
            add('a', expr.a)
            add('b', expr.b)
        elif name not in ('Var', 'SizeVar', 'IntImm', 'FloatImm', 'StringImm', 'int', 'float', 'str', 'bool'):
            semantic.update(kind='unknown', completion='unresolved')

        self.m.expressions[ref] = Expression(ref, name, dtype, tuple(children), expr, symbol, storage,
            self.view_ids.get(key(expr.buffer)) if name == 'BufferLoad' else None)
        if runtime and name not in ('Var', 'SizeVar', 'IntImm', 'FloatImm', 'StringImm', 'int', 'float', 'str', 'bool'):
            sid = self.m.source_digest[:16] + ':' + path
            operands = []
            for label, child in children:
                role = roles.get(int(label[4:]), 'value_in') if label.startswith('arg:') else 'value_in'
                if label.endswith('/barrier'):
                    role = 'resource'
                operands.append(Operand(sid + '/' + label, role, child,
                                        self.m.expressions[child].dtype, local_guard_refs=guards))
            if name == 'BufferLoad':
                operands.insert(0, Operand(sid + '/address', 'address', ref, dtype))
            op = Operation(sid, sid, node.node_id, semantic, operands,
                           (dict(result_id=ref, dtype=dtype),), guards)
            if (semantic.get('collective') or {}).get('operation') == 'thread_allreduce':
                scope = node
                while scope is not None and scope.attributes.get('attr_key') != 'reduce_scope':
                    scope = self.m.nodes.get(scope.parent_ref)
                reducer = scope.attributes.get('reducer') if scope is not None else None
                if reducer and len(reducer['result_refs']) == len(semantic['collective']['input_arguments']):
                    semantic['collective']['reducer_scope_ref'] = scope.node_id
                else:
                    self.m.finding('S1', 'collective_reducer_unresolved', sid,
                                   'missing_or_incompatible_reduce_scope')
            self.m.operations[sid] = op
            node.operation_refs.append(sid)
            self.m.source_operations[sid] = dict(owner_node_ref=node.node_id, expr_ref=ref,
                                                semantics=deepcopy(semantic))
            if semantic['kind'] == 'unknown':
                self.m.finding('S1', 'unknown_operation_semantics', sid, semantic['opcode'])
            if semantic.get('memory_effects_unresolved'):
                self.m.finding('S1', 'operation_memory_effects_unresolved', sid, semantic['opcode'])
        return ref

    def statement(self, stmt, path='root', parent=None, ws=False):
        from .normalization import Statement
        syntax = stmt if isinstance(stmt, Statement) else None
        if syntax is not None:
            stmt, path = syntax.raw, syntax.path
        name = type(stmt).__name__
        kinds = {'SeqStmt': 'sequence', 'For': 'loop', 'While': 'while', 'IfThenElse': 'branch',
                 'AttrStmt': 'scope', 'LetStmt': 'binding', 'Bind': 'binding',
                 'BufferStore': 'store', 'Evaluate': 'evaluate', 'AllocBuffer': 'declaration',
                 'DeclBuffer': 'declaration', 'Allocate': 'allocation', 'AssertStmt': 'assertion',
                 'SBlock': 'block', 'Block': 'block', 'SBlockRealize': 'block_realize',
                 'BlockRealize': 'block_realize'}
        marked = name == 'AttrStmt' and str(stmt.attr_key) == 'kWarpSpecializationScope'
        node = Node('node:' + path, kinds.get(name, 'unsupported'), parent, ws_scope=ws or marked, raw=stmt)
        self.m.nodes[node.node_id] = node
        if syntax is not None:
            node.attributes.update({k: v for k, v in syntax.attributes.items()
                                    if k not in ('source_call', 'result_variable')})
            if 'source_call' in syntax.attributes:
                self.m.expression_origins['expr:' + syntax.attributes['source_expression_path']] = syntax.attributes['source_call']
                node.attributes['result_symbol_ref'] = self.symbol(syntax.attributes['result_variable'])
        def ex(label, expr, locator=False, *, runtime=True):
            ref = self.expression(expr, path + '/' + label, node, locator=locator, runtime=runtime,
                                  syntax=syntax.expressions.get(label) if syntax is not None else None)
            if ref is not None:
                node.expr_refs[label] = ref
            return ref
        def child(label, body):
            if syntax is not None:
                body = syntax.children.get(label)
            if body is not None:
                c = self.statement(body, path + '/' + label, node.node_id, node.ws_scope)
                node.children.append((label, c.node_id))
        if name == 'SeqStmt':
            if syntax is not None:
                for label, body in syntax.children.items():
                    child(label, body)
            else:
                for i, s in enumerate(stmt.seq):
                    child('item:' + str(i), s)
        elif name == 'For':
            from tilelang import tvm
            node.attributes.update(axis_id=self.symbol(stmt.loop_var), source_kind=str(stmt.kind),
                                   axis_kind='logical_element' if stmt.kind in (
                                       tvm.tirx.ForKind.PARALLEL, tvm.tirx.ForKind.VECTORIZED) else 'temporal_loop',
                                   annotations={str(k): str(v) for k, v in stmt.annotations.items()})
            if getattr(stmt, 'thread_binding', None) is not None:
                tag = str(stmt.thread_binding.thread_tag)
                node.attributes.update(thread_tag=tag,
                    axis_kind='physical_thread' if tag.startswith('threadIdx') else 'CTA')
            ex('lower', stmt.min)
            ex('extent', stmt.extent)
            child('body', stmt.body)
        elif name == 'While':
            from tilelang import tvm
            axis = self.symbol(tvm.tirx.Var('while_iteration', 'int64'))
            self.m.symbols[axis]['synthetic'] = 'conditional_loop_iteration'
            node.attributes.update(axis_id=axis, axis_kind='temporal_loop', source_kind='while',
                                   condition_evaluation='entry_and_backedge', trip_count='unresolved')
            ex('condition', stmt.condition)
            child('body', stmt.body)
        elif name == 'IfThenElse':
            ex('predicate', stmt.condition)
            node.selection = 'pending'
            child('then', stmt.then_case)
            child('else', stmt.else_case)
        elif name == 'AttrStmt':
            node.attributes['attr_key'] = str(stmt.attr_key)
            role = attribute_value_role(stmt.attr_key)
            node.attributes['value_role'] = role
            if hasattr(stmt.node, 'var'):
                node.attributes.update(axis_id=self.symbol(stmt.node.var),
                                       thread_tag=str(getattr(stmt.node, 'thread_tag', '')))
            ex('value', stmt.value, runtime=role != 'metadata')
            if str(stmt.attr_key) == 'reduce_scope' and type(stmt.node).__name__ == 'CommReducer':
                reducer = stmt.node
                node.attributes['reducer'] = dict(
                    lhs_symbol_refs=[self.symbol(v) for v in reducer.lhs],
                    rhs_symbol_refs=[self.symbol(v) for v in reducer.rhs],
                    result_refs=[ex('reducer/result:' + str(i), v, runtime=False)
                                 for i, v in enumerate(reducer.result)],
                    identity_refs=[ex('reducer/identity:' + str(i), v, runtime=False)
                                   for i, v in enumerate(reducer.identity_element)])
            child('body', stmt.body)
        elif name in ('LetStmt', 'Bind'):
            node.attributes['symbol_ref'] = self.symbol(stmt.var)
            ex('value', stmt.value)
            child('body', getattr(stmt, 'body', None))
        elif name == 'BufferStore':
            from tilelang import tvm
            self.storage(stmt.buffer)
            ex('value', stmt.value)
            addr = ex('address', tvm.tirx.BufferLoad(stmt.buffer, stmt.indices), True)
            ex('predicate', getattr(stmt, 'predicate', None))
            sid = self.m.source_digest[:16] + ':' + path + '/store'
            semantics = dict(kind='memory', opcode='buffer_store', rule_ref='frontend-store/v1',
                             effects=[('address', 'write')], completion='synchronous', protocol=None)
            semantics['effect_guard_ref'] = node.expr_refs.get('predicate')
            op = Operation(sid, sid, node.node_id, semantics,
                [Operand(sid + '/' + k, 'address' if k == 'address' else 'value_in', v,
                         self.m.expressions[v].dtype) for k, v in node.expr_refs.items()], ())
            self.m.operations[sid] = op
            self.m.source_operations[sid] = dict(owner_node_ref=node.node_id, semantics=deepcopy(semantics))
            node.operation_refs.append(sid)
        elif name == 'Evaluate':
            ex('value', stmt.value)
        else:
            for label in ('condition', 'predicate'):
                ex(label, getattr(stmt, label, None))
            if hasattr(stmt, 'buffer'):
                self.storage(stmt.buffer)
            if name == 'Allocate':
                from tilelang import tvm
                scope = getattr(getattr(stmt.buffer_var, 'type_annotation', None), 'storage_scope', '')
                self.allocation(tvm.tirx.decl_buffer(tuple(stmt.extents), str(stmt.dtype),
                                                     data=stmt.buffer_var, scope=scope), node)
            for buffer in getattr(stmt, 'alloc_buffers', ()):
                self.allocation(buffer, node)
            if node.kind == 'block':
                node.attributes['iter_symbols'] = tuple(self.symbol(iv.var) for iv in stmt.iter_vars)
                cluster = (getattr(stmt, 'annotations', None) or {}).get('cluster_dims')
                if cluster is not None:
                    node.attributes['cluster_dims'] = tuple(cluster)
                initial = (getattr(stmt, 'annotations', None) or {}).get('barrier_init')
                if initial is not None:
                    node.attributes['barrier_initialization'] = tuple(
                        (self.symbol(var), tuple(counts)) for var, counts in initial.items())
            for i, val in enumerate(getattr(stmt, 'iter_values', ())):
                ex('iter:' + str(i), val)
            child('init', getattr(stmt, 'init', None))
            child('body', getattr(stmt, 'body', None))
            child('block', getattr(stmt, 'block', None))
            if node.kind == 'unsupported':
                self.m.finding('S1', 'unsupported_structure', node.node_id, name)
        return node


def extract(module, prim, *, normalized=None):
    extractor = Extractor(module)
    attrs = prim.attrs or {}
    noalias = tuple(name for name in ('tir.noalias', 'tirx.noalias')
                   if name in attrs
                   and (isinstance(attrs[name], (int, bool)) or type(attrs[name]).__name__ == 'IntImm')
                   and int(attrs[name]) == 1)
    for param in prim.params:
        module.symbols[extractor.symbol(param)]['input'] = True
    for buffer in prim.buffer_map.values():
        ref = extractor.storage(buffer)
        module.storages[ref]['input'] = True
        if noalias:
            module.storages[ref]['noalias_evidence'] = dict(
                source='PrimFunc.attrs', attributes=noalias)
        for dim in buffer.shape:
            if type(dim).__name__ in ('Var', 'SizeVar'):
                module.symbols[extractor.symbol(dim)]['input'] = True
    root = extractor.statement(normalized if normalized is not None else prim.body)
    module.root_ref = root.node_id
    for record in module.normalizations:
        branch = module.nodes[record['branch_ref']]
        record.update(condition_ref=branch.expr_refs['predicate'],
                      result_symbol_ref=branch.attributes['result_symbol_ref'],
                      arm_refs=dict(branch.children))
        module.symbols[record['result_symbol_ref']]['branch_result'] = dict(
            condition_ref=record['condition_ref'], branch_ref=record['branch_ref'])
    from .ws import identify_scopes
    identify_scopes(module)
    return module
