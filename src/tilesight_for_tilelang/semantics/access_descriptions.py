"""Structure-owned operation inventory and unsolved access operands.

This decoder never substitutes coordinates or computes workload/dependencies.
Typed expressions and original query positions remain the source of truth.
"""
from dataclasses import replace
from .contracts import AccessDescription, OperandLocation, OperationSite, WorkGuard
from .call_descriptions import CALL_DESCRIPTIONS
from .access_effects import destination_effects
from .expression_index import expression_children
from .operations import TILE_FAMILIES, ADDRESS_CALLS, _REGION_CALLS, _SYNC_CALLS, _SFU, _CUDA_CALLS, _LEAF_CALLS, _op_name


def describe_operations(root, query_index):
    from tilelang import tvm
    t = tvm.tirx
    uses = {(u.source, u.operand): u.use_id for u in query_index.uses}
    storage, views, sites = {}, {}, []

    def decode(expr, path, operand, mode):
        form, extents, paths, load, mask = 'point', (), (), expr, None
        load_path = path
        if isinstance(expr, t.Call) and _op_name(expr) in _REGION_CALLS:
            form = 'tile_region'
            if len(expr.args) >= 2:
                load = expr.args[0]
                load_path = path + ('arg:0',)
                mask = expr.args[1]
                extents = tuple(expr.args[2:])
                paths = tuple(path + (f'arg:{i}',) for i in range(2, len(expr.args)))
        elif isinstance(expr, t.Call) and _op_name(expr) == 'tl.access_ptr' and len(expr.args) == 3:
            form, load, extents = 'linear_span', expr.args[0], (expr.args[1],)
            load_path = path + ('arg:0',)
            paths = (path + ('arg:1',),)
            mask = expr.args[2]
        elif isinstance(expr, t.Call) and _op_name(expr) == 'tirx.address_of' and len(expr.args) == 1:
            load = expr.args[0]
            load_path = path + ('arg:0',)
        if not isinstance(load, t.BufferLoad):
            return AccessDescription(operand, mode, 'unknown', None, diagnostics=('region_unavailable',))
        buf = load.buffer
        sr = storage.setdefault(buf.data, 'storage:' + str(len(storage)))
        vr = views.setdefault(buf, 'view:' + str(len(views)))
        issues = []
        if form == 'point':
            extents, paths = (1,) * len(load.indices), (None,) * len(load.indices)
        if any(tvm.DataType(str(i.dtype)).lanes != 1 for i in load.indices):
            issues.append('vector_region_unavailable')
        if any(not str(i.dtype).startswith(('int', 'uint')) for i in load.indices):
            issues.append('coordinate_dtype_unavailable')
        if form == 'tile_region' and len(extents) != len(load.indices):
            issues.append('region_rank_mismatch')
        return AccessDescription(operand, mode, form, buf, sr, vr, tuple(load.indices), extents, paths,
            tuple(buf.strides), buf.elem_offset, getattr(load, 'predicate', None),
            'explicit_strides' if len(buf.strides) else 'compact', tuple(issues), mask,
            tuple(OperandLocation('value', load_path + (f'index:{i}',)) for i in range(len(load.indices))),
            OperandLocation('value', load_path + ('predicate',)) if getattr(load, 'predicate', None) is not None else None)

    def visit(node, reducer=None):
        syntax = node.syntax
        if syntax is not None and syntax.kind == 'attribute' and syntax.attribute('attr_key') == 'reduce_scope':
            reducer = syntax.attribute('node')
        if syntax is not None and node.kind in ('binding', 'evaluate', 'store'):
            use_id = uses.get((node.source, 'value'))

            def emit(expr, path, kind, name, accesses=(), guards=()):
                sites.append(OperationSite(node.source, node.occurrence, path, use_id,
                    kind, name, expr, tuple(accesses), guards, reducer))

            def scalar(expr, path, guards=()):
                if isinstance(expr, (t.IntImm, t.FloatImm, t.StringImm, t.Var)):
                    return
                if isinstance(expr, t.BufferLoad):
                    pred = getattr(expr, 'predicate', None)
                    if pred is not None:
                        guards += (WorkGuard('access_predicate', 'value', path[1:] + ('predicate',), True),)
                    emit(expr, path, 'load', 'load', (decode(expr, path[1:], 'value', 'read'),), guards)
                    return
                if isinstance(expr, t.Call):
                    name = _op_name(expr)
                    family = TILE_FAMILIES.get(name, (None,))[0]
                    desc = CALL_DESCRIPTIONS.get(name)
                    roles = {'copy': ((0, 'read'), (1, 'write')), 'gemm': ((0, 'read'), (1, 'read'), (2, 'conditional_read_write')),
                             'fill': ((0, 'write'),), 'reduce': ((0, 'read'), (1, 'conditional_read_write'))}.get(family, ())
                    if desc:
                        roles = desc.access_roles
                    accesses = [decode(expr.args[i], path[1:] + (f'arg:{i}',), f'arg:{i}', mode)
                                for i, mode in roles if i < len(expr.args)]
                    accesses = [replace(a, effects=destination_effects(name, expr.args, path, a.operand))
                                for a in accesses]
                    if desc and desc.category == 'address':
                        accesses = [decode(expr, path[1:], 'pointer', 'intent')]
                    if desc and desc.category == 'allreduce' and expr.args and isinstance(expr.args[0], t.IntImm):
                        size = int(expr.args[0])
                        if size > 0 and len(expr.args) >= 2 + 2 * size:
                            for i in range(1, size + 1):
                                scalar(expr.args[i], path + (f'arg:{i}',), guards)
                            for i in range(size + 2, size * 2 + 2):
                                dest = expr.args[i]
                                dest_path = path[1:] + (f'arg:{i}',)
                                if isinstance(dest, t.Cast):
                                    dest, dest_path = dest.value, dest_path + ('value',)
                                accesses.append(decode(dest, dest_path, f'arg:{i}', 'write'))
                    elif desc and desc.category in ('atomic_tile', 'atomic_scalar'):
                        for i in desc.value_arguments:
                            if i < len(expr.args) and (desc.category != 'atomic_tile' or accesses[0].buffer is None):
                                scalar(expr.args[i], path + (f'arg:{i}',), guards)
                    elif desc and desc.category == 'rng_init':
                        for i, arg in enumerate(expr.args[:3]):
                            scalar(arg, path + (f'arg:{i}',), guards)
                    elif family or name in _SYNC_CALLS or name in ADDRESS_CALLS or name in _LEAF_CALLS or desc and desc.category != 'external':
                        pass
                    elif name == 'tirx.if_then_else' and len(expr.args) == 3:
                        scalar(expr.args[0], path + ('arg:0',), guards)
                        for i, polarity in ((1, True), (2, False)):
                            scalar(expr.args[i], path + (f'arg:{i}',), guards + (WorkGuard('lazy_branch', 'value', path[1:] + ('arg:0',), polarity),))
                    else:
                        nested = guards if name in _SFU or name in _CUDA_CALLS else guards + (WorkGuard('unknown_call_evaluation', 'value', path[1:]),)
                        for i, arg in enumerate(expr.args): scalar(arg, path + (f'arg:{i}',), nested)
                    emit(expr, path, 'call', name, accesses, guards)
                    return
                for child, value in expression_children(expr):
                    if not child.startswith('annotation'): scalar(value, path + (child,), guards)
                emit(expr, path, 'scalar', type(expr).__name__, guards=guards)

            guards = ()
            predicate = syntax.attribute('predicate') if node.kind == 'store' else None
            if predicate is not None: guards = (WorkGuard('access_predicate', 'predicate', (), True),)
            scalar(syntax.attribute('value'), ('value',), guards)
            if node.kind == 'store':
                load = t.BufferLoad(syntax.attribute('buffer'), syntax.attribute('indices'))
                access = decode(load, (), 'destination', 'write')
                access = replace(access, predicate=predicate,
                    offset_locations=tuple(OperandLocation(f'index:{i}') for i in range(len(load.indices))),
                    predicate_location=OperandLocation('predicate') if predicate is not None else None)
                emit(syntax.attribute('value'), ('store',), 'store', 'store', (access,), guards)
        for _, child in node.children: visit(child, reducer)

    visit(root)
    return tuple(sites)


def access_inventory_report(sites):
    from ..progress import fact
    return fact([dict(source=s.source.node_id, occurrence=s.occurrence, expression_path=s.expression_path,
        use_id=s.use_id, kind=s.kind, name=s.name, reducer=s.reducer, guards=s.guards,
        accesses=[dict(operand=a.operand, mode=a.mode, form=a.form, storage_ref=a.storage_ref,
            view_ref=a.view_ref, buffer_name=None if a.buffer is None else a.buffer.name,
            dtype=None if a.buffer is None else str(a.buffer.dtype), offsets=a.offsets,
            extents=a.extents, extent_paths=a.extent_paths, strides=a.strides, layout=a.layout,
            element_offset=a.element_offset, predicate=a.predicate, access_mask=a.access_mask,
            offset_locations=a.offset_locations, predicate_location=a.predicate_location,
            diagnostics=a.diagnostics, effects=a.effects) for a in s.accesses]) for s in sites])
