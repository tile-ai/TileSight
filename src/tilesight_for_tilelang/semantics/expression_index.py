"""Consumer-neutral definition inventory. No expression is evaluated here.

Each use records references in its definition-time environment. Joins and loop
entry/body/exit records retain alternatives, including unchanged/zero-trip paths.
Memory tokens record modifications, not data producers or exact overlap.
"""

from dataclasses import replace

from .contracts import QueryCoordinate, QueryDefinition, QueryIndex, QueryReference, QueryUse, SymbolRecord
from .scope_support import defers_scope_exit


def _tir():
    from tilelang import tvm
    return tvm.tirx


def expression_children(expr):
    """Stable child paths for scalar expressions, including call annotations."""
    t = _tir()
    if isinstance(expr, t.BufferLoad):
        fields = [('index:' + str(i), x) for i, x in enumerate(expr.indices)]
        predicate = getattr(expr, 'predicate', None)
        if predicate is not None:
            fields.append(('predicate', predicate))
        return tuple(fields)
    if isinstance(expr, t.Call):
        fields = [('arg:' + str(i), x) for i, x in enumerate(expr.args)]
        def metadata(value, path):
            from tvm_ffi.container import Array, Map
            if isinstance(value, t.PrimExpr):
                fields.append((path, value))
            elif isinstance(value, (dict, Map)):
                for key in sorted(value, key=str):
                    metadata(value[key], path + '/' + str(key))
            elif isinstance(value, (tuple, list, Array)):
                for i, item in enumerate(value):
                    metadata(item, path + '/' + str(i))
        metadata(getattr(expr, 'annotations', None), 'annotation')
        return tuple(fields)
    if isinstance(expr, t.Select):
        return (('condition', expr.condition), ('true', expr.true_value), ('false', expr.false_value))
    if isinstance(expr, (t.Cast, t.Not)):
        return (('value', expr.value if isinstance(expr, t.Cast) else expr.a),)
    if hasattr(expr, 'a') and hasattr(expr, 'b'):
        return (('a', expr.a), ('b', expr.b))
    return ()


def private_cell(buffer, *, allow_local=False):
    t = _tir()
    return (str(buffer.scope()) in (('local.var', 'local') if allow_local else ('local.var',))
            and str(buffer.dtype).startswith(('int', 'uint', 'bool'))
            and all(isinstance(n, t.IntImm) and int(n) == 1 for n in buffer.shape)
            and isinstance(buffer.elem_offset, t.IntImm) and int(buffer.elem_offset) == 0)


def build_query_index(tree):
    t = _tir()
    from .operations import ADDRESS_CALLS, _op_name, pure_value_call
    symbols, ids, uses, definitions = [], {}, {}, {}
    coordinates = []
    shared_views = {}

    def sid(var, source):
        if var not in ids:
            identity = 'symbol:' + source.node_id + ':' + str(len(symbols))
            ids[var] = identity
            symbols.append(SymbolRecord(identity, var, str(var), str(var.dtype)))
        return ids[var]

    def record_use(node, operand, expression, env):
        uid = 'use:' + node.source.node_id + ':' + operand
        refs = []
        def visit(expr, path):
            if isinstance(expr, (t.Var, t.BufferLoad)):
                variable = expr if isinstance(expr, t.Var) else expr.buffer.data
                refs.append(QueryReference(uid + '/ref:' + '/'.join(path or ('root',)),
                    sid(variable, node.source), env.get(variable), path, expr,
                    'variable' if isinstance(expr, t.Var) else 'memory'))
            for key, child in expression_children(expr):
                visit(child, path + (key,))
        visit(expression, ())
        uses[uid] = QueryUse(uid, node.source, operand, expression, tuple(refs))
        return uid

    def define(node, variable, kind, *, value=None, condition=None, alternatives=(), loop=None, view=None, single_cell_write=False):
        symbol = sid(variable, node.source)
        did = 'def:' + node.source.node_id + ':' + kind + ':' + symbol
        definitions[did] = QueryDefinition(did, node.source, symbol, kind, value,
                                           condition, tuple(alternatives), loop, view, single_cell_write)
        if view is not None and str(view.scope()) in ('shared', 'shared.dyn'):
            shared_views[variable] = view
        return did

    def scan(node):
        yield node
        for _, child in node.children:
            yield from scan(child)

    def writes(node):
        return tuple(dict.fromkeys(n.attribute('buffer').data for n in scan(node) if n.kind == 'store'))

    def export(entry, end, node):
        local = {n.attribute('buffer').data for n in scan(node)
                 if n.kind == 'declaration' and type(n.statement).__name__ == 'AllocBuffer'}
        for n in scan(node):
            if n.kind == 'block':
                local.update(b.data for b in n.attribute('alloc_buffers'))
        # Effects may affect storage with no explicit store in this subtree.
        changed = set(writes(node)) | {k for k, v in end.items()
            if v != entry.get(k) and definitions[v].kind not in ('binding', 'coordinate')}
        result = dict(entry)
        for key in changed - local:
            if key in end:
                result[key] = end[key]
        return result

    def effect_keys(expression, env):
        """Follow address aliases through definition-time references, not values."""
        from .call_descriptions import CALL_DESCRIPTIONS
        found, role_keys = set(), set()
        active = set()
        def definition_handles(did, target):
            if did is None or did in active:
                return
            active.add(did)
            d = definitions[did]
            if d.value_use:
                for ref in uses[d.value_use].references:
                    if ref.kind == 'memory':
                        target.add(ref.expression.buffer.data)
                    elif str(ref.expression.dtype) == 'handle':
                        target.add(ref.expression)
                        definition_handles(ref.definition_id, target)
            for _, alternative in d.alternatives:
                definition_handles(alternative, target)
            active.remove(did)
        def handles(expr, target):
            if isinstance(expr, t.BufferLoad):
                target.add(expr.buffer.data)
            elif isinstance(expr, t.Var) and str(expr.dtype) == 'handle':
                target.add(expr)
                definition_handles(env.get(expr), target)
            for _, child in expression_children(expr):
                handles(child, target)
        def visit(expr):
            if isinstance(expr, t.Call) and not pure_value_call(_op_name(expr)):
                description = CALL_DESCRIPTIONS.get(_op_name(expr))
                if description is not None:
                    for index, role in description.access_roles:
                        if role in ('write', 'read_write', 'conditional_read_write') and index < len(expr.args):
                            handles(expr.args[index], role_keys)
                if _op_name(expr) not in ADDRESS_CALLS:
                    for _, arg in expression_children(expr):
                        # A value-only scalar argument is not a writable address.
                        if str(getattr(arg, 'dtype', '')) == 'handle':
                            handles(arg, found)
            for _, child in expression_children(expr):
                visit(child)
        visit(expression)
        # Extend shared value provenance only. Ordinary private/global and
        # supplied-input queries keep their existing handle-effect behavior.
        return found | (role_keys & shared_views.keys() & env.keys())

    def apply_effects(node, operands, entry):
        result = dict(entry)
        keys = set()
        for operand in operands:
            keys.update(effect_keys(operand, entry))
        # Deterministic IDs even when multiple storage objects are affected.
        for key in sorted(keys, key=lambda k: ids.get(k, str(k))):
            result[key] = define(node, key, 'effect', alternatives=(('before', entry.get(key)),))
        return result

    def join(node, entry, yes, no, condition, kind='join'):
        result = dict(entry)
        for key in dict.fromkeys((*writes(node), *yes, *no)):
            a, b = yes.get(key), no.get(key)
            if a != b:
                # Lexical aliases from inside an arm do not escape that arm.
                if not any(d is not None and definitions[d].kind not in ('binding', 'coordinate') for d in (a, b)):
                    continue
                result[key] = define(node, key, kind, condition=condition,
                    alternatives=(('then', a), ('else', b)))
            elif a is not None and key in entry:
                result[key] = a
        return result

    def visit(node, entry):
        end = inventory_node(node, entry)
        if defers_scope_exit(node):
            outgoing = export(entry, end, node)
            for key, tail in outgoing.items():
                if tail != entry.get(key):
                    outgoing[key] = define(node, key, 'scope_exit', alternatives=(
                        ('entry', entry.get(key)), ('body_exit', tail)))
            return outgoing
        return end

    def inventory_node(node, entry):
        env = dict(entry)
        kind = node.kind
        if kind == 'sequence':
            for _, child in node.children:
                env = visit(child, env)
            return env
        if kind == 'binding':
            var, value = node.attribute('var'), node.attribute('value')
            uid = record_use(node, 'value', value, entry)
            env = apply_effects(node, (value,), env)
            env[var] = define(node, var, 'binding', value=uid)
            if node.children:
                for _, child in node.children:
                    env = visit(child, env)
                return export(entry, env, node)
            return env
        if kind == 'store':
            stmt = node.statement
            sid(stmt.buffer.data, node.source)
            value = record_use(node, 'value', stmt.value, entry)
            operands = [stmt.value]
            for i, expr in enumerate(stmt.indices):
                record_use(node, 'index:' + str(i), expr, entry)
                operands.append(expr)
            predicate = getattr(stmt, 'predicate', None)
            pred = record_use(node, 'predicate', predicate, entry) if predicate is not None else None
            if predicate is not None:
                operands.append(predicate)
            env = apply_effects(node, operands, env)
            exact = private_cell(stmt.buffer) and all(isinstance(x, t.IntImm) and int(x) == 0 for x in stmt.indices)
            candidate = private_cell(stmt.buffer, allow_local=True) and all(
                isinstance(x, t.IntImm) and int(x) == 0 for x in stmt.indices)
            write = define(node, stmt.buffer.data, 'scalar' if exact else 'memory_write',
                           value=value, view=stmt.buffer, single_cell_write=candidate,
                           alternatives=() if exact else (('before', env.get(stmt.buffer.data)),))
            if predicate is None or isinstance(predicate, t.IntImm) and int(predicate) == 1:
                env[stmt.buffer.data] = write
            else:
                env[stmt.buffer.data] = define(node, stmt.buffer.data, 'conditional_store', condition=pred,
                    alternatives=(('then', write), ('else', entry.get(stmt.buffer.data))))
            return env
        if kind == 'branch':
            uid = record_use(node, 'condition', node.attribute('condition'), entry)
            env = apply_effects(node, (node.attribute('condition'),), env)
            arms = {role: visit(child, env) for role, child in node.children}
            return join(node, env, arms.get('then', env), arms.get('else', env), uid)
        physical = kind == 'attribute' and node.attribute('attr_key') == 'thread_extent'
        if kind == 'loop' or physical:
            var = node.attribute('loop_var') if not physical else getattr(node.attribute('node'), 'var', None)
            binding = node.attribute('node') if physical else node.attribute('thread_binding')
            domain = getattr(binding, 'dom', None)
            fields = [('minimum', domain.min if domain is not None else t.IntImm('int32', 0)),
                      ('extent', node.attribute('value'))] if physical else [
                ('minimum', node.attribute('min')), ('extent', node.attribute('extent'))]
            if domain is not None:
                fields += [('binding_minimum', domain.min), ('binding_extent', domain.extent)]
            # A header is one effect boundary. With no established operand
            # evaluation order, a possibly modified value cannot certify any
            # sibling bound. The same effect state reaches body/continuation.
            env = apply_effects(node, tuple(expr for _, expr in fields), env)
            for field, expression in fields:
                record_use(node, field, expression, env)
            loop_entry = dict(env)
            if var is not None:
                env[var] = define(node, var, 'coordinate')
                tag = str(getattr(binding, 'thread_tag', '')) or None
                coordinates.append(QueryCoordinate(sid(var, node.source), node.source,
                    'thread' if tag and tag.startswith('threadIdx.') else
                    'cta' if tag and tag.startswith('blockIdx.') else 'loop', tag))
            # Inventory the body once, then close its state boundary. This sees
            # stores AND implicit effects without a second semantic traversal.
            prior_uses, prior_defs = set(uses), set(definitions)
            for _, child in node.children:
                env = visit(child, env)
            if not physical and node.attribute('thread_binding') is None:
                outgoing = export(loop_entry, env, node)
                body_uses = tuple(k for k in uses if k not in prior_uses)
                body_defs = tuple(k for k in definitions if k not in prior_defs)
                for key, tail in outgoing.items():
                    entry_def = loop_entry.get(key)
                    if tail == entry_def:
                        continue
                    marker = define(node, key, 'loop_body', alternatives=(
                        ('entry', entry_def), ('iteration_exit', tail)), loop=node.source)
                    symbol = ids[key]
                    # Only references captured inside this loop are rebound.
                    # Aliases captured before entry retain their old definition.
                    for uid in body_uses:
                        u = uses[uid]
                        uses[uid] = replace(u, references=tuple(
                            replace(r, definition_id=marker) if r.symbol_id == symbol
                            and r.definition_id == entry_def else r for r in u.references))
                    for did in body_defs:
                        d = definitions[did]
                        if d.symbol_id == symbol:
                            definitions[did] = replace(d, alternatives=tuple(
                                (role, marker if target == entry_def else target)
                                for role, target in d.alternatives))
                    env[key] = define(node, key, 'loop_exit', alternatives=(
                        ('entry', entry_def), ('iteration_exit', tail)), loop=node.source)
            return export(entry, env, node)
        if kind == 'evaluate':
            value = node.attribute('value')
            uid = record_use(node, 'value', value, entry)
            env = apply_effects(node, (value,), env)
            if (isinstance(value, t.Call) and _op_name(value) == 'tirx.tvm_storage_sync'
                    and value.args and isinstance(value.args[0], t.StringImm)
                    and str(value.args[0].value) in ('shared', 'shared.dyn')):
                for key in tuple(env):
                    if key in shared_views:
                        env[key] = define(node, key, 'shared_publish', value=uid,
                            alternatives=(('before', env[key]),), view=shared_views[key])
            return env
        if kind == 'block_realize':
            uid = record_use(node, 'predicate', node.attribute('predicate'), entry)
            iter_values = tuple(node.attribute('iter_values'))
            for i, value in enumerate(iter_values):
                record_use(node, 'iter_value:' + str(i), value, entry)
            env = apply_effects(node, (node.attribute('predicate'), *iter_values), env)
            for _, child in node.children:
                env = visit(child, env)
            return join(node, entry, export(entry, env, node), entry, uid, 'block_join')
        if kind == 'declaration':
            buffer = node.attribute('buffer')
            sid(buffer.data, node.source)
            if type(node.statement).__name__ == 'AllocBuffer':
                env[buffer.data] = define(node, buffer.data, 'allocation', view=buffer)
        elif kind == 'block':
            for buffer in node.attribute('alloc_buffers'):
                env[buffer.data] = define(node, buffer.data, 'allocation', view=buffer)
        for _, child in node.children:
            env = visit(child, env)
        return export(entry, env, node) if node.children else env

    visit(tree, {})
    return QueryIndex(tuple(symbols), tuple(uses.values()), tuple(definitions.values()),
                      tuple(n for n in scan(tree) if n.kind == 'loop'), coordinates=tuple(coordinates))


def query_index_report(index):
    return dict(symbols=[dict(symbol_id=s.symbol_id, name=s.name, dtype=s.dtype) for s in index.symbols],
        coordinates=[dict(symbol_id=c.symbol_id, source=c.source.node_id,
                          kind=c.kind, physical_tag=c.physical_tag) for c in index.coordinates],
        definitions=[dict(definition_id=d.definition_id, source=d.source.node_id, symbol_id=d.symbol_id,
            kind=d.kind, single_cell_write=d.single_cell_write, value_use=d.value_use, condition_use=d.condition_use,
            alternatives=[dict(role=role, definition_id=did) for role, did in d.alternatives],
            target_view=None if d.target_view is None else str(d.target_view),
            loop_source=None if d.loop_source is None else d.loop_source.node_id) for d in index.definitions],
        uses=[dict(use_id=u.use_id, source=u.source.node_id, operand=u.operand, original=str(u.expression),
            references=[dict(reference_id=r.reference_id, symbol_id=r.symbol_id, definition_id=r.definition_id,
                path=list(r.path), kind=r.kind, expression=str(r.expression)) for r in u.references]) for u in index.uses])
