"""S0: expose lazy expression control flow, without selecting or evaluating it.

An occurrence tree overlays the immutable middle IR. Temporary bindings are
analysis values, never buffers. Original expression paths survive extraction;
synthetic uses have separate paths so they cannot overwrite their definitions.
"""
from dataclasses import dataclass, field
from .semantics import call_name, describe
from .attributes import attribute_value_role


@dataclass
class Expr:
    raw: object
    path: str
    children: dict = field(default_factory=dict)
    original: object = None


@dataclass
class Statement:
    raw: object
    path: str
    expressions: dict = field(default_factory=dict)
    children: dict = field(default_factory=dict)
    attributes: dict = field(default_factory=dict)


class Normalizer:
    def __init__(self):
        from tilelang import tvm
        self.t, self.tvm = tvm.tirx, tvm
        self.records = []

    def children(self, expr):
        from ..semantics.expression_index import expression_children
        name = type(expr).__name__
        if name == 'Let':
            return [('value', expr.value), ('body', expr.body)]
        if name == 'Broadcast':
            return [('value', expr.value)]
        if name == 'Ramp':
            return [('base', expr.base), ('stride', expr.stride)]
        return expression_children(expr)

    def rewrite(self, expr, children):
        old = dict(self.children(expr))
        values = {k: v.raw for k, v in children.items()}
        if all(old[k].same_as(v) for k, v in values.items()):
            return expr
        # Rebuild by operand position, not native identity: one native subtree
        # can occur twice and each occurrence has its own conditional result.
        name, t = type(expr).__name__, self.t
        if name == 'Call':
            def metadata(value, path):
                if path in values:
                    return values[path]
                if hasattr(value, 'items'):
                    return {k: metadata(v, path + '/' + str(k)) for k, v in value.items()}
                if isinstance(value, (tuple, list)) or type(value).__name__ == 'Array':
                    return [metadata(v, path + '/' + str(i)) for i, v in enumerate(value)]
                return value
            return t.Call(expr.dtype, expr.op, [values['arg:' + str(i)] for i in range(len(expr.args))],
                          annotations=metadata(expr.annotations, 'annotation'), span=expr.span)
        if name == 'BufferLoad':
            return t.BufferLoad(expr.buffer, [values['index:' + str(i)] for i in range(len(expr.indices))],
                                predicate=values.get('predicate'), span=expr.span)
        if name == 'Select':
            return t.Select(values['condition'], values['true'], values['false'], span=expr.span)
        if name == 'Cast':
            return t.Cast(expr.dtype, values['value'], span=expr.span)
        if name == 'Broadcast':
            return t.Broadcast(values['value'], expr.lanes, span=expr.span)
        if name == 'Ramp':
            return t.Ramp(values['base'], values['stride'], expr.lanes, span=expr.span)
        if name == 'Not':
            return t.Not(values['value'], span=expr.span)
        if hasattr(expr, 'a') and hasattr(expr, 'b'):
            return type(expr)(values['a'], values['b'], span=expr.span)
        raise TypeError('Unsupported S0 expression reconstruction: ' + name)

    def binding(self, var, value, path):
        return Statement(self.t.Bind(var, value.raw), path,
                         {'value': value}, attributes={'s0_temporary': True})

    def sequence(self, items, path):
        if len(items) == 1:
            return items[0]
        return Statement(self.t.SeqStmt([s.raw for s in items]), path,
                         children={f'item:{i}': s for i, s in enumerate(items)})

    def freeze_value(self, expression, prefix):
        if type(expression.raw).__name__ in ('Var', 'SizeVar', 'IntImm', 'FloatImm', 'StringImm'):
            return expression
        var = self.t.Var('s0_operand', expression.raw.dtype)
        prefix.append(self.binding(var, expression, expression.path + '/s0/bind'))
        return Expr(var, expression.path + '/s0/use')

    def freeze_locator(self, expression, prefix):
        """Snapshot coordinates before later effects, without loading a locator."""
        name = type(expression.raw).__name__
        if name in ('Var', 'SizeVar', 'IntImm', 'StringImm'):
            return expression
        roles = describe(expression.raw)[1] if name == 'Call' else {}
        children = {}
        for label, child in expression.children.items():
            locator = label.startswith('annotation') or (label.startswith('arg:') and
                roles.get(int(label[4:])) in ('address', 'resource'))
            children[label] = (self.freeze_locator(child, prefix) if locator else
                               self.freeze_value(child, prefix))
        return Expr(self.rewrite(expression.raw, children), expression.path, children, expression.original)

    def unchanged(self, raw, path, original):
        """Keep per-occurrence provenance through alpha-renamed nested Lets."""
        origins = dict(self.children(original))
        return Expr(raw, path, {label: self.unchanged(child, path + '/' + label, origins[label])
                               for label, child in self.children(raw)}, original)

    def expression(self, raw, path, original=None):
        original = raw if original is None else original
        name = type(raw).__name__
        if name == 'Call' and call_name(raw) in ('tirx.if_then_else', 'tir.if_then_else'):
            condition, before = self.expression(raw.args[0], path + '/arg:0', original.args[0])
            result = self.t.Var('s0_result_' + str(len(self.records)), raw.dtype)
            record = dict(source_expression_path=path, branch_ref='node:' + path + '/s0/branch',
                          transformation='lazy_value_to_branch', result_symbol_name=str(result))
            self.records.append(record)
            arms = {}
            for i, edge in ((1, 'then'), (2, 'else')):
                value, prefix = self.expression(raw.args[i], path + '/arg:' + str(i), original.args[i])
                definition = self.binding(result, value, path + '/s0/' + edge + '/result')
                arms[edge] = self.sequence(prefix + [definition], path + '/s0/' + edge)
            branch = Statement(self.t.IfThenElse(condition.raw, self.t.Evaluate(0), self.t.Evaluate(0)),
                path + '/s0/branch', {'predicate': condition}, arms,
                {'s0_expression_branch': True, 'source_expression_path': path})
            # Keep the source call in the extraction provenance, not executable IR.
            branch.attributes['source_call'] = original
            branch.attributes['result_variable'] = result
            return Expr(result, path + '/s0/use'), before + [branch]
        if name == 'Let':
            # Alpha-renaming preserves expression-local shadowing after lifting.
            value, prefix = self.expression(raw.value, path + '/value', original.value)
            var = self.t.Var(str(raw.var) + '_s0', raw.var.dtype)
            body = self.t.stmt_functor.substitute(raw.body, {raw.var: var})
            result, suffix = self.expression(body, path + '/body', original.body)
            if prefix or suffix:
                return result, prefix + [self.binding(var, value, path + '/s0/let')] + suffix
            # Avoid changing ordinary expression Let representation at all.
            return self.unchanged(raw, path, original), []
        children, prefix = {}, []
        lowered = []
        origins = dict(self.children(original))
        for label, child in self.children(raw):
            value, before = self.expression(child, path + '/' + label, origins.get(label))
            lowered.append((label, child, value, before))
        has_control = any(before for _, _, _, before in lowered)
        roles = describe(raw)[1] if name == 'Call' else {}
        for label, child, value, before in lowered:
            prefix.extend(before)
            # Evaluate value siblings once, in source operand order. Locator
            # operands must remain addresses, rather than becoming loaded values.
            locator = label.startswith('annotation') or (label.startswith('arg:') and
                roles.get(int(label[4:])) in ('address', 'resource'))
            if has_control:
                value = self.freeze_locator(value, prefix) if locator else self.freeze_value(value, prefix)
            children[label] = value
        return Expr(self.rewrite(raw, children), path, children, original), prefix

    def statement(self, raw, path='root'):
        name = type(raw).__name__
        node, before = Statement(raw, path), []
        def ex(label, value):
            if value is not None:
                value, prefix = self.expression(value, path + '/' + label)
                if prefix:
                    # A later field's conditional effects cannot precede an
                    # earlier value/index evaluation from this statement.
                    for previous, expression in list(node.expressions.items()):
                        node.expressions[previous] = (self.freeze_locator(expression, before)
                            if previous == 'address' else self.freeze_value(expression, before))
                node.expressions[label] = value
                before.extend(prefix)
        def child(label, body):
            if body is not None:
                node.children[label] = self.statement(body, path + '/' + label)
        if name == 'SeqStmt':
            for i, stmt in enumerate(raw.seq):
                child('item:' + str(i), stmt)
        elif name == 'For':
            ex('lower', raw.min)
            ex('extent', raw.extent)
            child('body', raw.body)
        elif name == 'While':
            # The predicate is re-evaluated on each backedge. Hoisting a lazy
            # expression's prefix outside this loop would freeze its first value.
            node.expressions['condition'] = self.unchanged(raw.condition, path + '/condition', raw.condition)
            child('body', raw.body)
        elif name == 'IfThenElse':
            ex('predicate', raw.condition)
            child('then', raw.then_case)
            child('else', raw.else_case)
        elif name == 'AttrStmt':
            if attribute_value_role(raw.attr_key) == 'metadata':
                node.expressions['value'] = self.unchanged(raw.value, path + '/value', raw.value)
            else:
                ex('value', raw.value)
            child('body', raw.body)
        elif name in ('LetStmt', 'Bind'):
            ex('value', raw.value)
            child('body', getattr(raw, 'body', None))
        elif name == 'BufferStore':
            ex('value', raw.value)
            ex('address', self.t.BufferLoad(raw.buffer, raw.indices))
            ex('predicate', getattr(raw, 'predicate', None))
        elif name == 'Evaluate':
            ex('value', raw.value)
        else:
            for label in ('condition', 'predicate'):
                ex(label, getattr(raw, label, None))
            for i, value in enumerate(getattr(raw, 'iter_values', ())):
                ex('iter:' + str(i), value)
            for label in ('init', 'body', 'block'):
                child(label, getattr(raw, label, None))
        return self.sequence(before + [node], path + '/s0/sequence') if before else node


def normalize(prim):
    normalizer = Normalizer()
    root = normalizer.statement(prim.body)
    return root, normalizer.records
