"""Logical scalar definition/use overlay; no evaluation or memory traffic."""
from dataclasses import dataclass

from ..contracts import OperationSite, WorkGuard
from ..expression_index import expression_children
from ..operations import _op_name
from ..issuers import context_reference
from .contracts import DependencyEndpoint, DependencyIssue


@dataclass(frozen=True)
class ScalarAccess:
    endpoint: str
    definition: str
    instance: str
    mode: str
    reference: str


def scalar_overlay(structure, endpoints, operation_id):
    index = structure.queries.index
    definitions = {d.definition_id: d for d in index.definitions}
    uses = {(u.source, u.operand): u for u in index.uses}
    issuers = {b.occurrence: b for b in structure.issuers.bindings} if structure.issuers else {}
    nodes = []

    def walk(node):
        nodes.append(node)
        for _, child in node.children:
            walk(child)
    walk(structure.normalized_root)
    output, accesses, issues, writers = list(endpoints), [], [], {}

    def endpoint(node, path, kind, expression, use_id, guards=()):
        site = OperationSite(node.source, node.occurrence, path, use_id, kind, kind, expression, guards=guards)
        identity = operation_id(site)
        issuer = issuers.get(node.occurrence)
        result = DependencyEndpoint(identity, site, node, context_reference(node.occurrence),
            issuer.issuer_ref if issuer else None, issuer.status if issuer else 'not_analyzed', ())
        output.append(result)
        return result

    for node in nodes:
        if node.kind != 'binding' or node.syntax is None:
            continue
        variable = node.syntax.attribute('var')
        if str(variable.dtype) == 'handle':
            continue  # Address aliases are not scalar register-value effects.
        definition = next((d for d in index.definitions if d.kind == 'binding' and d.source == node.source), None)
        if definition is None:
            continue
        e = endpoint(node, ('binding',), 'scalar_definition', variable, definition.value_use)
        instance = definition.definition_id + '@' + str(node.occurrence)
        accesses.append(ScalarAccess(e.endpoint_id, definition.definition_id, instance, 'write', definition.definition_id))
        writers.setdefault(definition.definition_id, []).append((node, instance))

    def guarded_use(use, path, node):
        guards = []
        expression, prefix = use.expression, ()
        for child in path:
            if type(expression).__name__ == 'Call' and _op_name(expression) == 'tirx.if_then_else' and child in ('arg:1', 'arg:2'):
                guards.append(WorkGuard('lazy_branch', use.operand, prefix + ('arg:0',), child == 'arg:1'))
            children = dict(expression_children(expression))
            expression = children.get(child)
            if expression is None:
                break
            prefix += (child,)
        for existing in endpoints:
            ep = existing.site.expression_path
            if existing.node.occurrence == node.occurrence and (use.operand, *path)[:len(ep)] == ep:
                guards.extend(existing.site.guards)
        return tuple(guards)

    for node in nodes:
      for use in (u for u in index.uses if u.source == node.source):
        for reference in use.references:
            if reference.kind != 'variable' or str(reference.expression.dtype) == 'handle':
                continue
            if any(p.startswith('annotation') for p in reference.path):
                continue  # Metadata is not an executed value read.
            definition = definitions.get(reference.definition_id)
            if definition is None or definition.kind == 'coordinate':
                continue  # Parameters/coordinates do not have an operation producer.
            supported = (node.kind in ('binding', 'evaluate', 'store') and
                         (use.operand == 'value' or node.kind == 'store' and use.operand.startswith('index:')))
            if not supported:
                issues.append(DependencyIssue('scalar_control_use_pending', node.source.node_id, (),
                    'Binding reference in ' + use.operand + ' retained; control-event projection is not implemented.'))
                continue
            if definition.kind != 'binding':
                issues.append(DependencyIssue('scalar_definition_kind_unresolved', node.source.node_id, (),
                    'Variable reference to ' + definition.kind + ' is not an ordinary binding producer.'))
                continue
            e = endpoint(node, (use.operand, *reference.path), 'scalar_use', reference.expression, use.use_id,
                         guarded_use(use, reference.path, node))
            candidates = writers.get(definition.definition_id, ())
            def common_prefix(other):
                n = 0
                for a, b in zip(other.occurrence, node.occurrence):
                    if a != b:
                        break
                    n += 1
                return n
            best = max((common_prefix(n) for n, _ in candidates), default=-1)
            selected = [(n, instance) for n, instance in candidates if common_prefix(n) == best]
            if len(selected) != 1:
                issues.append(DependencyIssue('scalar_definition_instance_unresolved', node.source.node_id,
                    (e.endpoint_id,), 'Definition identity has no unique contextual occurrence.'))
                continue
            accesses.append(ScalarAccess(e.endpoint_id, definition.definition_id, selected[0][1], 'read', reference.reference_id))
    return tuple(output), tuple(accesses), tuple(issues)
