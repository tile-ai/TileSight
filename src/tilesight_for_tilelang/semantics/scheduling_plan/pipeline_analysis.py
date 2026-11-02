"""P2 scope inventory and ordinary same-round analysis; closure is separate."""
from dataclasses import replace
from .contracts import ExecutionStructure
from .pipeline_contracts import PipelineAnalysis, PipelineEndpoint, PipelineRelations, ScopeBinding
from .pipeline_selection import select_loop_scopes


def _unique(items, key, description):
    result = {}
    for item in items:
        identity = key(item)
        if identity in result:
            raise ValueError('duplicate ' + description + ': ' + str(identity))
        result[identity] = item
    return result


def analyze_pipeline_scopes(execution, *, infer=True):
    """Account for P1 instances without invoking an older semantic traversal.

    Invalid product references are implementation errors. Local semantic
    deferrals remain records and never become executable endpoints.
    """
    if not isinstance(execution, ExecutionStructure):
        raise TypeError('pipeline analysis requires ExecutionStructure')
    nodes, descendants = {}, {}

    def index(node):
        if node.node_id in nodes:
            raise ValueError('duplicate execution node: ' + node.node_id)
        nodes[node.node_id] = node
        owned = {node.node_id}
        for _, child in node.children:
            owned.update(index(child))
        descendants[node.node_id] = owned
        return owned

    index(execution.root)
    sources = _unique(execution.operations, lambda op: op.operation_id, 'source operation')
    instances = _unique(execution.instances, lambda op: op.instance_id, 'operation instance')
    scopes = _unique(execution.pipeline_scopes, lambda scope: scope.node_id, 'pipeline scope')
    identified = {key: scope for key, scope in scopes.items() if scope.status == 'identified'}
    for key, scope in identified.items():
        if key not in nodes or nodes[key].kind != 'pipeline_loop':
            raise ValueError('identified pipeline scope has no target loop: ' + key)
        if nodes[key].pipeline_id != key or nodes[key].source != scope.source:
            raise ValueError('pipeline scope identity does not match its target loop: ' + key)
    for node in nodes.values():
        if node.kind == 'pipeline_loop' and node.node_id not in identified:
            raise ValueError('target pipeline loop has no identified scope: ' + node.node_id)

    # An instance is listed exactly once at its target owner. The owner tree,
    # rather than tuple order or printed source names, establishes membership.
    memberships = {}
    for node in nodes.values():
        for identity in node.operations:
            if identity not in instances or identity in memberships:
                raise ValueError('missing or multiply-owned operation instance: ' + identity)
            if instances[identity].owner != node.node_id:
                raise ValueError('operation instance owner differs from target tree: ' + identity)
            memberships[identity] = node.node_id
    if set(memberships) != set(instances):
        raise ValueError('operation instance missing from target tree')

    by_owner = {}
    for instance in execution.instances:
        if instance.source_operation_id not in sources:
            raise ValueError('operation instance has no source operation: ' + instance.instance_id)
        if instance.disposition not in ('retained', 'deferred', 'inactive'):
            raise ValueError('unsupported instance disposition: ' + instance.disposition)
        scope = instance.pipeline_id
        if scope is not None and (scope not in identified or instance.owner not in descendants[scope]):
            raise ValueError('instance is outside its identified pipeline: ' + instance.instance_id)
        if instance.disposition == 'retained' and nodes[instance.owner].kind in ('deferred_region', 'excluded'):
            raise ValueError('retained instance belongs to a deferred owner: ' + instance.instance_id)
        by_owner.setdefault(instance.owner, []).append(instance)

    plans, bindings, claimed = [], [], set()
    for node, origin in select_loop_scopes(execution.root):
        # Loop header evaluations belong to the enclosing structure, not each
        # body execution. Keep the P1 node/instances unchanged and record the
        # distinct analysis ownership explicitly for P3.
        body_owners = descendants[node.node_id] - {node.node_id}
        body = tuple(item for owner in nodes if owner in body_owners for item in by_owner.get(owner, ()))
        headers = tuple(by_owner.get(node.node_id, ()))
        ids = {item.instance_id for item in body}
        if claimed & ids:
            raise ValueError('operation instance belongs to multiple selected loops')
        claimed.update(ids)
        retained = tuple(PipelineEndpoint(item, sources[item.source_operation_id])
                         for item in body if item.disposition == 'retained')
        deferred = tuple(item for item in body if item.disposition != 'retained')
        plans.append(PipelineRelations(node, retained, deferred,
            tuple(child for child in nodes.values() if child.node_id in body_owners
                  and child.kind == 'deferred_region'),
            tuple(issue for issue in execution.diagnostics if issue.node_id in descendants[node.node_id]),
            origin=origin, header_instances=headers))
        bindings.append(ScopeBinding(node.node_id, origin,
            tuple(item.instance_id for item in body), tuple(item.instance_id for item in headers)))
    plans = tuple(plans)
    outside = tuple(item for item in execution.instances if item.instance_id not in claimed)
    if infer and plans:
        from .pipeline_relations import analyze_same_round
        plans = tuple(replace(plan, same_round=analyze_same_round(execution, plan),
                              relation_status='partial') for plan in plans)
        from .pipeline_closure import analyze_cross_round
        plans = tuple(replace(plan, cross_round=analyze_cross_round(execution, plan)) for plan in plans)
    from .ws_dependency import analyze_ws_scope
    ws_plans = tuple(analyze_ws_scope(scope) for scope in execution.ws_scopes) if infer else ()
    return PipelineAnalysis(execution, plans,
        tuple(scope for scope in execution.pipeline_scopes if scope.status != 'identified'), outside, tuple(bindings), ws_plans)
