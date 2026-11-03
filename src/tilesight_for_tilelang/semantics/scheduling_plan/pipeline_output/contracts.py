"""Final P2 products. P3 sees no source-specific solver contracts."""
from dataclasses import dataclass
from ...model_facts import Pipeline


@dataclass(frozen=True)
class PipelineFrontierEvent:
    operation_ref: str
    event: str


@dataclass(frozen=True)
class PipelineBoundary:
    entry_frontier: tuple[PipelineFrontierEvent, ...]
    exit_frontier: tuple[PipelineFrontierEvent, ...]
    entry_protocol_requirements: tuple = ()
    exit_protocol_requirements: tuple = ()


def pipeline_boundary(pipeline, *, entry_protocol=(), exit_protocol=()):
    """Build the common loop boundary from the final same-round body DAG."""
    if pipeline is None:
        return None
    members = tuple(pipeline.operations)
    local = set(members)
    constrained_starts, forwarded_completions = set(), set()
    for edge in pipeline.dependencies:
        if edge.distance != 0 or edge.source not in local or edge.target not in local:
            continue
        if edge.target_event == 'start':
            constrained_starts.add(edge.target)
        if edge.source_event == 'done':
            forwarded_completions.add(edge.source)
    return PipelineBoundary(
        tuple(PipelineFrontierEvent(identity, 'start') for identity in members
              if identity not in constrained_starts),
        tuple(PipelineFrontierEvent(identity, 'done') for identity in members
              if identity not in forwarded_completions),
        tuple(entry_protocol), tuple(exit_protocol))


@dataclass(frozen=True)
class PipelinePlan:
    scope_id: str
    boundary_ref: str
    origin: str
    header_instance_ids: tuple
    body_instance_ids: tuple
    pipeline: Pipeline | None
    trip_count: int | None
    coordinate_ref: str | None = None
    resolved_domain: tuple | None = None
    operations: tuple = ()
    external_instances: tuple = ()
    requirements: tuple = ()
    findings: object = None
    inherited_report: object = None
    prologue: Pipeline | None = None
    epilogue: Pipeline | None = None
    boundary: PipelineBoundary | None = None

    def __post_init__(self):
        if self.pipeline is None and (not self.requirements or self.trip_count is not None or
                                     self.coordinate_ref is not None or self.operations or
                                     self.prologue is not None or self.epilogue is not None):
            raise ValueError('unprojected pipeline requires findings and no executable placeholders')
        if self.pipeline is not None and self.boundary is None:
            object.__setattr__(self, 'boundary', pipeline_boundary(self.pipeline))
        if self.pipeline is None and self.boundary is not None:
            raise ValueError('unprojected pipeline cannot expose an executable boundary')
        if self.boundary is not None:
            members = set(self.pipeline.operations)
            if any(event.operation_ref not in members
                   for event in self.boundary.entry_frontier + self.boundary.exit_frontier):
                raise ValueError('pipeline boundary endpoint missing from body')


@dataclass(frozen=True)
class PipelineOutput:
    execution: object
    plans: tuple[PipelinePlan, ...] = ()
    deferred_scopes: tuple = ()
    outside_instances: tuple = ()

    @property
    def input_identity(self):
        return self.execution.input_identity

    def __post_init__(self):
        if any(not isinstance(p, PipelinePlan) for p in self.plans):
            raise TypeError('P2 output requires final PipelinePlan records')
        def walk(node):
            yield node
            for _, child in node.children:
                yield from walk(child)
        nodes = tuple(walk(self.execution.root))
        by_node = {n.node_id:n for n in nodes}
        instances = {i.instance_id:i for i in self.execution.instances}
        if len(by_node) != len(nodes) or len(instances) != len(self.execution.instances):
            raise ValueError('duplicate source inventory')
        for field in ('scope_id', 'boundary_ref'):
            if len({getattr(p, field) for p in self.plans}) != len(self.plans):
                raise ValueError('duplicate pipeline '+field)
        owned, operation_ids, pipeline_ids = set(), set(), set()
        for plan in self.plans:
            node = by_node.get(plan.boundary_ref)
            if node is None:
                raise ValueError('pipeline boundary missing from source structure')
            headers, body = set(plan.header_instance_ids), set(plan.body_instance_ids)
            original = {i for n in walk(node) for i in n.operations}
            if (len(headers) != len(plan.header_instance_ids) or len(body) != len(plan.body_instance_ids)
                    or not headers <= set(node.operations) or headers & body or
                    headers | body != original or not original <= instances.keys()):
                raise ValueError('P2 body/header binding differs from P1')
            if owned & body:
                raise ValueError('pipeline source body owned more than once')
            owned.update(body)
            if plan.pipeline is not None:
                members = set()
                for pipeline in (plan.prologue, plan.pipeline, plan.epilogue):
                    if pipeline is None:
                        continue
                    local = set(pipeline.operations)
                    if pipeline.pipeline_id in pipeline_ids or len(local) != len(pipeline.operations) or operation_ids & local:
                        raise ValueError('duplicate pipeline or execution operation identity')
                    pipeline_ids.add(pipeline.pipeline_id)
                    operation_ids.update(local)
                    members.update(local)
                    if any(e.source not in local or e.target not in local for e in pipeline.dependencies):
                        raise ValueError('pipeline dependency endpoint missing')
                bound = [o.instance_id for o in plan.operations]
                if len(set(bound)) != len(bound) or not set(bound) <= members:
                    raise ValueError('duplicate or unowned bound operation')
        outside = [i.instance_id for i in self.outside_instances]
        if len(set(outside)) != len(outside) or set(outside) != instances.keys() - owned:
            raise ValueError('P2 output outside inventory disagrees with scope ownership')
