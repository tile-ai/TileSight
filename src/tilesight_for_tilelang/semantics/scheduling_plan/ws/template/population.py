"""Read P1 population facts without cloning task operation trees."""
from .contracts import OwnerDomain, SerialCoordinate, Component, Population


def describe_population(scope):
    root = scope.scope_id + ':owner:root'
    owners = [OwnerDomain(root, None, ((),))]
    roles, owners_by_role = {}, {}
    issues = []
    for candidate in scope.persistent_candidates:
        domains = {d.role_ref:d for d in candidate.domains}
        for role in candidate.roles:
            if role.role_ref in roles:
                issues.append((role.role_ref, 'task_owner_role_repeated'))
                continue
            roles[role.role_ref] = role
            domain = domains.get(role.role_ref)
            if domain is None or domain.status != 'complete':
                issues.append((role.role_ref, 'task_owner_domain_unresolved'))
            records = () if domain is None or domain.status != 'complete' else getattr(domain, 'axis_populations', ())
            parent = root
            parent_coordinates = ((),)
            path = []
            for depth, axis in enumerate(role.task_axes, 1):
                identity = scope.scope_id + ':owner:' + role.role_ref + ':' + str(depth)
                local = [r for r in records if r.axis_occurrence == axis.occurrence]
                supplied = [tuple(r.parent_coordinates) for r in local]
                if len(supplied) != len(set(supplied)):
                    raise ValueError('duplicate axis population context')
                if set(supplied) != set(parent_coordinates):
                    issues.append((identity, 'task_axis_population_incomplete'))
                if any(r.status not in ('active','inactive') or r.status=='active' and
                       (type(r.minimum) is not int or type(r.extent) is not int or r.extent < 0) for r in local):
                    raise ValueError('invalid axis population domain')
                coordinates = tuple(sorted({tuple(r.parent_coordinates)+(i,) for r in local if r.status=='active'
                    for i in range(r.minimum,r.minimum+r.extent)}))
                owners.append(OwnerDomain(identity, parent, coordinates, role.role_ref, axis.source_ref))
                path.append((axis, identity)); parent = identity; parent_coordinates = coordinates
            owners_by_role[role.role_ref] = path
    components = []
    for op in scope.operations:
        role = roles.get(op.role_ref)
        phase = 'unclassified' if role else 'source'
        owner = root
        axes = owners_by_role.get(op.role_ref, ())
        for axis, identity in axes:
            if (len(op.site.occurrence) > len(axis.occurrence) and
                    op.site.occurrence[:len(axis.occurrence)] == axis.occurrence):
                owner = identity
        if role:
            if op.instance_id in role.setup_refs: phase = 'setup'
            if op.instance_id in role.finalization_refs: phase = 'finalization'
            for region in role.regions:
                if op.instance_id in region.operation_refs: phase = region.phase
            if phase == 'body' and op.site.occurrence == role.inner_occurrence:
                phase = 'loop_header'
        task_refs = {axis.source_ref for axis, _ in axes}
        serial = tuple(SerialCoordinate(b.source_loop, b.occurrence, b.minimum, b.extent,
                       b.representative_index, b.representative_count, b.actual_value,
                       'exact' if b.actual_value is not None else 'representative') for b in op.bindings
                       if b.source_loop not in task_refs)
        components.append(Component(op.instance_id, op.source_operation_id, op.role_ref, phase, owner, serial))
    if len({c.component_id for c in components}) != len(components):
        raise ValueError('duplicate template source component')
    return Population(scope.scope_id, tuple(owners), tuple(components), tuple(issues))
