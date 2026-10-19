"""Mechanical scalar-distance projection; no dependency/version decisions."""


def periodic_distance(dependency, axis=None, *, active_interval=None):
    """Return (distance, reason); None marks an unrepresented target relation.

    This bounded projector consumes an ordinary sequence or a single full
    periodic axis. Nested/structural endpoint families require scope projection,
    not arbitrary flattening or dropping the other coordinate constraints.
    """
    source, target = dependency.source.iterations, dependency.target.iterations
    relations = dependency.axis_relations
    if active_interval is not None and (axis is None or
            not axis.start <= active_interval[0] < active_interval[1] <= axis.start+axis.extent):
        return None, 'projection_interval_outside_declared_axis'
    if not source and not target and not relations:
        return 0, ''
    if axis is None or len(source) != 1 or len(target) != 1 or len(relations) != 1:
        return None, 'structural_or_nested_scope_projection_required'
    a, b, relation = source[0], target[0], relations[0]
    if any(x.source != axis.source for x in
           (a.axis, b.axis, relation.source_axis, relation.target_axis)):
        return None, 'dependency_axis_does_not_match_pipeline'
    if any((x.start, x.extent) != (axis.start, axis.extent) for x in
           (a.axis, b.axis, relation.source_axis, relation.target_axis)):
        return None, 'dependency_axis_domain_does_not_match_pipeline'
    distance = relation.coordinate_delta
    if distance < 0:
        return None, 'negative_periodic_distance_not_projected'
    start, end = active_interval or (axis.start, axis.start + axis.extent)
    expected_target, expected_source = (start + distance, end), (start, end - distance)
    if (start + distance >= end or relation.target_interval != expected_target or
            b.interval != expected_target or a.interval != expected_source):
        return None, 'restricted_iteration_relation_not_projected'
    return distance, ''
