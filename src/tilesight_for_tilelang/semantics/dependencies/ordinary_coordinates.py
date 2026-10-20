"""Source-loop identity to actual public execution coordinates.

This validates records produced at construction and emission. It does not infer
loop identity from operation names, provenance unions or equal trip counts.
"""
from dataclasses import dataclass

from ..contracts import LoopN, Op
from .ordinary_order import Equation
from .regions import _same
from ...errors import Refusal


@dataclass(frozen=True)
class LoopCoordinate:
    source: object
    target: object
    start: int
    extent: int


@dataclass(frozen=True)
class CoordinateIndex:
    bindings: dict
    gaps: dict


@dataclass(frozen=True)
class OrdinalFamilies:
    source: dict
    target: dict
    equations: dict
    gap: str = ""


def same_work_instance(source, target, case):
    """Coherent launch coordinates, not equal participant boxes or ranges."""
    domains = (source.domain, target.domain, case.domain)
    if any(domain is None for domain in domains):
        return False
    axes = []
    for domain in domains:
        values = tuple(a for a in domain.axes if a.execution == "coherent_parameter")
        tags = {a.physical_tag for a in values}
        if len(tags) != len(values) or not tags <= {"blockIdx.x", "blockIdx.y", "blockIdx.z"}:
            return False
        axes.append({a.physical_tag: a for a in values})
    # A case can belong to an enclosing scope outside the physical launch
    # bindings. Its existing axes must agree, but it need not repeat child axes.
    if set(axes[0]) != set(axes[1]) or not set(axes[2]) <= set(axes[0]):
        return False
    for tag in axes[0]:
        first = axes[0][tag]
        if any(a[tag].source != first.source or not _same(a[tag].variable, first.variable)
               or a[tag].start != first.start or a[tag].extent != first.extent
               for a in axes[1:] if tag in a):
            return False
        try:
            context = case.domain.expression_context
            values = [context.subst(domain.expression_context.vmap.get(first.variable, first.variable))
                      for domain in domains]
            if any(not _same(values[0], value) and not context.analyzer.can_prove(values[0] == value)
                   for value in values[1:]):
                return False
        except Refusal:
            return False
    return True


def ordinal_families(edge, source_site, target_site, coordinates):
    """Project the existing symbolic round relation, without enumerating rounds."""
    def fail(reason):
        return OrdinalFamilies({}, {}, {}, reason)

    def bound_axis(axis, site):
        matches = [binding for (launch, _scope), binding in coordinates.bindings.items()
                   if launch == site.launch and binding.source.source == axis.source
                   and _same(binding.source.variable, axis.variable)]
        if len(matches) != 1:
            return None
        binding, = matches
        if (axis.execution != "temporal" or axis.start != binding.start
                or axis.extent != binding.extent):
            return None
        return binding

    def interval(value, binding):
        return (isinstance(value, tuple) and len(value) == 2
                and all(type(v) is int for v in value)
                and binding.start <= value[0] <= value[1] <= binding.start + binding.extent)

    selected = []
    for endpoint, site in ((edge.source, source_site), (edge.target, target_site)):
        body_scopes = {frame.scope for frame in site.frames
                       if frame.kind == "loop" and frame.position == "body"}
        projected = {}
        for selection in endpoint.iterations:
            binding = bound_axis(selection.axis, site)
            if binding is None or binding.target.scope not in body_scopes:
                return fail("ordinary_source_axis_not_bound_to_endpoint")
            if not interval(selection.interval, binding):
                return fail("ordinary_source_selection_outside_axis")
            scope = binding.target.scope
            if scope in projected:
                return fail("ordinary_source_axis_selected_more_than_once")
            projected[scope] = tuple(v - binding.start for v in selection.interval)
        if set(projected) != body_scopes:
            return fail("ordinary_endpoint_loop_selection_missing")
        selected.append(projected)
    equations = {}
    for relation in edge.axis_relations:
        left, right = bound_axis(relation.source_axis, source_site), bound_axis(relation.target_axis, target_site)
        if (left is None or right is None or left.target.scope != right.target.scope
                or left.target.scope not in selected[0] or right.target.scope not in selected[1]):
            return fail("ordinary_axis_relation_not_bound_to_shared_loop")
        if type(relation.coordinate_delta) is not int or not interval(relation.target_interval, right):
            return fail("ordinary_axis_relation_target_outside_axis")
        implied = tuple(v - relation.coordinate_delta for v in relation.target_interval)
        if not interval(implied, left):
            return fail("ordinary_axis_relation_source_outside_axis")
        equation = Equation(relation.coordinate_delta + left.start - right.start,
                            tuple(v - right.start for v in relation.target_interval))
        scope = left.target.scope
        if scope in equations:
            return fail("ordinary_axis_relation_repeated")
        equations[scope] = equation
    return OrdinalFamilies(selected[0], selected[1], equations)


def _chain(index, launch, frames):
    return tuple((index.loops[(launch, frame.scope)].loop_id, frame.position)
                 for frame in frames if frame.kind == "loop")


def _members(node, parents):
    """Current neutral identities and their exact loop sections."""
    result = []
    for section in ("prologue", "body", "epilogue"):
        chain = parents + ((node.name, section),)
        for child in getattr(node, section):
            if isinstance(child, Op):
                result.append((child, chain))
            elif isinstance(child, LoopN):
                result.extend(_members(child, chain))
    return result


def loop_coordinates(neutral, emitted, index, builder_products):
    """Bind retained occurrences; a transformed/unmapped loop is a local gap."""
    bindings, gaps = {}, {}
    records = tuple(emitted.loop_emissions)
    for key, site in index.loops.items():
        parents = _chain(index, site.launch, site.frames)
        submitted = [record for record in records
                     if record.launch == site.launch and record.loop_id == site.loop_id
                     and record.parents == parents]
        if len(submitted) != 1:
            gaps[key] = "ordinary_loop_emission_not_unique"
            continue
        record, = submitted
        # Also reject a duplicated submission to distinct actual scopes.
        targets = [other for other in index.loops.values()
                   if other.launch == record.launch and other.loop_id == record.loop_id
                   and _chain(index, other.launch, other.frames) == record.parents]
        origins = [origin for origin in neutral.loop_occurrences if origin.neutral is record.neutral]
        if len(targets) != 1 or len(origins) != 1:
            gaps[key] = "ordinary_loop_occurrence_not_unique"
            continue
        origin, = origins
        source, node = origin.source, origin.neutral
        if (source.execution != "temporal" or source.selector is not None
                or node.transformation_sources or node.issue_order or node.meta):
            gaps[key] = "ordinary_loop_coordinate_transformed"
            continue
        if (type(source.start) is not int or type(source.extent) is not int
                or type(node.trips) is not int or type(site.trips) is not int):
            gaps[key] = "ordinary_loop_coordinate_not_constant"
            continue
        if (source.extent < 0 or source.extent != node.trips or node.trips != site.trips
                or getattr(node, "_start", None) != source.start
                or (node.stages is None) != site.serial):
            gaps[key] = "ordinary_loop_coordinate_definition_changed"
            continue
        expected = _members(node, record.parents)
        actual = [(position, builder_products.get(position.operation))
                  for position in index.sites.values()
                  if position.launch == site.launch and any(
                      frame.kind == "loop" and frame.scope == site.scope
                      for frame in position.frames)]
        # Every emitted site must belong to the submitted subtree, in its actual
        # section, and every submitted product must have an emitted counterpart.
        valid = all(
            product is not None and any(
                product[0] is op and _chain(index, position.launch, position.frames) == chain
                for op, chain in expected)
            for position, product in actual)
        valid = valid and all(any(product is not None and product[0] is op
                                 and _chain(index, position.launch, position.frames) == chain
                                 for position, product in actual) for op, chain in expected)
        # One neutral product repeated within the same section needs an
        # occurrence-level binding; identity alone cannot preserve multiplicity.
        valid = valid and len({(id(op), chain) for op, chain in expected}) == len(expected)
        if not valid:
            gaps[key] = "ordinary_loop_members_not_preserved"
            continue
        if any(op.window for op, _chain_value in expected):
            gaps[key] = "ordinary_loop_window_not_projected"
            continue
        bindings[key] = LoopCoordinate(source, site, source.start, source.extent)
    return CoordinateIndex(bindings, gaps)
