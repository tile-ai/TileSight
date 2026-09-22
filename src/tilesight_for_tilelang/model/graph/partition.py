"""Source-only proofs for parameterized selector and thread actor partitions.

The rules in this module inspect typed semantic facts.  They never receive a
kernel name, operation family, generated program, or measured latency.
"""

from __future__ import annotations

from tilesight_for_tilelang.contracts.source.partition import SelectorCandidateCount, ParameterizedSelectorProof, WarpSpecializedActorPartition
from dataclasses import asdict, dataclass
from itertools import product
from math import prod
from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors, semantic_region_precedes
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex








def prove_thread_coordinates(thread_axes, condition_id, region_id, resolver):
    """Enumerate a bounded source CTA predicate, never a measured thread trace.

    None means unproved; an empty tuple means proved inactive. Used by both
    actor partitioning and synchronization participant accounting.
    """
    if not thread_axes or any(type(a.extent) is not int or a.extent <= 0
                             or type(a.source.details.get("axis_min")) is not int
                             for a in thread_axes):
        return None
    if prod(a.extent for a in thread_axes) > 4096:
        return None
    axis_ids = tuple(a.id for a in thread_axes)
    members = []
    for coordinates in product(*(range(a.source.details["axis_min"],
                                       a.source.details["axis_min"] + a.extent)
                                 for a in thread_axes)):
        value = resolver.at_axis_values(dict(zip(axis_ids, coordinates))).evaluate(
            condition_id, region_id)
        if type(value.exact) not in (bool, int):
            return None
        if value.exact:
            members.append(coordinates)
    return tuple(members)


def partition_thread_coordinates(semantic, partition, resolver=None, *, index=None):
    """Intersect a partition's predicate with its enclosing thread guards.

    A false leaf complements only its enclosing domain, never the whole CTA.
    Non-thread guards remain execution conditions, not actor identities.
    """
    from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver

    index = index or SourceSemanticIndex(semantic)
    resolver = resolver or index.quantity_resolver or WorkloadValueResolver(semantic)
    axes = tuple(a for a in semantic.axes if a.kind == "thread_binding")
    axis_ids = tuple(a.id for a in axes)
    if not axes or any(type(a.extent) is not int or a.extent <= 0
                       or type(a.source.details.get("axis_min")) is not int for a in axes):
        return None
    if prod(a.extent for a in axes) > 4096:
        return None
    domain = set(product(*(range(a.source.details["axis_min"],
                                a.source.details["axis_min"] + a.extent) for a in axes)))
    ancestors = index.ancestor_ids[partition.region_id]
    selected = False
    for control in semantic.controls:
        if control.kind != "conditional_branch" or not control.condition_expr_id:
            continue
        expected = (True if control.true_region_id in ancestors else
                    False if control.false_region_id in ancestors else None)
        if expected is None:
            continue
        referenced = index.values.bound_axis_ids((control.condition_expr_id,))
        if not referenced.intersection(axis_ids):
            continue
        if not referenced.issubset(axis_ids):
            return None
        members = prove_thread_coordinates(axes, control.condition_expr_id,
                                            control.region_id, resolver)
        if members is None:
            return None
        if expected:
            domain.intersection_update(members)
        else:
            domain.difference_update(members)
        selected |= control.id == partition.control_fact_id
    return (axis_ids, tuple(sorted(domain))) if selected else None


def _refine_nested_thread_partitions(semantic, index, partitions):
    """Refine pure nested thread branches within an already proved actor.

    Shared prefix/suffix work is not duplicated. If it exists, leave the parent
    domain intact; finite execution will report a nonuniform actor branch.
    """
    from dataclasses import replace

    regions = index.regions
    thread_ids = {a.id for a in semantic.axes if a.kind == "thread_binding"}
    roots = tuple(p for p in partitions if not any(
        q.actor_key != p.actor_key and q.region_id in index.ancestor_ids[p.region_id]
        for q in partitions))

    def refine(parent):
        subtree = set(_subtree_ids(regions, parent.region_id))
        candidates = []
        for control in semantic.controls:
            if (control.kind != "conditional_branch" or not control.condition_expr_id
                    or not control.true_region_id or not control.false_region_id
                    or control.region_id not in subtree):
                continue
            references = index.values.bound_axis_ids((control.condition_expr_id,))
            if not references or not references.issubset(thread_ids):
                continue
            enclosed = set(_subtree_ids(regions, control.true_region_id)) | set(
                _subtree_ids(regions, control.false_region_id))
            outside = subtree - enclosed - {control.region_id}
            # Only transparent wrappers may surround the fork. A loop, data
            # guard, actual operation or synchronization needs a join contract.
            if any(regions[r].operation_id or regions[r].control_id
                   or regions[r].loop_axis_id for r in outside):
                continue
            if any(o.region_id in outside for o in semantic.operations):
                continue
            if any(c.region_id in outside for c in semantic.controls):
                continue
            candidates.append(control)
        if len(candidates) != 1:
            return (parent,)
        control = candidates[0]
        children = tuple(replace(
            parent, actor_key=f"source.thread_partition.{control.id}.{side}",
            control_fact_id=control.id, region_id=region, side=side,
            evidence_ids=tuple(dict.fromkeys((*parent.evidence_ids, control.id,
                                             control.condition_expr_id, region))),
        ) for side, region in (("true", control.true_region_id),
                               ("false", control.false_region_id)))
        whole = partition_thread_coordinates(semantic, parent, index=index)
        domains = tuple(partition_thread_coordinates(semantic, c, index=index) for c in children)
        if whole is None or any(d is None or not d[1] for d in domains):
            return (parent,)
        left, right = (set(d[1]) for d in domains)
        if left & right or left | right != set(whole[1]):
            return (parent,)
        return tuple(leaf for child in children for leaf in refine(child))

    # Refining one fragment would give only that fragment a new actor identity,
    # overlapping the remaining fragments' original participant domain.
    groups = {}
    for parent in roots:
        groups.setdefault(parent.actor_key, []).append(parent)
    return tuple(leaf for group in groups.values()
                 for leaf in (tuple(group) if len(group) > 1 else refine(group[0])))


def _normalized_opcode(expression: Any) -> str:
    opcode = str(expression.opcode).lower()
    for prefix in ("tirx.", "tir."):
        if opcode.startswith(prefix):
            opcode = opcode.removeprefix(prefix)
    return opcode


def _expression_contains(
    expressions: dict[str, Any], root_id: str, predicate: Any
) -> bool:
    pending = [root_id]
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        if current in visited or current not in expressions:
            continue
        visited.add(current)
        item = expressions[current]
        if predicate(item):
            return True
        pending.extend(item.operand_ids)
    return False


def _literal_value(expressions: dict[str, Any], expression_id: str) -> int | None:
    item = expressions.get(expression_id)
    return item.literal if item is not None and type(item.literal) is int else None


def _subtree_ids(regions: dict[str, Any], root_id: str) -> tuple[str, ...]:
    pending = [root_id]
    result: list[str] = []
    while pending:
        current = pending.pop()
        if current in result or current not in regions:
            continue
        result.append(current)
        pending.extend(reversed(regions[current].child_ids))
    return tuple(result)


def _initial_and_step(
    semantic: Any,
    expressions: dict[str, Any],
    carry: Any,
) -> tuple[int, int] | None:
    accesses = {item.id: item for item in semantic.accesses}
    loop = next(item for item in semantic.loops if item.id == carry.loop_id)
    writes = [a for a in accesses.values() if a.buffer_id == carry.state_buffer_id
              and a.access_kind in {"write", "read_write", "atomic"}]
    owners = {a.id: tuple(o.region_id for o in semantic.operations if a.id in o.access_ids)
              for a in writes}
    inside = [a for a in writes if any(loop.region_id in semantic_region_ancestors(
        semantic.regions, r) for r in owners[a.id])]
    outside = [a for a in writes if a not in inside]
    # One actual reaching initialization and one unconditional tail update.
    # Equal step values do not make multiple state writes a unit recurrence.
    if (carry.iteration_distance != 1 or len(inside) != 1 or len(outside) != 1
            or tuple(a.id for a in inside) != tuple(carry.source_write_access_ids)
            or any(len(owners[a.id]) != 1 for a in writes)):
        return None
    if not semantic_region_precedes(semantic.regions, owners[outside[0].id][0], loop.region_id):
        return None
    regions = {r.id: r for r in semantic.regions}
    loop_ancestors = set(semantic_region_ancestors(semantic.regions, loop.region_id))
    for region_id in semantic_region_ancestors(semantic.regions, owners[outside[0].id][0]):
        if region_id in loop_ancestors:
            break
        if regions[region_id].control_id or regions[region_id].loop_axis_id:
            return None
    for region_id in semantic_region_ancestors(semantic.regions, owners[inside[0].id][0]):
        if region_id == loop.region_id:
            break
        region = regions[region_id]
        if region.control_id or region.loop_axis_id:
            return None
    initial_values: list[int] = []
    for access in accesses.values():
        if (
            access.buffer_id == carry.state_buffer_id
            and access.access_kind in {"write", "read_write"}
            and access.id not in carry.source_write_access_ids
            and access.value_root_id is not None
        ):
            owners = tuple(
                operation.region_id
                for operation in semantic.operations
                if access.id in operation.access_ids
            )
            if owners and all(
                loop.region_id not in semantic_region_ancestors(semantic.regions, owner)
                for owner in owners
            ):
                value = _literal_value(expressions, access.value_root_id)
                if value is not None:
                    initial_values.append(value)
    steps: list[int] = []
    for access_id in carry.source_write_access_ids:
        access = accesses.get(access_id)
        if access is None or access.value_root_id is None:
            continue
        root = expressions.get(access.value_root_id)
        if root is None or _normalized_opcode(root) not in {"add", "+"}:
            continue
        literals = [
            value
            for child in root.operand_ids
            if (value := _literal_value(expressions, child)) is not None
        ]
        def is_state_read(expression_id):
            seen = set()
            while expression_id not in seen:
                seen.add(expression_id)
                item = expressions[expression_id]
                if _normalized_opcode(item).startswith("var:") and len(item.operand_ids) == 1:
                    expression_id = item.operand_ids[0]
                else:
                    return item.access_leaf_id in carry.target_read_access_ids
            return False

        reads_state = any(is_state_read(child) for child in root.operand_ids)
        if reads_state and len(root.operand_ids) == 2 and len(literals) == 1:
            steps.append(literals[0])
    if len(set(initial_values)) != 1 or len(set(steps)) != 1:
        return None
    return initial_values[0], steps[0]


def selector_axis_reference(index, expression_id, axis, region_id):
    """Prefer bound identities; legacy names require an unambiguous lexical axis."""
    nodes = index.values.value_dependencies(expression_id)
    bound = index.values.bound_axis_ids((expression_id,))
    if bound:
        return axis.id in bound
    # Quantity preparation also stamps workload_value_schema on historical
    # captures; that flag does NOT upgrade their variable identity provenance.
    # Only the explicit pre-identity extractor-v1 format may use lexical names.
    root = index.regions[index.semantic.root_region_id]
    if root.source.extractor_version != "1":
        return False
    ancestors = set(index.ancestor_ids[region_id])
    visible = [a for a in index.semantic.axes if a.name == axis.name and any(
        l.axis_id == a.id and l.region_id in ancestors for l in index.semantic.loops)]
    return len(visible) == 1 and any(
        _normalized_opcode(index.expressions[n]) == f"var:{axis.name.lower()}" for n in nodes)


def prove_parameterized_selectors(
    semantic: Any,
) -> tuple[ParameterizedSelectorProof, ...]:
    """Prove bounded ``for candidate: if state % S == candidate`` templates."""

    index = SourceSemanticIndex(semantic)
    expressions = {item.id: item for item in semantic.expressions}
    regions = {item.id: item for item in semantic.regions}
    axes = {item.id: item for item in semantic.axes}
    loops = {item.id: item for item in semantic.loops}
    loop_by_axis = {item.axis_id: item for item in semantic.loops if item.axis_id}
    accesses = {item.id: item for item in semantic.accesses}
    buffers = {item.id: item for item in semantic.buffers}
    result: list[ParameterizedSelectorProof] = []

    for control in semantic.controls:
        if (
            control.kind != "conditional_branch"
            or control.condition_expr_id is None
            or control.true_region_id is None
            or control.false_region_id is not None
        ):
            continue
        condition = expressions.get(control.condition_expr_id)
        if condition is None or _normalized_opcode(condition) not in {"eq", "=="}:
            continue
        ancestors = set(semantic_region_ancestors(semantic.regions, control.region_id))
        candidate_axes = tuple(
            axis
            for axis in axes.values()
            if axis.kind in {"serial", "unrolled"}
            and type(axis.extent) is int
            and axis.extent > 1
            and (loop := loop_by_axis.get(axis.id)) is not None
            and loop.region_id in ancestors
            and selector_axis_reference(index, control.condition_expr_id, axis, control.region_id)
        )
        if len(candidate_axes) != 1:
            continue
        candidate_axis = candidate_axes[0]
        if candidate_axis.source.details.get("axis_min", 0) != 0:
            continue
        candidate_loop = loop_by_axis[candidate_axis.id]
        stages = int(candidate_axis.extent)
        modulo_roots = tuple(
            expression
            for expression in expressions.values()
            if _normalized_opcode(expression) in {"mod", "floormod", "%"}
            and len(expression.operand_ids) == 2
            and _literal_value(expressions, expression.operand_ids[1]) == stages
            and _expression_contains(
                expressions,
                control.condition_expr_id,
                lambda item, target=expression.id: item.id == target,
            )
        )
        if len(modulo_roots) != 1:
            continue
        modulo = modulo_roots[0]

        def unwrap(expression_id: str) -> str:
            seen: set[str] = set()
            while expression_id not in seen:
                seen.add(expression_id)
                item = expressions[expression_id]
                if (
                    _normalized_opcode(item).startswith("var:")
                    and len(item.operand_ids) == 1
                ):
                    expression_id = item.operand_ids[0]
                else:
                    break
            return expression_id

        operands = tuple(unwrap(item) for item in condition.operand_ids)
        if len(operands) != 2 or not any(
            operands[side] == modulo.id
            and selector_axis_reference(index, operands[1 - side], candidate_axis, control.region_id)
            and _normalized_opcode(expressions[operands[1 - side]]).startswith("var:")
            for side in (0, 1)
        ):
            continue
        modulo_dependencies = index.expression_dependencies(modulo.id)
        carries = tuple(
            carry
            for carry in semantic.carries
            if set(carry.target_read_access_ids).intersection(
                modulo_dependencies.access_ids
            )
            and (loop := loops.get(carry.loop_id)) is not None
            and loop.region_id in ancestors
            and loop.region_id != candidate_loop.region_id
            and type(loop.trip_count) is int
            and loop.trip_count > 0
        )
        if len(carries) != 1:
            continue
        carry = carries[0]
        if expressions[unwrap(modulo.operand_ids[0])].access_leaf_id not in carry.target_read_access_ids:
            continue
        periodic_loop = loops[carry.loop_id]
        recurrence = _initial_and_step(semantic, expressions, carry)
        if recurrence is None:
            continue
        initial, step = recurrence
        if step != 1:
            continue
        update_regions = tuple(o.region_id for o in semantic.operations
            if set(o.access_ids).intersection(carry.source_write_access_ids))
        if len(update_regions) != 1 or not semantic_region_precedes(
                semantic.regions, control.region_id, update_regions[0]):
            continue

        body_regions = set(_subtree_ids(regions, control.true_region_id))
        operations = tuple(
            operation
            for operation in semantic.operations
            if operation.region_id in body_regions
        )
        body_access_ids = tuple(
            dict.fromkeys(
                access_id
                for operation in operations
                for access_id in operation.access_ids
            )
        )
        slot_buffers: set[str] = set()
        invalid_candidate_use = False
        for operation in operations:
            if any(
                selector_axis_reference(index, root_id, candidate_axis, operation.region_id)
                for root_id in operation.value_root_ids
            ):
                invalid_candidate_use = True
        for access_id in body_access_ids:
            access = accesses[access_id]
            candidate_indexes = tuple(
                root_id
                for root_id in access.index_root_ids
                if selector_axis_reference(index, root_id, candidate_axis, control.region_id)
            )
            if not candidate_indexes:
                continue
            buffer = buffers[access.buffer_id]
            if not buffer.shape or buffer.shape[0] != stages:
                invalid_candidate_use = True
            else:
                slot_buffers.add(buffer.id)
        if invalid_candidate_use:
            continue

        iterations = int(periodic_loop.trip_count)
        quotient, remainder = divmod(iterations, stages)
        counts = [quotient] * stages
        for iteration in range(remainder):
            counts[(initial + iteration) % stages] += 1
        proof_seed = (
            control.id,
            candidate_axis.id,
            periodic_loop.id,
            carry.id,
            tuple(operation.id for operation in operations),
            body_access_ids,
        )
        proof_id = f"branch.selector.{content_digest(proof_seed)[:20]}"
        candidates = tuple(
            SelectorCandidateCount(
                occurrence_id=f"{proof_id}.candidate.{candidate}",
                selector_binding=((candidate_axis.id, candidate),),
                selected_iteration_count=count,
                evidence_ids=(control.id, candidate_axis.id, carry.id),
            )
            for candidate, count in enumerate(counts)
        )
        result.append(
            ParameterizedSelectorProof(
                proof_id=proof_id,
                control_fact_id=control.id,
                source_template_region_id=control.true_region_id,
                candidate_axis_id=candidate_axis.id,
                candidate_domain_start=0,
                candidate_domain_extent=stages,
                selector_expr_id=control.condition_expr_id,
                normalized_template_digest=content_digest(proof_seed),
                slot_family_buffer_ids=tuple(sorted(slot_buffers)),
                source_template_operation_ids=tuple(item.id for item in operations),
                source_template_access_ids=body_access_ids,
                candidate_counts=candidates,
                total_selected_iteration_count=sum(counts),
                periodic_loop_id=periodic_loop.id,
                periodic_region_id=periodic_loop.region_id,
                periodic_iterations=iterations,
                stages=stages,
                state_carry_id=carry.id,
                evidence_ids=(
                    control.id,
                    candidate_axis.id,
                    periodic_loop.id,
                    carry.id,
                    modulo.id,
                ),
            )
        )
    return tuple(result)


def infer_warp_specialized_partitions(
    semantic: Any,
) -> tuple[WarpSpecializedActorPartition, ...]:
    """Prove warp-specialized regions from thread domains and cross-buffer flow."""

    index = SourceSemanticIndex(semantic)
    thread_ids = {
        axis.id
        for axis in semantic.axes
        if axis.kind == "thread_binding"
        and (axis.binding_tag or "").startswith("threadIdx")
    }
    # Existing pre-value-schema captures identify variables by their lexical
    # TIR labels. Preserve that compatibility; current facts use axis identity.
    thread_names = {axis.name for axis in semantic.axes if axis.id in thread_ids}
    regions = {item.id: item for item in semantic.regions}
    accesses = {item.id: item for item in semantic.accesses}
    buffers = {item.id: item for item in semantic.buffers}
    result: list[WarpSpecializedActorPartition] = []
    for control in semantic.controls:
        if (
            control.kind != "conditional_branch"
            or control.condition_expr_id is None
            or control.true_region_id is None
            or control.false_region_id is None
        ):
            continue
        dependencies = index.expression_dependencies(control.condition_expr_id)
        bound_axes = index.values.bound_axis_ids((control.condition_expr_id,))
        thread_predicate = (bound_axes.issubset(thread_ids) if bound_axes else
                            bool(dependencies.variable_names)
                            and set(dependencies.variable_names).issubset(thread_names))
        if (
            dependencies.depends_on_runtime_state
            or not thread_predicate
        ):
            continue
        side_regions = {
            side: set(_subtree_ids(regions, region_id))
            for side, region_id in (
                ("true", control.true_region_id),
                ("false", control.false_region_id),
            )
        }
        side_accesses = {
            side: tuple(
                accesses[access_id]
                for operation in semantic.operations
                if operation.region_id in subtree
                for access_id in operation.access_ids
            )
            for side, subtree in side_regions.items()
        }
        cross_flows: list[tuple[str, str, str]] = []
        for source_side, target_side in (("true", "false"), ("false", "true")):
            written = {
                access.buffer_id
                for access in side_accesses[source_side]
                if access.access_kind in {"write", "read_write", "atomic"}
                and buffers[access.buffer_id].scope
                in {"shared", "dynamic_shared", "tensor_memory"}
            }
            read = {
                access.buffer_id
                for access in side_accesses[target_side]
                if access.access_kind in {"read", "read_write", "atomic"}
            }
            cross_flows.extend(
                (source_side, target_side, buffer_id)
                for buffer_id in sorted(written & read)
            )
        if not cross_flows:
            # An ordinary per-thread bounds predicate is not warp specialization.
            continue
        for side, region_id in (
            ("true", control.true_region_id),
            ("false", control.false_region_id),
        ):
            outgoing = any(source == side for source, _target, _buffer in cross_flows)
            incoming = any(target == side for _source, target, _buffer in cross_flows)
            role: Literal["producer", "consumer", "mixed", "generic"]
            if outgoing and not incoming:
                role = "producer"
            elif incoming and not outgoing:
                role = "consumer"
            elif incoming and outgoing:
                role = "mixed"
            else:
                role = "generic"
            result.append(
                WarpSpecializedActorPartition(
                    actor_key=f"source.thread_partition.{control.id}.{side}",
                    control_fact_id=control.id,
                    region_id=region_id,
                    side=side,
                    role=role,
                    evidence_ids=(
                        control.id,
                        control.condition_expr_id,
                        region_id,
                        *(
                            buffer_id
                            for source, target, buffer_id in cross_flows
                            if side in {source, target}
                        ),
                    ),
                )
            )
    return _refine_nested_thread_partitions(
        semantic, index, (*result, *_infer_sibling_thread_partitions(semantic, index))
    )


def _infer_sibling_thread_partitions(
    semantic: Any, index: SourceSemanticIndex,
) -> tuple[WarpSpecializedActorPartition, ...]:
    """Interpret sibling lane guards using exact, disjoint thread domains.

    Unlike an if/else pair, sibling guards are not disjoint by construction.
    Query the shared value resolver by axis identity, within one lexical scope;
    never infer roles from variable names or a kernel label. Unresolved domains
    are left unclassified. This establishes actors, not async completion order.
    """
    from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
    from tilesight_for_tilelang.model.graph.access_relations import AccessRelationIndex

    if not any(c.kind == 'conditional_branch' and c.condition_expr_id
               and c.true_region_id and not c.false_region_id for c in semantic.controls):
        return ()
    regions = index.regions
    axes = {a.id: a for a in semantic.axes}
    accesses = {a.id: a for a in semantic.accesses}
    buffers = {b.id: b for b in semantic.buffers}
    resolver = index.quantity_resolver or WorkloadValueResolver(semantic)
    relations = AccessRelationIndex(semantic)

    def exchanged_buffers(writes, reads):
        """Use the same regional proof as dependency generation and validation."""
        exchanged = set()
        for write in writes:
            for read in reads:
                if write.buffer_id != read.buffer_id:
                    continue
                if relations.compare(write.id, read.id).relation != "disjoint":
                    exchanged.add(write.buffer_id)
        return exchanged

    groups: dict[tuple[str, tuple[str, ...]], list[Any]] = {}
    for control in semantic.controls:
        if (control.kind != 'conditional_branch' or not control.condition_expr_id
                or not control.true_region_id or control.false_region_id):
            continue
        parent = regions[control.region_id].parent_id
        if parent is None:
            continue
        ancestor_ids = semantic_region_ancestors(semantic.regions, control.region_id)
        thread_axes = tuple(
            axes[regions[r].loop_axis_id] for r in ancestor_ids
            if regions[r].loop_axis_id in axes
            and (axes[regions[r].loop_axis_id].binding_tag or '').startswith('threadIdx')
        )
        axis_ids = tuple(a.id for a in thread_axes)
        used_axes = index.values.bound_axis_ids((control.condition_expr_id,))
        if not used_axes or not used_axes.issubset(axis_ids):
            continue
        if any(type(a.extent) is not int or a.extent <= 0
               or type(a.source.details.get('axis_min')) is not int for a in thread_axes):
            continue
        # A bounded per-CTA proof, not enumeration of the grid or tensor values.
        if prod(a.extent for a in thread_axes) > 4096:
            continue
        subtree = set(_subtree_ids(regions, control.true_region_id))
        local_accesses = [accesses[aid] for op in semantic.operations if op.region_id in subtree
                          for aid in op.access_ids]
        shared = {'shared', 'dynamic_shared', 'tensor_memory'}
        written = [a for a in local_accesses
                   if a.access_kind in {'write', 'read_write', 'atomic'}
                   and buffers[a.buffer_id].scope in shared]
        read = [a for a in local_accesses
                if a.access_kind in {'read', 'read_write', 'atomic'}
                and buffers[a.buffer_id].scope in shared]
        coordinates = prove_thread_coordinates(
            thread_axes, control.condition_expr_id, control.region_id, resolver)
        if coordinates:
            groups.setdefault((parent, axis_ids), []).append(
                (control, set(coordinates), written, read))

    result = []
    for fragments in groups.values():
        # The compiler may distribute one guard across several statements.
        # Equal participant domains are ordered fragments of one actor, not
        # overlapping independent actors. Keep every original region intact.
        domains = {}
        for control, members, written, read in fragments:
            key = tuple(sorted(members))
            item = domains.setdefault(key, [[], members, [], []])
            item[0].append(control)
            item[2].extend(written)
            item[3].extend(read)
        candidates = [c for c in domains.values() if c[2] or c[3]]
        # Overlapping guards can execute sequentially on the same lanes; do not
        # turn them into independent actors merely because shared data flows.
        disjoint = [c for i, c in enumerate(candidates)
                    if all(i == j or c[1].isdisjoint(other[1])
                           for j, other in enumerate(candidates))]
        for controls, _members, written, read in disjoint:
            control = controls[0]
            outgoing, incoming = set(), set()
            peer_evidence = []
            for peers, _peer_members, peer_written, peer_read in disjoint:
                peer = peers[0]
                if peer.id == control.id:
                    continue
                sent = exchanged_buffers(written, peer_read)
                received = exchanged_buffers(peer_written, read)
                outgoing.update(sent)
                incoming.update(received)
                if sent or received:
                    peer_evidence.extend((peer.id, peer.condition_expr_id))
            if not (outgoing or incoming):
                continue
            role = 'mixed' if outgoing and incoming else 'producer' if outgoing else 'consumer'
            for fragment in controls:
                result.append(WarpSpecializedActorPartition(
                    actor_key=f'source.thread_partition.{control.id}.true',
                    control_fact_id=fragment.id, region_id=fragment.true_region_id,
                    side='true', role=role,
                    evidence_ids=tuple(dict.fromkeys((fragment.id, fragment.condition_expr_id,
                                                     fragment.true_region_id, *peer_evidence,
                                                     *sorted(outgoing | incoming)))),
                ))
    return tuple(result)


def ordered_actor_fragments(semantic, partitions):
    """Group actor-owned regions without flattening loops or inventing order."""
    index = SourceSemanticIndex(semantic)
    groups = {}
    for partition in partitions:
        groups.setdefault(partition.actor_key, []).append(partition)
    return tuple(tuple(sorted(group, key=lambda p: index.preorder[p.region_id]))
                 for group in groups.values())


__all__ = [
    "ParameterizedSelectorProof",
    "SelectorCandidateCount",
    "WarpSpecializedActorPartition",
    "infer_warp_specialized_partitions",
    "prove_parameterized_selectors",
    "partition_thread_coordinates",
]
