"""One source axis policy and checks over the Work actually sent downstream.

This module does not interpret expressions, walk iterations, or bind costs.
It reuses the producer's resolved dimensions and existing Work contracts.
"""

from collections import Counter
from math import prod

from tilesight_for_tilelang.contracts.work import (
    AccessProjectionSet,
    LogicalWorkSpec,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    MultiplicityMirror,
    WorkAxisOwnership,
    WorkDomainOwnership,
)
from tilesight_for_tilelang.model.graph.partition import prove_parameterized_selectors
from tilesight_for_tilelang.contracts.relations import direct_phase_semantic_ids


def source_axis_accounting(
    source,
    *,
    externally_iterated_axis_ids=(),
    finite_region_axis_ids=(),
    lift_periodic_axes=True,
):
    """Make interpreter ownership and report mirrors from one set of decisions."""
    semantic = source.bundle.semantic
    axes = {a.id: a for a in semantic.axes}
    external, finite = set(externally_iterated_axis_ids), set(finite_region_axis_ids)
    if external & finite:
        raise ValueError("source accounting axis has both external and finite owners")
    if (external | finite) - axes.keys():
        raise ValueError("source accounting references unknown execution axes")
    selected = {
        loop
        for annotation in source.graph.periodic_annotations
        for loop in annotation.semantic_loop_ids
    }
    periodic = (
        {loop.axis_id for loop in semantic.loops if loop.id in selected}
        if lift_periodic_axes
        else set()
    )
    predicate = {p.candidate_axis_id for p in prove_parameterized_selectors(semantic)}
    owned, entries = [], []
    targets = {
        "work": "work",
        "work_grid": "grid",
        "non_work_mapping": "nonwork",
        "finite_region": "region",
        "periodic_iteration": "periodic",
        "persistent_assignment": "persistent",
        "predicate": "predicate",
    }
    for axis in semantic.axes:
        binding = axis.binding_tag or ""
        if binding.startswith("blockIdx"):
            owner = "work_grid"
        elif binding.startswith("threadIdx"):
            owner = "non_work_mapping"
        elif axis.id in external:
            owner = "persistent_assignment"
        elif axis.id in finite:
            owner = "finite_region"
        elif axis.id in periodic:
            owner = "periodic_iteration"
        elif axis.id in predicate:
            owner = "predicate"
        else:
            owner = "work"
        extent = (
            f"zero:{axis.id}"
            if type(axis.extent) is int and axis.extent <= 0
            else axis.extent
        )
        if owner != "work":
            # Existing public contracts use two labels for external iteration.
            # Preserve the wire spelling, not two independent selection rules.
            work_owner = (
                "periodic_iteration" if owner == "persistent_assignment" else owner
            )
            owned.append(
                WorkAxisOwnership(
                    axis.id, {"kind": "whole_axis"}, extent, work_owner, (axis.id,)
                )
            )
        entries.append(
            MultiplicityLedgerEntry(
                "source.multiplicity." + axis.id.replace(":", "."),
                axis.id,
                {"kind": "whole_axis"},
                extent,
                owner,
                (
                    MultiplicityMirror(
                        "source." + targets[owner] + "." + axis.id.replace(":", "."),
                        extent,
                        (axis.id,),
                    ),
                ),
                (axis.id,),
            )
        )
    if not entries:
        root = semantic.root_region_id
        entries.append(
            MultiplicityLedgerEntry(
                "source.multiplicity.root",
                root,
                {"kind": "identity"},
                1,
                "predicate",
                (),
                (root,),
            )
        )
    return WorkDomainOwnership(
        tuple(sorted(owned, key=lambda a: a.axis_fact_id))
    ), MultiplicityLedger(tuple(entries))


def validate_source_work_accounting(
    source,
    projection,
    *,
    externally_iterated_axis_ids=(),
    finite_region_axis_ids=(),
    lift_periodic_axes=True,
    parameter_bindings=None,
    buffer_shape_overrides=None,
    scalar_buffer_values=None,
    resolved_bindings=None,
    facts=None,
):
    """Return accounting errors, retaining incomplete facets as incomplete.

    Callers may pass the producer's resolved bindings/facts to avoid any repeat
    preparation. Dimensions are checked against that same source context.
    """
    from tilesight_for_tilelang.model.lowering.work import (
        _execution_count_factors,
        _operation_domain,
        _payload_literals,
        _resolve_dimension,
    )
    from tilesight_for_tilelang.model.work.source import (
        _SemanticWorkFacts,
        _resolved_integer_bindings,
    )

    semantic = source.bundle.semantic
    expected_ownership, expected_ledger = source_axis_accounting(
        source,
        externally_iterated_axis_ids=externally_iterated_axis_ids,
        finite_region_axis_ids=finite_region_axis_ids,
        lift_periodic_axes=lift_periodic_axes,
    )
    errors = []
    if projection.domain_ownership != expected_ownership:
        errors.append("source Work domain ownership disagrees with source axes")
    if projection.multiplicity != expected_ledger:
        errors.append("source multiplicity ledger/mirrors disagree with source axes")
    bindings = (
        resolved_bindings
        if resolved_bindings is not None
        else _resolved_integer_bindings(
            semantic, dict(parameter_bindings or {}), scalar_buffer_values
        )
    )
    facts = (
        facts
        if facts is not None
        else _SemanticWorkFacts(semantic, dict(buffer_shape_overrides or {}))
    )

    def dimensions(shape):
        return tuple(_resolve_dimension(d, bindings) for d in shape)

    operations = {o.id: o for o in semantic.operations}
    interpreted = {w.operation_id: w for w in projection.interpreted_operations}
    if (
        len(interpreted) != len(projection.interpreted_operations)
        or interpreted.keys() != operations.keys()
    ):
        errors.append(
            "source Work interpreted operation coverage is not unique/exhaustive"
        )
    records = {a.semantic_operation_id: a for a in projection.accounting_dispositions}
    if (
        len(records) != len(projection.accounting_dispositions)
        or records.keys() != operations.keys()
    ):
        errors.append(
            "source Work accounting disposition coverage is not unique/exhaustive"
        )
    phase_ids = {p.id for p in source.graph.phases}
    source_owners = {}
    for phase in source.graph.phases:
        for operation_id in direct_phase_semantic_ids(source.bundle, phase):
            if operation_id in operations:
                source_owners.setdefault(operation_id, []).append(phase.id)
    for operation_id, record in records.items():
        if source_owners.get(operation_id) != [record.phase_id]:
            errors.append(
                "operation " + operation_id + " phase owner disagrees with source graph"
            )
    if {p.phase_id for p in projection.phases} != phase_ids or len(
        projection.phases
    ) != len(phase_ids):
        errors.append("source Work phase coverage is not unique/exhaustive")
    active = []
    for phase in projection.phases:
        if phase.operation_ids != tuple(w.operation_id for w in phase.operations):
            errors.append(
                f"source Work phase {phase.phase_id} operation identities disagree"
            )
        for item in phase.operations:
            active.append(item.operation_id)
            record = records.get(item.operation_id)
            if (
                item != interpreted.get(item.operation_id)
                or record is None
                or record.phase_id != phase.phase_id
                or record.disposition != "work"
            ):
                errors.append(
                    f"source Work phase {phase.phase_id} has wrong operation owner/value"
                )
    expected_active = {k for k, r in records.items() if r.disposition == "work"}
    if len(active) != len(set(active)) or set(active) != expected_active:
        errors.append("source Work active operation ownership is not unique/exhaustive")
    if semantic.launch is not None:
        for prefix, shape in (
            ("blockIdx.", semantic.launch.grid),
            ("threadIdx.", semantic.launch.block),
        ):
            for i, coordinate in enumerate("xyz"):
                for axis in semantic.axes:
                    if axis.binding_tag == prefix + coordinate:
                        actual, expected = (
                            _resolve_dimension(axis.extent, bindings),
                            _resolve_dimension(shape[i], bindings),
                        )
                        if (
                            actual is not None
                            and expected is not None
                            and actual != expected
                        ):
                            errors.append(
                                f"source launch {prefix}{coordinate} disagrees with axis {axis.id}"
                            )
    for loop in semantic.loops:
        axis = facts.axes.get(loop.axis_id)
        if axis is not None and loop.trip_count is not None:
            extent = _resolve_dimension(axis.extent, bindings)
            count = _resolve_dimension(loop.trip_count, bindings)
            if extent is not None and count is not None and extent != count:
                errors.append(
                    f"source loop {loop.id} trip count disagrees with axis {axis.id}"
                )
    lifted = expected_ownership.lifted_axis_ids
    for item in projection.interpreted_operations:
        op = operations.get(item.operation_id)
        if op is None:
            continue
        label = "operation " + op.id
        work, access = item.compute.value, item.access.value
        if item.access.status == "complete" and isinstance(access, AccessProjectionSet):
            reads = sum(
                n
                for mode, _scope, _dtype, n in access.access_footprints
                if mode in {"read", "read_write", "atomic"}
            )
            writes = sum(
                n
                for mode, _scope, _dtype, n in access.access_footprints
                if mode in {"write", "read_write", "atomic"}
            )
            if (access.read_bytes, access.write_bytes) != (reads, writes):
                errors.append(label + " logical access totals disagree with footprints")
        if item.compute.status != "complete" or not isinstance(work, LogicalWorkSpec):
            continue
        domain = facts.domains.get(op.domain_id)
        if domain is not None:
            for axis_id, size in zip(domain.axis_ids, domain.shape, strict=True):
                axis = facts.axes.get(axis_id)
                if axis is None:
                    errors.append(label + " domain references an unknown source axis")
                    continue
                actual, expected = (
                    _resolve_dimension(size, bindings),
                    _resolve_dimension(axis.extent, bindings),
                )
                if actual is not None and expected is not None and actual != expected:
                    errors.append(label + " domain extent disagrees with source axis")
        attrs = dict(work.attrs)
        factors = tuple(attrs.get("tl.work.execution_factors", ()))
        expected_factors, _scalar_effect, unresolved_axis = _execution_count_factors(
            work, op, facts, expected_ownership, bindings
        )
        if unresolved_axis is not None or factors != expected_factors:
            errors.append(
                label
                + " execution factors do not cover the bound source execution domain"
            )
        multiplier = attrs.get("tl.work.execution_multiplier", 1)
        if len({f[0] for f in factors}) != len(factors):
            errors.append(label + " has duplicate execution factors")
        for axis_id, extent, kind in factors:
            axis = facts.axes.get(axis_id)
            if (
                axis is None
                or (axis.binding_tag or "").startswith("blockIdx")
                or (axis_id in lifted and kind != "thread_scalar")
            ):
                errors.append(label + " execution factor has unknown/external owner")
                continue
            actual = _resolve_dimension(axis.extent, bindings)
            if actual is not None and actual != extent:
                errors.append(label + " execution factor disagrees with source extent")
        effective = prod(f[1] for f in factors)
        if "tl.work.participating_threads" in attrs:
            participants = attrs["tl.work.participating_threads"]
            thread_domain = prod(f[1] for f in factors if f[2] == "thread_scalar")
            if (
                not 0 <= participants <= thread_domain
                or attrs.get("tl.work.thread_domain_size") != thread_domain
            ):
                errors.append(
                    label + " participating threads disagree with execution domain"
                )
            effective = participants * prod(
                f[1] for f in factors if f[2] != "thread_scalar"
            )
        if multiplier != effective:
            errors.append(label + " effective execution multiplier disagrees")
        if factors and work.flops != attrs.get("tl.work.base_flops", 0) * multiplier:
            errors.append(label + " base FLOPs times execution count disagree")
        if work.kind == "contraction":
            payload = _payload_literals(op)
            source_shape = tuple(payload.get(k) for k in ("m", "n", "k"))
            shape = tuple(attrs.get("tl.work.shape", ()))
            if all(type(d) is int for d in source_shape) and shape != source_shape:
                errors.append(
                    label + " contraction shape disagrees with source payload"
                )
            if (
                len(shape) != 3
                or work.flops != 2 * prod(shape) * multiplier
                or attrs.get("tl.work.official_repetitions", 1) != multiplier
            ):
                errors.append(label + " contraction quantities disagree")
        elif work.kind in {"pointwise", "reduction"}:
            _, source_shape = _operation_domain(op, facts, lifted)
            if (
                work.kind == "reduction"
                and op.primitive_identity == "tirx.tvm_thread_allreduce"
            ):
                from tilesight_for_tilelang.model.lowering.thread_collective import (
                    thread_reduction_axes,
                )

                source_shape = (
                    prod(
                        _resolve_dimension(facts.axes[a].extent, bindings)
                        for a in thread_reduction_axes(op, facts)
                    ),
                )
            elif (
                work.kind == "reduction"
                and not source_shape
                and op.primitive_identity == "tl.tileop.cumsum"
            ):
                read = next(
                    a
                    for a in (facts.accesses[x] for x in op.access_ids)
                    if a.access_kind in {"read", "read_write"}
                )
                source_shape = read.region_shape or facts.buffers[read.buffer_id].shape
            source_dims, work_dims = (
                dimensions(source_shape),
                dimensions(attrs.get("tl.work.domain_shape", ())),
            )
            if None not in source_dims and source_dims != work_dims:
                errors.append(label + " domain shape disagrees with bound source")
            if None in work_dims:
                errors.append(label + " complete Work has unresolved dimensions")
                continue
            elements = prod(work_dims) * multiplier
            if work.kind == "pointwise":
                totals = Counter()
                for category, _opcode, _dtype, count in attrs.get(
                    "tl.work.expression_signature", ()
                ):
                    totals[category] += count * elements
                if (
                    dict(attrs.get("tl.work.operation_histogram", ())) != dict(totals)
                    or attrs.get("tl.work.logical_elements") != elements
                    or work.flops != sum(totals.values()) - totals.get("assignment", 0)
                ):
                    errors.append(
                        label + " pointwise histogram/domain quantities disagree"
                    )
            else:
                axis = attrs.get("tl.work.reduction_axis")
                if (
                    type(axis) is not int
                    or not 0 <= axis < len(work_dims)
                    or work_dims[axis] <= 0
                ):
                    errors.append(label + " reduction axis is invalid")
                    continue
                output = elements // work_dims[axis]
                combine = output * (work_dims[axis] - 1)
                if (
                    attrs.get("tl.work.reduced_elements"),
                    attrs.get("tl.work.output_elements"),
                    attrs.get("tl.work.combine_count"),
                    attrs.get("tl.work.finalize_count"),
                    work.flops,
                ) != (elements, output, combine, output, combine):
                    errors.append(label + " reduction quantities disagree")
        if work.kind in {"pointwise", "contraction", "reduction"} and work.bytes != 0:
            errors.append(label + " compute Work duplicates access bytes")
        if (
            work.kind == "transfer"
            and item.access.status == "complete"
            and isinstance(access, AccessProjectionSet)
        ):
            if work.bytes != max(access.read_bytes, access.write_bytes):
                errors.append(label + " transfer bytes disagree with logical access")
    return tuple(errors)
