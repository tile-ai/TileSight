"""One source-intent choice for transfer costs and completion protocols."""

from dataclasses import replace
from functools import wraps

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.transfer_modeling import TransferModelingPlan, TransferModelingSelection, COMPILER_PUBLICATION_PROTOCOL

from tilesight_for_tilelang.model.semantics.catalog.async_copy import is_managed_async_copy
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface
from tilesight_for_tilelang.model.semantics.catalog.tma import tma_emits_arrival


def request_gap(operation) -> str | None:
    """Legacy request classifier; returned strings are NOT rejection policy."""
    if operation is None:
        return None
    if is_managed_async_copy(operation):
        return "managed_copy_actual_completion_unproved"
    surface = resolve_call_surface(operation.call_identity or "")
    if (surface and surface.synchronization_protocol == "tma_submit"
            and tma_emits_arrival(operation)):
        return "tma_bundled_arrival_unproved"
    return None


def _active_requests(source, requests, *, parameter_bindings=None,
                     scalar_buffer_values=None) -> tuple[tuple[str, str | None], ...]:
    """Check all possible CTA executions; exclude only proved inactive requests.

    A prepared tree's truth/extent facts belong to its saved input context.
    Changing that context requires preparing the original source again.
    """
    from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
    from tilesight_for_tilelang.model.work.source import resolve_source_integer_bindings

    semantic = source.bundle.semantic
    if not requests:
        return ()
    index = SourceSemanticIndex(semantic)
    axis_names = {name for axis in semantic.axes for name in (axis.name, axis.name.lower())}
    if axis_names.intersection(parameter_bindings or {}):
        return tuple((op.id, "transfer_request_external_axis_binding_unsupported")
                     for op, _ in requests)
    details = index.regions[semantic.root_region_id].source.details
    if details.get("workload_value_schema") == "1":
        stored = details.get("workload_parameters", {})
        if (scalar_buffer_values or any(key not in stored or stored[key] != value
                for key, value in (parameter_bindings or {}).items())):
            return tuple((op.id, "transfer_request_context_requires_reprepare")
                         for op, _ in requests)
    bindings = resolve_source_integer_bindings(
        semantic, dict(parameter_bindings or {}), scalar_buffer_values)
    # Do not turn one thread/CTA/iteration into a proof for the whole launch.
    # The legacy binding helper also supplies single-iteration axis names.
    integers = {key: value for key, value in bindings.items()
                if type(value) in (int, bool) and key not in axis_names}

    def zero_trip(region_id):
        for ancestor in index.ancestor_ids[region_id]:
            axis = index.axes.get(index.regions[ancestor].loop_axis_id)
            if axis is None:
                continue
            if axis.extent == 0:
                return True
            expression = axis.source.details.get("extent_expr_id")
            if expression is None:
                expression = next((loop.trip_count_expr_id for loop in semantic.loops
                                   if loop.axis_id == axis.id), None)
            if expression is not None:
                try:
                    if index.evaluate_expression(expression, integers) == 0:
                        return True
                except (ValueError, ArithmeticError):
                    pass  # Unknown is not proof of inactivity.
        return False

    return tuple((op.id, gap) for op, gap in requests
                 if index.region_enabled(op.region_id, integers) and not zero_trip(op.region_id))


def _barrier(operation):
    args = [a for a in operation.primitive_payload.arguments if a.role == "synchronization"] if operation.primitive_payload else []
    return args[0].semantic_fact_ids[0] if len(args) == 1 and len(args[0].semantic_fact_ids) == 1 else None


def transfer_selection(semantic, operation):
    """Select an intent as a pair; dynamic participant proofs belong to sync."""
    managed = is_managed_async_copy(operation)
    surface = resolve_call_surface(operation.call_identity or "")
    tma = bool(surface and surface.synchronization_protocol == "tma_submit")
    if not managed and not tma:
        return None
    accesses = {a.id: a for a in semantic.accesses}
    buffers = {b.id: b for b in semantic.buffers}
    operands = [accesses[a] for a in operation.access_ids]
    transport = "cp_async" if managed else "tma"
    reason = None
    if (len(operands) != 2 or {a.access_kind for a in operands} != {"read", "write"}
            or any(buffers[a.buffer_id].scope != "global" for a in operands if a.access_kind == "read")
            or any(buffers[a.buffer_id].scope not in {"shared", "dynamic_shared"} for a in operands if a.access_kind == "write")):
        reason = "transfer_intent_requires_global_to_shared"
    elif any(a.requested_transport != transport for a in operands):
        reason = "transfer_intent_transport_mismatch"
    elif any(
        (identity := buffers[a.buffer_id].source.details.get("storage_identity")) is not None
        and any(b.id != a.buffer_id and b.source.details.get("storage_identity") == identity
                for b in semantic.buffers)
        for a in operands
    ):
        # CopyGroups/data versions use semantic buffer IDs, not arbitrary view
        # byte mappings. Do not accept a new fallback through an unproved alias.
        reason = "transfer_storage_alias_mapping_unproved"
    leader = None
    if tma:
        values = [a.literal for a in operation.primitive_payload.arguments if a.name == "leader_scope_threads"] if operation.primitive_payload else []
        if values:
            if len(values) != 1 or type(values[0]) is not int or values[0] <= 0 or values[0] % 32:
                reason = "invalid_tma_leader_scope"
            else:
                leader = values[0]
    return TransferModelingSelection(
        operation.id, tuple(operation.access_ids), "unsupported" if reason else "selected", transport,
        "explicit_commit_wait_cta_publish" if managed else
        "explicit_mbarrier_wait_with_bundled_elected_arrival" if tma_emits_arrival(operation) else "explicit_mbarrier_wait",
        bool(tma and tma_emits_arrival(operation)), leader, _barrier(operation) if tma else None,
        (operation.id, operation.region_id, *operation.access_ids), reason,
    )


def _candidate_operations(semantic, active_ids=None):
    bundled = {b for op in semantic.operations if request_gap(op) == "tma_bundled_arrival_unproved"
               and (active_ids is None or op.id in active_ids)
               if (b := _barrier(op)) is not None}
    return tuple(op for op in semantic.operations if request_gap(op) is not None
                 or (_barrier(op) in bundled and resolve_call_surface(op.call_identity or "")
                     and resolve_call_surface(op.call_identity or "").synchronization_protocol == "tma_submit"))


def resolve_transfer_modeling(source, *, parameter_bindings=None, scalar_buffer_values=None):
    semantic = source.bundle.semantic
    # Ordinary explicit TMA is included only when a bundled arrival may collect
    # its completion. This closes the emit_arrive=0 predecessor loophole while
    # preserving unrelated, previously supported TMA contracts.
    seeds = tuple((op, None) for op in semantic.operations if request_gap(op) is not None)
    active_seeds = dict(_active_requests(source, seeds, parameter_bindings=parameter_bindings,
                                       scalar_buffer_values=scalar_buffer_values))
    candidates = _candidate_operations(semantic, active_seeds)
    if not candidates:
        return TransferModelingPlan("", "", (), "")  # no whole-graph hashing on unrelated kernels
    active = dict(_active_requests(source, tuple((op, None) for op in candidates),
        parameter_bindings=parameter_bindings, scalar_buffer_values=scalar_buffer_values))
    records = []
    for op in candidates:
        record = transfer_selection(semantic, op)
        if getattr(source, "source_evidence", None) is not None:
            record = replace(record, basis="high_level_ir_assumption")
        if op.id not in active:
            record = replace(record, status="inactive", reason="proved_inactive_in_bound_source_context")
        elif active[op.id] is not None:
            record = replace(record, status="unsupported", reason=active[op.id])
        records.append(record)
    from tilesight_for_tilelang.contracts.source.regions import SourceBindingContext, SourceBinding, ScalarBufferValueBinding
    root = next(r for r in semantic.regions if r.id == semantic.root_region_id)
    parameters = {**root.source.details.get("workload_parameters", {}), **(parameter_bindings or {})}
    context = SourceBindingContext(
        tuple(SourceBinding(k, v, "python_parameter", (f"python:{k}",)) for k, v in sorted(parameters.items())), (),
        tuple(ScalarBufferValueBinding(k, v, "explicit_scalar_buffer", (k,)) for k, v in sorted((scalar_buffer_values or {}).items())))
    from tilesight_for_tilelang.model.semantics.catalog.wait_publication import compiler_wait_publication
    policy = (compiler_wait_publication(source)
              if any(s.transport == "cp_async" and s.status == "selected" for s in records) else None)
    if policy is not None:
        records = [replace(s, completion_protocol=COMPILER_PUBLICATION_PROTOCOL)
                   if s.transport == "cp_async" else s for s in records]
    return TransferModelingPlan(content_digest(semantic), content_digest(source.graph), tuple(records), content_digest(context),
                               "source-transfer-modeling/v2" if policy else "source-transfer-modeling/v1", policy)


def unproved_transfer_requests(source, *, parameter_bindings=None, scalar_buffer_values=None):
    plan = resolve_transfer_modeling(source, parameter_bindings=parameter_bindings,
                                    scalar_buffer_values=scalar_buffer_values)
    return tuple((s.operation_id, s.reason) for s in plan.active if s.status == "unsupported")


def access_transport_choices(semantic):
    """One per-projection index, shared selector and no per-access graph scans."""
    choices = {}
    for op in _candidate_operations(semantic):
        selected = transfer_selection(semantic, op)
        if selected.status != "selected":
            continue  # Work/topology remains inspectable; execution entries reject the gap.
        for aid in selected.access_ids:
            if aid in choices:
                raise ValueError(f"transfer_access_owner_ambiguous:{aid}")
            choices[aid] = selected.transport
    return choices


def record_transfer_modeling(function):
    """Attach the choice actually checked at an entry, including failed results."""
    @wraps(function)
    def wrapped(source_dag, *args, **kwargs):
        plan = resolve_transfer_modeling(source_dag,
            parameter_bindings=kwargs.get("parameter_bindings"),
            scalar_buffer_values=kwargs.get("scalar_buffer_values"))
        result = function(source_dag, *args, **kwargs)
        return replace(result, transfer_modeling=plan) if plan.selections else result
    return wrapped


def report_transfer_modeling(source, *projections):
    """Project consumed choices; reporting never re-executes a selector."""
    plans = [p.transfer_modeling for p in projections if getattr(p, "transfer_modeling", None) is not None]
    if not plans:
        return None
    plan = plans[0]
    if (any(p != plan for p in plans[1:]) or plan.semantic_digest != content_digest(source.bundle.semantic)
            or plan.bound_schedule_digest != content_digest(source.graph)):
        raise ValueError("report_transfer_modeling_input_mismatch")
    return plan.payload()
