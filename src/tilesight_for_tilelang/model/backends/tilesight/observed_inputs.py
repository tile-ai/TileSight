"""Select observed demand before official costing, preserving semantic facts."""

from dataclasses import asdict, replace
from math import isclose, prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.model_observation import ObservedModelInputs
from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle


def validate_source(source):
    inputs = getattr(source, "observed_inputs", None)
    if inputs is None:
        return None
    if not isinstance(inputs, ObservedModelInputs):
        raise TypeError("observed_inputs must be an ObservedModelInputs contract")
    if inputs.source_digest != content_digest(encode_analysis_plan_bundle(source.bundle)):
        raise ValueError("observed input source identity mismatch")
    return inputs


def select_memory_demands(source, cache_accesses, source_work, parameters, shapes, scalars):
    """Allocate a measured kernel total across same-scope source demand records.

    A factor scales bytes of one resource/direction set, never Phase latency.
    Per-access occurrence counts provide the normalization back to per-CTA Work.
    """
    inputs = validate_source(source)
    if inputs is None or not inputs.traffic:
        return {}, ()
    from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
    context = periodic_source_context_digest(replace(source, observed_inputs=None), parameters, shapes, scalars)
    if inputs.context_digest != context:
        return {}, ({"status": "not_applied", "reason": "heterogeneous_cost_context", "context_digest": context},)
    accesses = {a.id: a for a in source.bundle.semantic.accesses}
    buffers = {b.id: b for b in source.bundle.semantic.buffers}
    owners = {}
    for i, item in enumerate(cache_accesses):
        for access_id in item.semantic_access_ids:
            if access_id in owners:
                return {}, ({"status": "not_applied", "reason": "cache_access_has_multiple_owners"},)
            owners[access_id] = i
    expected = {a.id for a in accesses.values() if buffers[a.buffer_id].scope == "global"}
    if expected != set(owners):
        return {}, ({"status": "not_applied", "reason": "global_access_scope_not_complete", "unowned": sorted(expected - set(owners))},)
    # Streaming evidence has no model-cache request count. Only a fully collapsed
    # per-CTA Work context is accepted; all temporal factors must already own Work.
    streaming = any(a.transport.startswith("source_no_reuse") for a in cache_accesses)
    external_time = [e for e in source_work.multiplicity.entries if e.applied_multiplier_owner in {"finite_region", "periodic_iteration", "persistent_assignment", "actor_instances"}]
    uncounted_owners = [e for e in external_time if e.applied_multiplier_owner != "periodic_iteration"]
    if uncounted_owners:
        return {}, ({"status": "not_applied", "reason": "cache_request_count_excludes_external_occurrences",
                     "owners": sorted({e.applied_multiplier_owner for e in uncounted_owners})},)
    if streaming and external_time:
        return {}, ({"status": "not_applied", "reason": "streaming_external_occurrence_count_unproved"},)
    grid = getattr(inputs.execution, "grid", None)
    if streaming and grid is None:
        return {}, ({"status": "not_applied", "reason": "streaming_grid_missing"},)
    counts = [float(prod(grid)) if a.transport.startswith("source_no_reuse") else a.request_count for a in cache_accesses]
    directions = []
    for item in cache_accesses:
        modes = {accesses[k].access_kind for k in item.semantic_access_ids}
        directions.append(next(iter(modes)) if len(modes) == 1 and modes <= {"read", "write"} else "mixed")
    if "mixed" in directions:
        return {}, ({"status": "not_applied", "reason": "mixed_access_direction_not_separable"},)
    fields = {"ddr": "ddr_bytes_per_phase_occurrence", "l2": "l2_bytes_per_phase_occurrence"}
    overrides, evidence = {}, []
    for observed in inputs.traffic:
        indices = [i for i, d in enumerate(directions) if d == observed.direction]
        weights = [float(getattr(cache_accesses[i], fields[observed.resource])) * counts[i] for i in indices]
        total = sum(weights)
        record = {"observation": asdict(observed), "scope": "kernel resource/direction/all-path access set", "source_total_bytes": total,
                  "status": "not_applied", "allocation_semantics": "source-demand-proportional estimate; not measured phase traffic", "members": []}
        if total <= 0 or any(counts[i] <= 0 for i in indices):
            record["reason"] = "no_positive_source_weight"
            evidence.append(record)
            continue
        allocated = 0.0
        for position, (i, weight) in enumerate(zip(indices, weights)):
            item = cache_accesses[i]
            selected = observed.bytes - allocated if position == len(indices) - 1 else observed.bytes * weight / total
            allocated += selected
            per_occurrence = selected / counts[i]
            delta = per_occurrence - float(getattr(item, fields[observed.resource]))
            key = (item.phase_id, observed.resource)
            overrides[key] = overrides.get(key, 0.0) + delta
            record["members"].append({"phase_id": item.phase_id, "access_ids": item.semantic_access_ids,
                                      "path": item.transport, "weight_bytes": weight, "weight_fraction": weight / total,
                                      "occurrences": counts[i], "source_per_occurrence_bytes": getattr(item, fields[observed.resource]),
                                      "adopted_kernel_bytes": selected, "adopted_per_occurrence_bytes": per_occurrence})
        if not isclose(allocated, observed.bytes, rel_tol=1e-12, abs_tol=1e-6):
            raise ValueError("observed traffic allocation failed conservation")
        record.update(status="applied", allocated_total_bytes=allocated, owner=f"{observed.resource}/{observed.direction}/{observed.path}")
        evidence.append(record)
    return overrides, tuple(evidence)
