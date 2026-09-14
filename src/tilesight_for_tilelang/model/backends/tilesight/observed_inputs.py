"""Select observed demand before official costing, preserving semantic facts."""

from dataclasses import asdict, replace
from math import isclose, prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.model_observation import ObservedCacheCounts, ObservedModelInputs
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


def _lsu_read_set(semantic, records, directions):
    """Prove the complete counter contributor set using source facts, not defaults."""
    from tilesight_for_tilelang.model.lowering.work import _is_direct_ldst_semantics
    accesses = {a.id: a for a in semantic.accesses}
    buffers = {b.id: b for b in semantic.buffers}
    calls = {c.id: c for c in semantic.calls}
    operations = {}
    for op in semantic.operations:
        for key in op.access_ids:
            operations.setdefault(key, []).append(op)
    paths, proof = {}, []
    for access in accesses.values():
        if buffers[access.buffer_id].scope != "global" or access.access_kind != "read":
            continue
        requested = access.requested_transport
        reason = None
        if requested == "tma":
            paths[access.id] = "tma"
            reason = "explicit semantic TMA transport"
        elif requested in {"scalar_ldst", "vector_ldst"}:
            paths[access.id] = "lsu_global"
            reason = "explicit semantic LDST transport"
        elif requested is None:
            ops = operations.get(access.id, [])
            if len(ops) == 1:
                op = ops[0]
                if _is_direct_ldst_semantics(op, access, buffers[access.buffer_id]):
                    reason = "direct source LDST expression semantics"
                elif op.kind == "copy":
                    call = calls.get(op.call_occurrence_id)
                    targets = [accesses[k] for k in op.access_ids if accesses[k].access_kind == "write"]
                    if call is not None and call.operator_identity == "tl.tileop.copy" and call.resolution == "exact" and len(targets) == 1 and buffers[targets[0].buffer_id].scope in {"local", "fragment", "register"}:
                        reason = "exact global-to-private-register copy semantics"
                if reason:
                    paths[access.id] = "lsu_global"
        if reason is None:
            return [], proof, "unclassified_global_read_counter_contributor"
        proof.append({"access_id": access.id, "path": paths[access.id], "reason": reason})
    indices = []
    for i, item in enumerate(records):
        if directions[i] != "read":
            continue
        kinds = {paths.get(k) for k in item.semantic_access_ids}
        if kinds == {"lsu_global"}:
            indices.append(i)
        elif kinds != {"tma"}:
            return [], proof, "cache_record_merges_counter_paths"
    return indices, proof, None


def select_memory_demands(source, cache_accesses, source_work, parameters, shapes, scalars, *, cache_bindings=(), source_occurrences=None):
    """Allocate a measured kernel total across same-scope source demand records.

    A factor scales bytes of one resource/direction set, never Phase latency.
    Per-access occurrence counts provide the normalization back to per-CTA Work.
    """
    inputs = validate_source(source)
    if inputs is None or not (inputs.traffic or inputs.cache_counts):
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
    if uncounted_owners and source_occurrences is None:
        return {}, ({"status": "not_applied", "reason": "cache_request_count_excludes_external_occurrences",
                     "owners": sorted({e.applied_multiplier_owner for e in uncounted_owners})},)
    if streaming and external_time and source_occurrences is None:
        return {}, ({"status": "not_applied", "reason": "streaming_external_occurrence_count_unproved"},)
    grid = getattr(inputs.execution, "grid", None)
    if streaming and grid is None:
        return {}, ({"status": "not_applied", "reason": "streaming_grid_missing"},)
    counts = [float(prod(grid)) if a.transport.startswith("source_no_reuse") else a.request_count for a in cache_accesses]
    occurrence_proofs = ({},) * len(counts)
    if source_occurrences is not None:
        from .observed_occurrences import finite_occurrences
        counts, occurrence_proofs, reason = finite_occurrences(
            cache_accesses, cache_bindings, source_work, source_occurrences, grid,
            source_digest=inputs.source_digest, context_digest=context)
        if reason:
            return {}, ({"status": "not_applied", "reason": reason},)
        if external_time and not uncounted_owners and not streaming:
            from .observed_occurrences import periodic_occurrences
            other, _, other_reason = periodic_occurrences(
                source.bundle.semantic, cache_accesses, cache_bindings, source_work.multiplicity, grid)
            if other_reason is None and other != counts:
                return {}, ({"status": "not_applied", "reason": "finite_periodic_occurrence_conflict"},)
    elif external_time:
        from .observed_occurrences import periodic_occurrences
        counts, occurrence_proofs, reason = periodic_occurrences(
            source.bundle.semantic, cache_accesses, cache_bindings, source_work.multiplicity, grid)
        if reason:
            return {}, ({"status": "not_applied", "reason": reason},)
    directions = []
    for item in cache_accesses:
        modes = {accesses[k].access_kind for k in item.semantic_access_ids}
        directions.append(next(iter(modes)) if len(modes) == 1 and modes <= {"read", "write"} else "mixed")
    if "mixed" in directions:
        return {}, ({"status": "not_applied", "reason": "mixed_access_direction_not_separable"},)
    fields = {"ddr": "ddr_bytes_per_phase_occurrence", "l2": "l2_bytes_per_phase_occurrence"}
    overrides, evidence = {}, []
    for observed in (*inputs.traffic, *inputs.cache_counts):
        derived = isinstance(observed, ObservedCacheCounts)
        indices = [i for i, d in enumerate(directions) if d == observed.direction]
        proof, problem = [], None
        if derived:
            indices, proof, problem = _lsu_read_set(source.bundle.semantic, cache_accesses, directions)
        weights = [float(getattr(cache_accesses[i], fields[observed.resource])) * counts[i] for i in indices]
        total = sum(weights)
        record = {"observation": {**asdict(observed), "bytes": observed.bytes}, "scope": f"kernel {observed.resource}/{observed.direction}/{observed.path} access set", "source_total_bytes": total,
                  "status": "not_applied", "allocation_semantics": "source-demand-proportional estimate; not measured phase traffic", "members": []}
        if derived:
            record.update(path_proof=proof, derivation={"formula": "(total_sectors - hit_sectors) * 32", "miss_sectors": observed.total_sectors - observed.hit_sectors,
                "hit_rate": observed.hit_sectors / observed.total_sectors, "consumer": "official make_op_group l2_io bytes",
                "not_equivalent_to": ["L1.5 hit rate", "all-client L2 flow", "DRAM bytes"],
                "source": "https://docs.nvidia.com/nsight-compute/ProfilingGuide/#memory-tables"},
                excluded_paths=[p for p in proof if p["path"] != "lsu_global"])
        if problem:
            record["reason"] = problem
            evidence.append(record)
            continue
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
                                      "occurrence_proof": occurrence_proofs[i],
                                      "adopted_kernel_bytes": selected, "adopted_per_occurrence_bytes": per_occurrence})
        if not isclose(allocated, observed.bytes, rel_tol=1e-12, abs_tol=1e-6):
            raise ValueError("observed traffic allocation failed conservation")
        record.update(status="applied", allocated_total_bytes=allocated, owner=f"{observed.resource}/{observed.direction}/{observed.path}")
        evidence.append(record)
    return overrides, tuple(evidence)
