"""Optional integration: repeat the same official source-cost/native pipeline."""

from dataclasses import asdict, replace
from types import SimpleNamespace

from .associate import select_inputs
from .source_identity import V1, V2, identity_view


def load_profile(entry):
    from tilesight_for_tilelang.model.api import profile_source_file
    return profile_source_file(**entry)


def prepare_manifest(entry):
    """Extract the shared semantic index without calling any cost model."""
    from tilesight_for_tilelang.contracts.core import KernelEntry
    from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.graph.regions import build_source_binding_context
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import EXPECTED_TILESIGHT_REVISION
    resolved = resolve_kernel_entry(KernelEntry(file=entry["file"], function=entry["function"], factory_args=entry["factory_args"],
        specialization=entry.get("specialization", {}), prim_func_name=entry.get("prim_func_name"), source_root=entry.get("source_root")))
    original = build_source_dag(resolved.prim_func, kernel_id=entry.get("kernel_id") or entry["function"],
                                specialization=entry.get("specialization", {}), source_ref=resolved.artifact.canonical_file)
    bindings = build_source_binding_context(original, scalar_parameters=entry["factory_args"], runtime_arguments=(), prim_func=resolved.prim_func)
    parameters = {**entry["factory_args"], **bindings.scalar_values}
    source, _, _ = prepare_source_values(original, parameters, entry.get("input_values", {}))
    profile = SimpleNamespace(source_dag=source, original_source_dag=original, binding_context=bindings,
                              entry=asdict(resolved.artifact), native=SimpleNamespace(upstream_revision=EXPECTED_TILESIGHT_REVISION, architecture="H200_SXM.microbench"))
    return make_manifest(profile, entry)


def context(profile, entry):
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    parameters = dict(entry.get("factory_args", {}))
    bindings = profile.binding_context
    if bindings:
        parameters.update(bindings.scalar_values)
    _, parameters, _ = prepare_source_values(profile.original_source_dag or profile.source_dag, parameters, entry.get("input_values", {}))
    shapes = {} if bindings is None else {b.buffer_fact_id: b.shape for b in bindings.buffer_shapes}
    return parameters, shapes


def make_manifest(profile, entry, *, schema_version=V2):
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.model.work.source import resolve_source_dimension
    parameters, shapes = context(profile, entry)
    launch = profile.source_dag.bundle.semantic.launch
    def dims(values):
        result = tuple(resolve_source_dimension(n, parameters) for n in values)
        if any(type(n) is not int or n <= 0 for n in result):
            raise ValueError("source launch is not statically resolved")
        return list(result + (1,) * (3 - len(result)))
    identity = {k: profile.entry.get(k) for k in ("source_file_hash", "factory_args_hash", "specialization_hash", "prim_func_structural_hash")}
    identity["analyzed_ir_sha256"] = profile.source_dag.normalization.analyzed_sha256
    if schema_version not in {V1, V2}:
        raise ValueError("unsupported source manifest version")
    process_evidence = {}
    if schema_version == V2:
        process_evidence["prim_func_structural_hash"] = identity.pop("prim_func_structural_hash")
    semantic = profile.source_dag.bundle.semantic
    from tilesight_for_tilelang.model.queries.phases import PhaseFactIndex
    phase_index = PhaseFactIndex.build(profile.source_dag.bundle)
    index = {"scope": "source semantic index; no measured Phase time", "operations": [{"id": op.id, "kind": op.kind, "region_id": op.region_id, "phase_ids": list(phase_index.direct_phase_ids_for_semantic_fact(op.id)), "access_ids": list(op.access_ids), "source_ref": op.source.source_ref} for op in semantic.operations],
             "phases": [{"id": phase.id, "semantic_region_ids": list(phase.semantic_region_ids)} for phase in profile.source_dag.graph.phases],
             "dependencies": [{"source": edge.source_phase_id, "target": edge.target_phase_id} for edge in profile.source_dag.graph.dependencies],
             "buffers": [{"id": b.id, "name": b.name, "scope": b.scope, "shape": list(b.shape), "dtype": b.dtype} for b in semantic.buffers]}
    manifest = {"schema_version": schema_version, "entry": entry,
            "source_identity": identity, "source_index": index,
            "stable_source_digest": content_digest(identity),
            "stable_context_digest": content_digest((parameters, shapes, entry.get("input_values", {}))),
            "identity_scope": "cross-process source/normalized-IR/inputs; full model bundle/context checked within joint execution",
            "grid": dims(launch.grid), "block": dims(launch.block), "sm_count": 132,
            "official_revision": profile.native.upstream_revision, "architecture": profile.native.architecture}
    if schema_version == V2:
        manifest["process_evidence"] = process_evidence
        manifest["identity_scope"] = "cross-process source/config/normalized IR; raw TVM hash and source index are process-local evidence"
        identity_view(manifest)
    return manifest


def run_joint(observation, entry, *, comparison_reference=None):
    from tilesight_for_tilelang.model.backends.tilesight.periodic import schedule_source_dag
    from tilesight_for_tilelang.model.backends.tilesight.native import model_source_native_latency
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import load_official_tilesight
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_grid import source_launch_residency
    profile = load_profile(entry)
    manifest = make_manifest(profile, entry, schema_version=observation["request"].get("source_manifest", {}).get("schema_version", V1))
    source = profile.source_dag
    parameters, shapes = context(profile, entry)
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
    from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
    inputs, decisions = select_inputs(observation, manifest, persistent=any(loop.persistent for loop in source.bundle.semantic.loops),
                                     model_source_digest=content_digest(encode_analysis_plan_bundle(source.bundle)),
                                     model_context_digest=periodic_source_context_digest(source, parameters, shapes, {}))
    observed_source = replace(source, observed_inputs=inputs)
    options = {"source_root": entry.get("tilesight_source_root"), "parameter_bindings": parameters, "buffer_shape_overrides": shapes, "scalar_buffer_values": {}}
    periodic = schedule_source_dag(observed_source, **options)
    native = model_source_native_latency(observed_source, periodic_projection=periodic, execution_region_plan=profile.execution_region_plan, **options)
    # Retain the exact projection consumed by native, including its finite and
    # periodic Work ownership. Never recost with a different reporting context.
    memory = native._memory_cost
    baseline_memory = profile.native._memory_cost
    if memory is not None and memory.digest() != native.memory_cost_digest:
        raise ValueError("native memory projection digest does not match consumed evidence")
    loaded = load_official_tilesight(options["source_root"])
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    spatial = source_launch_residency(observed_source, arch, parameters, {}, shapes)[3]
    from .comparison import environment_comparison
    # Composition remains comparison-only; the formal joint result uses native.
    selected = native.periodic_worst_order if native.scenario_results else native.periodic_best_order
    applied_memory = memory is not None and any(e.get("status") == "applied" for e in memory.observed_demand_evidence)
    applied_execution = inputs.execution is not None and native.status == "complete" and "observed_execution" in spatial
    return {"schema_version": "tilesight-joint-result/v1", "status": "complete" if native.status == "complete" and (applied_memory or applied_execution) else "partial",
            "source_manifest": manifest, "baseline": profile.payload(), "observed_model_inputs": asdict(inputs), "selection": decisions,
            "joint": {"tilesight_periodic": periodic.payload(), "tilesight_native_latency": native.payload(),
                      "memory_cost": memory.payload() if memory is not None else {"status": "unavailable", "reason": "native did not return a consumed memory projection"}, "execution": spatial,
                      "kernel_body_latency_s": None if selected is None else selected.kernel_body_s},
            "baseline_memory": None if baseline_memory is None else baseline_memory.payload(),
            "applied_execution": applied_execution, "applied_memory": applied_memory,
            "timing_scope": "kernel_body",
            "comparison_eligibility": environment_comparison(observation, comparison_reference, nominal_sm_hz=arch.max_freq),
            "limitations": ["NCU aggregate allocation estimates Phase demand; no measured Phase duration or overlap",
                            "official builtin capability is unchanged; measured frequency/utilization/duration never reprice costs",
                            "local/spill traffic outside semantic global accesses is not assigned to model phases"]}
