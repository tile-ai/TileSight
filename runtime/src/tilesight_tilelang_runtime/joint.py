"""Optional integration: repeat the same official source-cost/native pipeline."""

from dataclasses import asdict, replace
from types import SimpleNamespace

from .associate import select_inputs
from .source_identity import V1, V2, V3, identity_view


def load_profile(entry):
    from tilesight_for_tilelang.model.api import profile_source_file
    return profile_source_file(**entry)


def prepare_manifest(entry, *, prepared=None):
    """Extract the shared semantic index without calling any cost model."""
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import EXPECTED_TILESIGHT_REVISION
    prepared = prepared or prepare_source_file(**entry)
    profile = SimpleNamespace(source_dag=prepared.source_dag, original_source_dag=prepared.original_source_dag,
                              binding_context=prepared.binding_context, prepared=prepared,
                              entry=prepared.entry, native=SimpleNamespace(upstream_revision=EXPECTED_TILESIGHT_REVISION, architecture="H200_SXM.microbench"))
    return make_manifest(profile, entry)


def context(profile, entry):
    prepared = getattr(profile, "prepared", None)
    if prepared is None or prepared.source_dag is not profile.source_dag:
        raise ValueError("joint requires the exact prepared compiled analysis")
    from tilesight_for_tilelang.model.api import file_request_identity, validate_prepared_source
    validate_prepared_source(prepared)
    if entry.get("runtime_arguments") or prepared.has_live_runtime_arguments:
        raise ValueError("joint requires explicit JSON input metadata, not live runtime_arguments")
    if prepared.file_request_json != file_request_identity(entry):
        raise ValueError("joint entry request differs from prepared source")
    return prepared.parameters, prepared.buffer_shapes


def make_manifest(profile, entry, *, schema_version=V3):
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.model.work.source import resolve_source_dimension
    parameters, shapes = context(profile, entry)
    launch = profile.source_dag.bundle.device_execution
    if schema_version != V3 or launch is None:
        raise ValueError("compiled joint requires manifest v3; legacy observations are report-only without migration evidence")
    def dims(values):
        result = tuple(resolve_source_dimension(n, parameters) for n in values)
        if any(type(n) is not int or n <= 0 for n in result):
            raise ValueError("source launch is not statically resolved")
        return list(result + (1,) * (3 - len(result)))
    identity = {k: profile.entry.get(k) for k in ("source_file_hash", "factory_args_hash", "specialization_hash", "prim_func_structural_hash")}
    identity["analyzed_ir_sha256"] = profile.source_dag.normalization.analyzed_sha256
    process_evidence = {}
    if schema_version == V3:
        process_evidence["prim_func_structural_hash"] = identity.pop("prim_func_structural_hash")
    import json
    compiler = json.loads(launch.compile_identity_json)
    identity["compile_identity_sha256"] = content_digest(compiler)
    identity.update({f"{name}_ir_sha256": value for name, value in launch.artifact_hashes})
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
            "device_kernel": launch.device_symbol,
            "compile_identity": compiler,
            "execution_facts": {"dynamic_shared_bytes": launch.dynamic_shared_bytes,
                                "status": launch.status, "selected_shared_bytes": launch.selected_shared_bytes,
                                "field_sources": [list(item) for item in launch.field_sources],
                                "allocations": [asdict(a) for a in launch.allocations],
                                "mechanisms": list(launch.mechanisms), "cluster": list(launch.cluster)},
            "official_revision": profile.native.upstream_revision, "architecture": profile.native.architecture}
    if schema_version == V3:
        manifest["process_evidence"] = process_evidence
        manifest["identity_scope"] = "exact source/compiler/config/input and complete captured IR digests; no approximate cross-process match"
        identity_view(manifest)
    return manifest


def run_joint(observation, entry, *, comparison_reference=None):
    from tilesight_for_tilelang.model.backends.tilesight.periodic import schedule_source_dag
    from tilesight_for_tilelang.model.backends.tilesight.native import model_source_native_latency
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import load_official_tilesight
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_grid import source_launch_residency
    if observation["request"].get("source_manifest", {}).get("schema_version") != V3:
        raise ValueError("legacy runtime observation lacks compiled v3 identity; report-only, re-capture matching configuration")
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
