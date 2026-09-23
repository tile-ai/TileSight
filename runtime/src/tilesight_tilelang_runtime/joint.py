"""Optional integration: repeat the same official source-cost/native pipeline."""

from dataclasses import asdict, replace

from .associate import select_inputs
from .source_identity import V4, COMPILED_MANIFEST_VERSIONS


def load_profile(entry):
    from tilesight_for_tilelang.model.api import profile_source_file
    return profile_source_file(**entry)


def _check_entry(prepared, entry):
    from tilesight_for_tilelang.model.api import normalize_analysis_request, validate_prepared_source
    if entry.get("runtime_arguments") or prepared.has_live_runtime_arguments:
        raise ValueError("joint requires explicit JSON input metadata, not live runtime_arguments")
    validate_prepared_source(prepared)
    if prepared.request is None or prepared.request.canonical() != normalize_analysis_request(entry).canonical():
        raise ValueError("joint entry request differs from prepared source")


def manifest_from_prepared(prepared, *, official_revision=None, architecture="H200_SXM.microbench"):
    from .preparation import prepare_runtime, RuntimePreparation
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import EXPECTED_TILESIGHT_REVISION
    runtime = prepared if isinstance(prepared, RuntimePreparation) else prepare_runtime(prepared)
    return runtime.manifest(
        official_revision=official_revision or EXPECTED_TILESIGHT_REVISION, architecture=architecture)


def prepare_manifest(entry, *, prepared=None, runtime_prepared=None):
    """Compatibility orchestration: one public prepare, then a pure projection."""
    if entry.get('analysis_path') == 'auto':
        raise ValueError('runtime requires an explicit middle-ir or high-ir path, not pending auto selection')
    from tilesight_for_tilelang.model.api import prepare_source_file
    prepared = prepared if prepared is not None else prepare_source_file(**entry)
    _check_entry(prepared, entry)
    if runtime_prepared is not None and runtime_prepared.model is not prepared:
        raise ValueError('runtime preparation belongs to another model')
    return manifest_from_prepared(runtime_prepared if runtime_prepared is not None else prepared)


def context(profile, entry):
    prepared = getattr(profile, "prepared", None)
    if prepared is None or prepared.source_dag is not profile.source_dag:
        raise ValueError("joint requires the exact prepared compiled analysis")
    _check_entry(prepared, entry)
    return prepared.parameters, prepared.buffer_shapes


def make_manifest(profile, entry, *, schema_version=None):
    context(profile, entry)
    if schema_version is not None and schema_version not in COMPILED_MANIFEST_VERSIONS:
        raise ValueError("compiled joint requires manifest v4/v5; legacy observations are report-only")
    result = manifest_from_prepared(profile.prepared, official_revision=profile.native.upstream_revision,
                                  architecture=profile.native.architecture)
    if schema_version is not None and result['schema_version'] != schema_version:
        raise ValueError('manifest version differs from selected analysis request')
    return result


def run_joint(observation, entry, *, comparison_reference=None):
    if entry.get('analysis_path') == 'auto':
        raise ValueError('joint requires an explicit middle-ir or high-ir path')
    from tilesight_for_tilelang.model.backends.tilesight.periodic import schedule_source_dag
    from tilesight_for_tilelang.model.backends.tilesight.native import model_source_native_latency
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import load_official_tilesight
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_grid import source_launch_residency
    if observation["request"].get("source_manifest", {}).get("schema_version") not in COMPILED_MANIFEST_VERSIONS:
        raise ValueError("legacy runtime observation lacks compiled v4/v5 identity; report-only, re-capture matching configuration")
    profile = load_profile(entry)
    try:
        manifest = make_manifest(profile, entry)
    except ValueError as error:
        if getattr(error, "code", None) != "RUNTIME_ASSOCIATION_UNPROVED":
            raise
        from .contracts import digest
        return {"schema_version": "tilesight-joint-result/v1", "status": "not_eligible",
                "observation_digest": digest(observation),
                "baseline": profile.payload(), "model_status": profile.native.status,
                "joint_status": "not_eligible", "reason_code": error.code, "reason": str(error),
                "applied_execution": False, "applied_memory": False}
    source = profile.source_dag
    parameters, shapes = context(profile, entry)
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
    from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
    inputs, decisions = select_inputs(observation, manifest, persistent=any(loop.persistent for loop in source.bundle.semantic.loops),
                                     model_source_digest=content_digest(encode_analysis_plan_bundle(source.bundle)),
                                     model_context_digest=periodic_source_context_digest(source, parameters, shapes, {}))
    from tilesight_for_tilelang.model.frontend.device_execution import register_runtime_feedback
    register_runtime_feedback(source, inputs, parameters, shapes)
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
