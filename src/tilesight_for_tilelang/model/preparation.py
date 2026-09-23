"""Live prepared analysis and its pure runtime snapshot; no second preparation."""
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from tilesight_for_tilelang.contracts import canonical_json, content_digest
from tilesight_for_tilelang.contracts.analysis import AnalysisRequest
from tilesight_for_tilelang.contracts.codec.json import strict_json_loads


@dataclass(frozen=True)
class PreparedAnalysis:
    source_dag: Any
    original_source_dag: Any
    binding_context: Any
    value_analysis: Any
    parameters: dict
    buffer_shapes: dict
    entry: dict
    capture: Any
    model_parameters: dict
    input_values: dict
    request: AnalysisRequest | None = None
    has_live_runtime_arguments: bool = False
    binding_sources: dict = field(default_factory=dict)
    builder: Any = None
    source_snapshot: Any = None

    @property
    def file_request_json(self):
        return self.request.canonical() if self.request is not None and self.request.data["kind"] == "file" else None

    def payload(self):
        return {"entry": self.entry, "capture": None if self.capture is None else self.capture.payload(),
                "device_execution": None if self.source_dag.bundle.device_execution is None else asdict(self.source_dag.bundle.device_execution),
                "execution_selection": None if self.source_dag.bundle.execution_selection is None else asdict(self.source_dag.bundle.execution_selection),
                "runtime_eligibility": _runtime_eligibility(self),
                "parameters": self.parameters, "buffer_shapes": self.buffer_shapes,
                "input_values": self.input_values,
                "analysis_request": None if self.request is None else self.request.payload(),
                **({"source_evidence": self.source_snapshot.payload()} if self.source_snapshot is not None else {})}


PreparedSourceAnalysis = PreparedAnalysis
_VERIFIED_REQUESTS = set()


def _request_proof(prepared):
    return content_digest((prepared.request.data, prepared.source_dag.bundle.execution_selection,
                           prepared.source_dag.bundle.device_execution, id(prepared.source_dag.snapshot),
                           prepared.entry, prepared.has_live_runtime_arguments, prepared.input_values,
                           prepared.parameters, prepared.buffer_shapes, prepared.model_parameters,
                           prepared.value_analysis.inputs, prepared.binding_sources,
                           None if prepared.source_snapshot is None else prepared.source_snapshot.digest(),
                           getattr(prepared.source_dag, "source_evidence", None)))


def _bind_prepared_request(prepared, request, *, entry=None):
    """Only the preparation producer registers the request it actually executed."""
    validate_prepared_source(prepared, _allow_unbound=prepared.request is None)
    result = replace(prepared, request=request, entry=prepared.entry if entry is None else entry)
    _VERIFIED_REQUESTS.add(_request_proof(result))
    return result


def validate_prepared_source(prepared, *, _allow_unbound=False):
    from .frontend.device_execution import (_validate_context_bindings, register_prepared_environment,
                                             select_device_execution)
    context = _validate_context_bindings(prepared.source_dag, prepared.parameters, prepared.buffer_shapes, {})
    selection = prepared.source_dag.bundle.execution_selection
    if prepared.source_snapshot is not None:
        from .frontend.high_ir import validate_high_ir_source
        if prepared.capture is not None:
            raise ValueError("high-level preparation cannot borrow a middle capture")
        validate_high_ir_source(prepared.source_dag, prepared.source_snapshot)
        if prepared.request is not None and prepared.request.analysis_path not in ("high-ir", "auto"):
            raise ValueError("high-level facts differ from verified preparation request path")
    else:
        if getattr(prepared.source_dag, "source_evidence", None) is not None:
            raise ValueError("high-level source requires its verified preparation snapshot")
        if prepared.capture is None or selection is None or selection.artifact_hashes != prepared.capture.artifact_hashes or selection.compile_identity_json != prepared.capture.compile_identity_json:
            raise ValueError("prepared capture and execution context differ")
        if selection.workload_digest != content_digest((prepared.parameters, prepared.buffer_shapes, {})):
            raise ValueError("compiled execution input mismatch")
        if selection.semantic_digest != content_digest(prepared.source_dag.bundle.semantic):
            raise ValueError("compiled execution prepared semantic mismatch")
        prepared.capture.verify()
        expected_selection, expected = select_device_execution(prepared.capture, prepared.source_dag, prepared.parameters, prepared.buffer_shapes)
        if expected != context or expected_selection != selection:
            raise ValueError("prepared execution fields differ from captured compiler evidence")
        if prepared.request is not None and prepared.request.analysis_path not in ("middle-ir", "auto"):
            raise ValueError("middle facts differ from verified preparation request path")
    if (prepared.source_dag.quantity_context != prepared.value_analysis
            or prepared.value_analysis.model_digest != prepared.source_dag.assessment.bundle_digest):
        raise ValueError("quantity context differs from verified preparation")
    if prepared.request is None and not _allow_unbound:
        raise ValueError("prepared analysis is missing its verified preparation request")
    if prepared.request is not None and _request_proof(prepared) not in _VERIFIED_REQUESTS:
        raise ValueError("prepared request or entry differs from its verified preparation")
    register_prepared_environment(prepared.source_dag, prepared.parameters, prepared.buffer_shapes)


def _runtime_eligibility(prepared):
    selection = prepared.source_dag.bundle.execution_selection
    eligible = selection is not None and selection.status == "adopted" and prepared.source_dag.bundle.device_execution is not None
    return {"status": "eligible" if eligible else "not_eligible",
            "reason_code": "DEVICE_ASSOCIATION_PROVED" if eligible else "RUNTIME_ASSOCIATION_UNPROVED",
            "reason": "unique device execution mapping adopted" if eligible else "selected model has no adopted unique device execution mapping"}


def require_runtime_eligibility(prepared):
    from .frontend.capture import CaptureError
    validate_prepared_source(prepared)
    eligibility = _runtime_eligibility(prepared)
    if eligibility["status"] != "eligible":
        raise CaptureError(eligibility["reason_code"], eligibility["reason"])


def prepared_manifest_snapshot(prepared, *, official_revision, architecture, sm_count=132):
    """Project verified live facts; encoding and identity rules belong to contracts."""
    if not isinstance(prepared, PreparedAnalysis):
        raise ValueError("manifest requires selected prepared analysis, not pending candidates")
    require_runtime_eligibility(prepared)
    return _prepared_manifest_with_execution(prepared, prepared.source_dag.bundle.device_execution,
        official_revision=official_revision, architecture=architecture, sm_count=sm_count)


def _prepared_manifest_with_execution(prepared, launch, *, official_revision, architecture, sm_count=132):
    """Pure projection shared by verified middle and high runtime producers.

    The caller must validate the live capture/launch association. This does not
    attach device facts to, or replace, the selected model's semantic graph.
    """
    validate_prepared_source(prepared)
    from tilesight_for_tilelang.contracts.codec.source_manifest import effective_compile_identity, effective_bound_inputs, encode_source_manifest
    from tilesight_for_tilelang.contracts.runtime.source import V4, V5
    from .queries.phases import PhaseFactIndex
    from .values.resolver import external_scalar_registry, external_scalar_id
    if prepared.has_live_runtime_arguments:
        raise ValueError("joint requires explicit JSON input metadata, not live runtime_arguments")
    if prepared.request is None or prepared.request.data["kind"] != "file":
        raise ValueError("runtime manifest requires a prepared file analysis request")
    source = prepared.source_dag
    compiler = strict_json_loads(launch.compile_identity_json)
    effective = effective_compile_identity(compiler)
    identity = {k: prepared.entry[k] for k in ("source_file_hash", "factory_args_hash", "specialization_hash")}
    identity.update(analyzed_ir_sha256=source.normalization.analyzed_sha256, compile_identity_sha256=content_digest(effective))
    identity.update({f"{name}_ir_sha256": value for name, value in launch.artifact_hashes})
    semantic = source.bundle.semantic
    external = {}
    root = next(region for region in semantic.regions if region.id == semantic.root_region_id)
    dtypes = {("parameter", spec["index"]): spec["dtype"] for spec in root.source.details.get("scalar_parameters", ())}
    for expression in semantic.expressions:
        key = external_scalar_id(expression.source.details)
        if key is not None:
            if key in dtypes and dtypes[key] != expression.dtype:
                raise ValueError("external scalar identity has conflicting IR dtypes")
            dtypes[key] = expression.dtype
    aliases = {"parameters": {}, "input_values": {}}
    for name, identities in external_scalar_registry(semantic).items():
        if name in prepared.parameters:
            if len(identities) != 1:
                raise ValueError("ambiguous prepared external identity")
            identity_key = next(iter(identities))
            external[identity_key] = prepared.parameters[name]
            aliases["parameters"][name] = list(identity_key)
    for row in prepared.value_analysis.inputs:
        external_key = row.get("external_identity")
        if external_key is None and "parameter_index" in row and "value" in row:
            external_key = ("parameter", row["parameter_index"])
        if external_key is not None:
            key, value = tuple(external_key), row["value"]
            if key in external and canonical_json(external[key]) != canonical_json(value):
                raise ValueError("prepared scalar identity conflicts with input evidence")
            external[key] = value
            aliases["input_values"][row["name"]] = list(key)
    bound = {"parameters": prepared.parameters, "buffer_shapes": prepared.buffer_shapes,
             "input_values": prepared.input_values,
             "external_bindings": [{"identity": list(key), "dtype": dtypes[key], "value": value} for key, value in sorted(external.items())],
             "binding_aliases": aliases}
    phases = PhaseFactIndex.build(source.bundle)
    index = {"scope": "source semantic index; no measured Phase time",
             "operations": [{"id": op.id, "kind": op.kind, "region_id": op.region_id,
                "phase_ids": list(phases.direct_phase_ids_for_semantic_fact(op.id)),
                "access_ids": list(op.access_ids), "source_ref": op.source.source_ref} for op in semantic.operations],
             "phases": [{"id": phase.id, "semantic_region_ids": list(phase.semantic_region_ids)} for phase in source.graph.phases],
             "dependencies": [{"source": edge.source_phase_id, "target": edge.target_phase_id} for edge in source.graph.dependencies],
             "buffers": [{"id": b.id, "name": b.name, "scope": b.scope, "shape": list(b.shape), "dtype": b.dtype} for b in semantic.buffers]}
    return encode_source_manifest({"schema_version": V5 if 'analysis_path' in prepared.request.data else V4,
        "analysis_request": prepared.request.payload(),
        "source_identity": identity, "stable_source_digest": content_digest(identity),
        "bound_inputs": bound, "stable_context_digest": content_digest(effective_bound_inputs(bound)),
        "compile_identity": effective,
        "source_selection": {"function": prepared.request.data["function"], "prim_func_name": prepared.entry["prim_func_name"],
            "kernel_id": launch.source_kernel_id, "source_launch_id": launch.source_launch_id, "device_kernel": launch.device_symbol},
        "device_kernel": launch.device_symbol, "grid": list(launch.grid), "block": list(launch.block), "sm_count": sm_count,
        "execution_facts": {"dynamic_shared_bytes": launch.dynamic_shared_bytes, "status": launch.status,
            "selected_shared_bytes": launch.selected_shared_bytes, "field_sources": [
                [name, 'high_ir_estimate' if prepared.source_snapshot is not None and origin == 'middle_ir_estimate' else origin, reason]
                for name, origin, reason in launch.field_sources],
            "allocations": [asdict(a) for a in launch.allocations], "mechanisms": list(launch.mechanisms), "cluster": list(launch.cluster)},
        "official_revision": official_revision, "architecture": architecture, "source_index": index,
        "provenance": {"compiler_option_sources": compiler["option_sources"], "binding_sources": prepared.binding_sources},
        "process_evidence": {"prim_func_structural_hash": prepared.entry.get("prim_func_structural_hash")},
        "identity_scope": "exact effective source/compiler/input/environment and complete IR hashes; never decoded live state"})
