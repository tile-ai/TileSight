"""Cross-process workload identity is distinct from full artifact integrity."""

from ..codec.json import content_digest as digest, canonical_json, strict_json_loads
from ..runtime.source import (V1, V2, V3, V4, V5, COMPILED_MANIFEST_VERSIONS, IDENTITY_KEYS, COMPILED_IDENTITY_KEYS,
    MANIFEST_V4_FIELDS, WORKLOAD_V4_FIELDS, EFFECTIVE_COMPILE_FIELDS, EXECUTION_FACT_FIELDS,
    SELECTION_FIELDS, BOUND_INPUT_FIELDS, SourceManifest)
from ..analysis import AnalysisRequest, ANALYSIS_REQUEST_SCHEMA, ANALYSIS_REQUEST_SCHEMA_V2

def identity_view(manifest):
    version = manifest.get("schema_version", V1)
    if version in COMPILED_MANIFEST_VERSIONS:
        return _v4_identity_view(manifest)
    if version == V1:
        return {k: v for k, v in manifest.items() if k != "source_index"}
    if version not in {V2, V3}:
        raise ValueError("unsupported source manifest version")
    identity = manifest.get("source_identity", {})
    keys = COMPILED_IDENTITY_KEYS if version == V3 else IDENTITY_KEYS
    if set(identity) != set(keys) or any(type(identity[k]) is not str or len(identity[k]) != 64 for k in keys):
        raise ValueError("v2 source identity requires source/config/normalized-IR hashes")
    if manifest.get("stable_source_digest") != digest(identity):
        raise ValueError("v2 stable source digest mismatch")
    for key in ("entry", "stable_context_digest", "grid", "block", "sm_count", "official_revision", "architecture"):
        if not manifest.get(key):
            raise ValueError("v2 source manifest missing " + key)
    if version == V3:
        config = manifest.get("compile_identity")
        if not isinstance(config, dict) or digest(config) != identity["compile_identity_sha256"]:
            raise ValueError("v3 compiler configuration identity mismatch")
        if not manifest.get("device_kernel") or not isinstance(manifest.get("execution_facts"), dict):
            raise ValueError("v3 manifest lacks device kernel execution facts")
    return {k: v for k, v in manifest.items() if k not in {"source_index", "process_evidence"}}


def receipt_identity_fields(manifest):
    if manifest.get("schema_version") not in COMPILED_MANIFEST_VERSIONS:
        raise ValueError("new driver receipts require source manifest v4/v5; legacy records are report-only")
    return {"schema_version": "tilesight-runtime-driver-receipt/" + manifest["schema_version"].rsplit("/", 1)[1],
            "source_manifest": manifest, "manifest_digest": digest(manifest),
            "manifest_identity_digest": digest(identity_view(manifest)),
            "source_identity": manifest["source_identity"]}


def verify_receipt(receipt, captured):
    if captured.get("schema_version", V1) == V1:
        if receipt.get("manifest_digest") != digest(captured):
            raise ValueError("joint requires a matching capture driver receipt")
        return
    expected = identity_view(captured)
    expected_version = "tilesight-runtime-driver-receipt/" + captured["schema_version"].rsplit("/", 1)[1]
    if receipt.get("schema_version") != expected_version:
        raise ValueError("source manifest v2 requires driver receipt v2")
    actual = receipt.get("source_manifest")
    if not isinstance(actual, dict) or receipt.get("manifest_digest") != digest(actual):
        raise ValueError("driver full manifest digest mismatch")
    view = identity_view(actual)
    if receipt.get("manifest_identity_digest") != digest(view) or canonical_json(view) != canonical_json(expected):
        raise ValueError("driver workload identity differs from capture request")
    if receipt.get("source_identity") != actual.get("source_identity"):
        raise ValueError("driver receipt source identity mismatch")


def same_workload(first, second):
    if first.get("schema_version", V1) == V1 and second.get("schema_version", V1) == V1:
        keys = ("source_identity", "stable_source_digest", "stable_context_digest")
        return all(first.get(k) is not None and first.get(k) == second.get(k) for k in keys)
    try:
        return canonical_json(identity_view(first)) == canonical_json(identity_view(second))
    except ValueError:
        return False


def verify_driver_runtime(expected, receipt):
    if not isinstance(expected, dict) or set(expected) != {"inputs", "compile_options", "compile_options_sha256"}:
        raise ValueError("invalid declared driver runtime contract")
    actual = {"inputs": receipt.get("runtime_inputs"), "compile_options": receipt.get("runtime_compile_options"),
              "compile_options_sha256": (receipt.get("compile_options_artifact") or {}).get("sha256")}
    if not expected["inputs"] or not expected["compile_options_sha256"] or canonical_json(actual) != canonical_json(expected):
        raise ValueError("driver inputs or compiler options differ from request")


def compiled_driver_options(manifest):
    """The driver must use the resolved compiler request, including defaults."""
    if manifest.get("schema_version") not in COMPILED_MANIFEST_VERSIONS:
        raise ValueError("compiled driver options require manifest v4/v5")
    identity_view(manifest)
    config = manifest["compile_identity"]
    if config.get("opt_level") != 3:
        raise ValueError("runtime only supports the captured opt_level=3")
    return {key: config[key] for key in ("target", "target_host", "pass_configs", "compile_flags")}


def verify_compiled_driver(manifest, receipt):
    if canonical_json(receipt.get("runtime_compile_options")) != canonical_json(compiled_driver_options(manifest)):
        raise ValueError("actual driver compiler options differ from captured compiler configuration")
    if canonical_json(receipt.get("runtime_compiler_identity")) != canonical_json(manifest["compile_identity"]["compiler"]):
        raise ValueError("actual driver compiler build differs from captured compiler")


def effective_compile_identity(config):
    """Project already-resolved values; never merge or default compiler options."""
    if set(config) != set(EFFECTIVE_COMPILE_FIELDS) | {"option_sources"}:
        raise ValueError("captured compiler configuration has unknown/missing fields")
    return {key: config[key] for key in EFFECTIVE_COMPILE_FIELDS}


def _fields(value, expected, label):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError("invalid " + label + " fields")


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _dims(value):
    if type(value) is not list or len(value) != 3 or any(type(n) is not int or n <= 0 for n in value):
        raise ValueError("manifest launch requires three positive integer dimensions")


def effective_bound_inputs(bound):
    """Names and scalar descriptor labels are evidence, not input identities."""
    aliases = bound["binding_aliases"]
    _fields(aliases, ("parameters", "input_values"), "binding aliases")
    external = {tuple(row["identity"]): row for row in bound["external_bindings"]}
    for channel in ("parameters", "input_values"):
        if type(aliases[channel]) is not dict or set(aliases[channel]) - set(bound[channel]):
            raise ValueError("binding aliases do not match declared inputs")
        for name, identity in aliases[channel].items():
            if type(identity) is not list or tuple(identity) not in external:
                raise ValueError("binding alias refers to an unknown external identity")
            declared = bound[channel][name]
            if isinstance(declared, dict) and declared.get("kind") == "scalar":
                if identity != ["parameter", declared.get("parameter_index")]:
                    raise ValueError("scalar descriptor differs from bound identity")
                if declared.get("dtype") != external[tuple(identity)]["dtype"]:
                    raise ValueError("scalar descriptor differs from bound ABI dtype")
                declared = declared["value"]
            if canonical_json(declared) != canonical_json(external[tuple(identity)]["value"]):
                raise ValueError("named input conflicts with external binding")
    if set(aliases["parameters"]) != set(bound["parameters"]):
        raise ValueError("all bound parameters require external identities")
    tensors = {name: value for name, value in bound["input_values"].items() if name not in aliases["input_values"]}
    if any(not isinstance(value, dict) or value.get("kind") not in {"uniform_tensor", "tensor"} for value in tensors.values()):
        raise ValueError("scalar input lacks an external identity")
    return {"external_bindings": sorted(bound["external_bindings"], key=lambda row: row["identity"]),
            "buffer_shapes": bound["buffer_shapes"], "input_values": tensors}


def _v4_identity_view(manifest):
    value = strict_json_loads(canonical_json(manifest))
    _fields(value, MANIFEST_V4_FIELDS, "manifest v4")
    request = AnalysisRequest(value["analysis_request"])
    if value['schema_version'] == V4 and request.data["schema_version"] != ANALYSIS_REQUEST_SCHEMA:
        raise ValueError("manifest v4 requires its original v1 analysis request")
    if value['schema_version'] == V5 and request.data["schema_version"] != ANALYSIS_REQUEST_SCHEMA_V2:
        raise ValueError("manifest v5 requires an explicit v2 analysis request")
    if request.data["kind"] != "file":
        raise ValueError("runtime manifest requires a reentrant file request")
    identity = value["source_identity"]
    _fields(identity, COMPILED_IDENTITY_KEYS, "v4 source identity")
    if any(not _hex(v) for v in identity.values()) or value["stable_source_digest"] != digest(identity):
        raise ValueError("invalid v4 source identity digest")
    for name in ("factory_args", "specialization"):
        if digest(request.data[name]) != identity[name + "_hash"]:
            raise ValueError("analysis request differs from source identity: " + name)
    config = value["compile_identity"]
    _fields(config, EFFECTIVE_COMPILE_FIELDS, "effective compiler identity")
    if identity["compile_identity_sha256"] != digest(config) or type(config["opt_level"]) is not int or config["opt_level"] != 3:
        raise ValueError("v4 effective compiler configuration identity mismatch")
    for key in ("target", "target_host", "pass_configs", "compiler", "environment"):
        if type(config[key]) is not dict:
            raise ValueError("invalid effective compiler " + key)
    if type(config["compile_flags"]) is not list or any(type(f) is not str for f in config["compile_flags"]):
        raise ValueError("invalid effective compile flags")
    bound = value["bound_inputs"]
    _fields(bound, BOUND_INPUT_FIELDS, "bound inputs")
    for key in ("parameters", "buffer_shapes", "input_values"):
        if type(bound[key]) is not dict:
            raise ValueError("invalid bound input " + key)
    for name, declared in request.data["scalar_parameters"].items():
        if name not in bound["parameters"] or canonical_json(declared) != canonical_json(bound["parameters"][name]):
            raise ValueError("explicit scalar request conflicts with effective bound input: " + name)
    if canonical_json(request.data["input_values"]) != canonical_json(bound["input_values"]):
        raise ValueError("explicit input values conflict with effective bound inputs")
    if type(bound["external_bindings"]) is not list:
        raise ValueError("external bindings must be an identity list")
    seen = set()
    for binding in bound["external_bindings"]:
        _fields(binding, ("identity", "dtype", "value"), "external binding")
        if type(binding["dtype"]) is not str or not binding["dtype"]:
            raise ValueError("external binding requires IR ABI dtype")
        key = binding["identity"]
        if (type(key) is not list or not key or key[0] not in {"parameter", "shape"}
                or len(key) != (2 if key[0] == "parameter" else 3)
                or any(type(n) is not int or n < 0 for n in key[1:]) or tuple(key) in seen):
            raise ValueError("invalid or duplicate external binding identity")
        seen.add(tuple(key))
    effective_bound = effective_bound_inputs(bound)
    if value["stable_context_digest"] != digest(effective_bound):
        raise ValueError("v4 bound input digest mismatch")
    selection = value["source_selection"]
    _fields(selection, SELECTION_FIELDS, "source selection")
    if any(type(v) is not str or not v for v in selection.values()):
        raise ValueError("incomplete kernel selection")
    if (selection["function"] != request.data["function"] or selection["kernel_id"] != request.data["kernel_id"]
            or selection["device_kernel"] != value["device_kernel"]
            or request.data["prim_func_name"] not in (None, selection["prim_func_name"])):
        raise ValueError("analysis request or device kernel differs from selection")
    facts = value["execution_facts"]
    _fields(facts, EXECUTION_FACT_FIELDS, "execution facts")
    for dims in (value["grid"], value["block"], facts["cluster"]):
        _dims(dims)
    if type(value["sm_count"]) is not int or value["sm_count"] <= 0:
        raise ValueError("manifest requires positive integer SM count")
    if type(facts["selected_shared_bytes"]) is not int or facts["selected_shared_bytes"] < 0:
        raise ValueError("invalid selected shared bytes")
    if facts["dynamic_shared_bytes"] is not None and (type(facts["dynamic_shared_bytes"]) is not int or facts["dynamic_shared_bytes"] < 0):
        raise ValueError("invalid dynamic shared bytes")
    if type(facts["field_sources"]) is not list or len(facts["field_sources"]) != 3:
        raise ValueError("missing execution field sources")
    sources = {}
    for row in facts["field_sources"]:
        if (type(row) is not list or len(row) != 3 or row[0] in sources
                or row[1] not in ({"compiler_device_ir", "middle_ir_estimate", "high_ir_estimate"}
                                  if value['schema_version'] == V5 else {"compiler_device_ir", "middle_ir_estimate"})
                or type(row[2]) is not str or not row[2]):
            raise ValueError("invalid execution field source/reason")
        sources[row[0]] = row[1]
    if set(sources) != {"launch", "shared", "mechanisms"}:
        raise ValueError("incomplete execution field sources")
    status = "complete" if all(s == "compiler_device_ir" for s in sources.values()) else "partial"
    if facts["status"] != status:
        raise ValueError("execution status differs from evidence sources")
    from ..schema.execution import DeviceSharedAllocation
    if type(facts["allocations"]) is not list:
        raise ValueError("allocations must be a list")
    allocations = []
    for allocation in facts["allocations"]:
        _fields(allocation, ("allocation_id", "scope", "dtype", "shape", "declared_bytes"), "shared allocation")
        allocations.append(DeviceSharedAllocation(**{**allocation, "shape": tuple(allocation["shape"])}))
    if len({a.allocation_id for a in allocations}) != len(allocations):
        raise ValueError("duplicate shared allocation")
    pools = [a for a in allocations if a.scope == "shared.dyn"]
    if len(pools) > 1 or (pools and facts["dynamic_shared_bytes"] is not None
            and pools[0].declared_bytes != facts["dynamic_shared_bytes"]):
        raise ValueError("dynamic pool conflicts with allocations")
    if sources["shared"] == "compiler_device_ir" and (facts["selected_shared_bytes"] != sum(a.declared_bytes for a in allocations)
            or facts["dynamic_shared_bytes"] != sum(a.declared_bytes for a in pools)):
        raise ValueError("compiler shared selection conflicts with allocations")
    if type(facts["mechanisms"]) is not list or any(type(s) is not str for s in facts["mechanisms"]):
        raise ValueError("invalid mechanism facts")
    for key in ("official_revision", "architecture", "identity_scope"):
        if type(value[key]) is not str or not value[key]:
            raise ValueError("missing manifest " + key)
    for key in ("source_index", "provenance", "process_evidence"):
        if type(value[key]) is not dict:
            raise ValueError("invalid manifest " + key)
    return {**{key: value[key] for key in WORKLOAD_V4_FIELDS}, "bound_inputs": effective_bound,
            **({'analysis_path': request.analysis_path} if value['schema_version'] == V5 else {})}


def decode_source_manifest(value):
    parsed = strict_json_loads(value) if isinstance(value, str) else strict_json_loads(canonical_json(value))
    return SourceManifest(parsed)


def encode_source_manifest(value):
    record = value if isinstance(value, SourceManifest) else decode_source_manifest(value)
    return record.payload()


def validate_runtime_record(record):
    """Validate association only; the runtime owns metric interpretation."""
    manifest = record.manifest.payload()
    if manifest.get("schema_version", V1) not in COMPILED_MANIFEST_VERSIONS:
        raise ValueError("legacy runtime records are report-only; model input selection requires manifest v4/v5")
    observation = strict_json_loads(canonical_json(record.observation))
    request = observation.get("request", {})
    captured = request.get("source_manifest", {})
    if observation.get("schema_version") != "tilesight-ncu-observation/v2" or request.get("schema_version") != "tilesight-ncu-request/v2":
        raise ValueError("invalid runtime record versions")
    if observation.get("request_digest") != digest(request):
        raise ValueError("request digest mismatch")
    if canonical_json(identity_view(captured)) != canonical_json(identity_view(manifest)):
        raise ValueError("source manifest mismatch: re-prepare and capture the matching source")
    receipt = observation.get("provenance", {}).get("driver_receipt", {})
    verify_receipt(receipt, captured)
    if receipt.get("device_uuid") != request.get("device", {}).get("uuid"):
        raise ValueError("driver device UUID mismatch")
    warmup = receipt.get("warmup")
    if (canonical_json(receipt.get("source_identity")) != canonical_json(manifest["source_identity"])
            or type(warmup) is not int or warmup < 0
            or canonical_json(warmup) != canonical_json(request.get("capture", {}).get("warmup"))
            or type(receipt.get("target_calls")) is not int or receipt.get("target_calls") != 1):
        raise ValueError("driver source or launch protocol differs from request")
    if "driver_runtime" in request:
        verify_driver_runtime(request["driver_runtime"], receipt)
    if manifest.get("schema_version", V1) in COMPILED_MANIFEST_VERSIONS:
        if request.get("target", {}).get("symbol") != manifest["device_kernel"]:
            raise ValueError("runtime target symbol differs from compiled device kernel")
        verify_compiled_driver(manifest, receipt)
    return record
