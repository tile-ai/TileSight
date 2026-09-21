"""Cross-process workload identity is distinct from full artifact integrity."""

from .contracts import digest

V1 = "tilesight-runtime-source-manifest/v1"
V2 = "tilesight-runtime-source-manifest/v2"
V3 = "tilesight-runtime-source-manifest/v3"
IDENTITY_KEYS = ("source_file_hash", "factory_args_hash", "specialization_hash", "analyzed_ir_sha256")
COMPILED_IDENTITY_KEYS = (*IDENTITY_KEYS, "compile_identity_sha256", "source_ir_sha256", "middle_ir_sha256",
                          "normalized_ir_sha256", "host_ir_sha256", "device_ir_sha256")


def identity_view(manifest):
    version = manifest.get("schema_version", V1)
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
    if manifest.get("schema_version") not in {V2, V3}:
        raise ValueError("new driver receipts require source manifest v2 or v3")
    return {"schema_version": "tilesight-runtime-driver-receipt/v3" if manifest["schema_version"] == V3 else "tilesight-runtime-driver-receipt/v2",
            "source_manifest": manifest, "manifest_digest": digest(manifest),
            "manifest_identity_digest": digest(identity_view(manifest)),
            "source_identity": manifest["source_identity"]}


def verify_receipt(receipt, captured):
    if captured.get("schema_version", V1) == V1:
        if receipt.get("manifest_digest") != digest(captured):
            raise ValueError("joint requires a matching capture driver receipt")
        return
    expected = identity_view(captured)
    expected_version = "tilesight-runtime-driver-receipt/v3" if captured.get("schema_version") == V3 else "tilesight-runtime-driver-receipt/v2"
    if receipt.get("schema_version") != expected_version:
        raise ValueError("source manifest v2 requires driver receipt v2")
    actual = receipt.get("source_manifest")
    if not isinstance(actual, dict) or receipt.get("manifest_digest") != digest(actual):
        raise ValueError("driver full manifest digest mismatch")
    view = identity_view(actual)
    if receipt.get("manifest_identity_digest") != digest(view) or view != expected:
        raise ValueError("driver workload identity differs from capture request")
    if receipt.get("source_identity") != actual.get("source_identity"):
        raise ValueError("driver receipt source identity mismatch")


def same_workload(first, second):
    if first.get("schema_version", V1) == V1 and second.get("schema_version", V1) == V1:
        keys = ("source_identity", "stable_source_digest", "stable_context_digest")
        return all(first.get(k) is not None and first.get(k) == second.get(k) for k in keys)
    try:
        return identity_view(first) == identity_view(second)
    except ValueError:
        return False


def verify_driver_runtime(expected, receipt):
    if not isinstance(expected, dict) or set(expected) != {"inputs", "compile_options", "compile_options_sha256"}:
        raise ValueError("invalid declared driver runtime contract")
    actual = {"inputs": receipt.get("runtime_inputs"), "compile_options": receipt.get("runtime_compile_options"),
              "compile_options_sha256": (receipt.get("compile_options_artifact") or {}).get("sha256")}
    if not expected["inputs"] or not expected["compile_options_sha256"] or actual != expected:
        raise ValueError("driver inputs or compiler options differ from request")


def compiled_driver_options(manifest):
    """The driver must use the resolved compiler request, including defaults."""
    if manifest.get("schema_version") != V3:
        raise ValueError("compiled driver options require manifest v3")
    identity_view(manifest)
    config = manifest["compile_identity"]
    if config.get("opt_level") != 3:
        raise ValueError("runtime only supports the captured opt_level=3")
    return {key: config[key] for key in ("target", "target_host", "pass_configs", "compile_flags")}


def verify_compiled_driver(manifest, receipt):
    if receipt.get("runtime_compile_options") != compiled_driver_options(manifest):
        raise ValueError("actual driver compiler options differ from captured compiler configuration")
    if receipt.get("runtime_compiler_identity") != manifest["compile_identity"]["compiler"]:
        raise ValueError("actual driver compiler build differs from captured compiler")
