"""Cross-process workload identity is distinct from full artifact integrity."""

from .contracts import digest

V1 = "tilesight-runtime-source-manifest/v1"
V2 = "tilesight-runtime-source-manifest/v2"
IDENTITY_KEYS = ("source_file_hash", "factory_args_hash", "specialization_hash", "analyzed_ir_sha256")


def identity_view(manifest):
    version = manifest.get("schema_version", V1)
    if version == V1:
        return {k: v for k, v in manifest.items() if k != "source_index"}
    if version != V2:
        raise ValueError("unsupported source manifest version")
    identity = manifest.get("source_identity", {})
    if set(identity) != set(IDENTITY_KEYS) or any(not isinstance(identity[k], str) or len(identity[k]) != 64 for k in IDENTITY_KEYS):
        raise ValueError("v2 source identity requires source/config/normalized-IR hashes")
    if manifest.get("stable_source_digest") != digest(identity):
        raise ValueError("v2 stable source digest mismatch")
    for key in ("entry", "stable_context_digest", "grid", "block", "sm_count", "official_revision", "architecture"):
        if not manifest.get(key):
            raise ValueError("v2 source manifest missing " + key)
    return {k: v for k, v in manifest.items() if k not in {"source_index", "process_evidence"}}


def receipt_identity_fields(manifest):
    if manifest.get("schema_version") != V2:
        raise ValueError("new driver receipts require source manifest v2")
    return {"schema_version": "tilesight-runtime-driver-receipt/v2",
            "source_manifest": manifest, "manifest_digest": digest(manifest),
            "manifest_identity_digest": digest(identity_view(manifest)),
            "source_identity": manifest["source_identity"]}


def verify_receipt(receipt, captured):
    if captured.get("schema_version", V1) == V1:
        if receipt.get("manifest_digest") != digest(captured):
            raise ValueError("joint requires a matching capture driver receipt")
        return
    expected = identity_view(captured)
    if receipt.get("schema_version") != "tilesight-runtime-driver-receipt/v2":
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
