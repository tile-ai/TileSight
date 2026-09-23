"""Source/runtime wire vocabulary, independent of model and NCU metrics."""
from dataclasses import dataclass
from collections.abc import Mapping
from ..core import _freeze_json_mapping
from ..codec.json import canonical_json, strict_json_loads

V1 = "tilesight-runtime-source-manifest/v1"
V2 = "tilesight-runtime-source-manifest/v2"
V3 = "tilesight-runtime-source-manifest/v3"
V4 = "tilesight-runtime-source-manifest/v4"
V5 = "tilesight-runtime-source-manifest/v5"
COMPILED_MANIFEST_VERSIONS = (V4, V5)
IDENTITY_KEYS = ("source_file_hash", "factory_args_hash", "specialization_hash", "analyzed_ir_sha256")
COMPILED_IDENTITY_KEYS = (*IDENTITY_KEYS, "compile_identity_sha256", "source_ir_sha256", "middle_ir_sha256",
                          "normalized_ir_sha256", "host_ir_sha256", "device_ir_sha256")
MANIFEST_V4_FIELDS = ("schema_version", "analysis_request", "source_identity", "stable_source_digest",
    "bound_inputs", "stable_context_digest", "compile_identity", "execution_facts", "grid", "block", "sm_count",
    "device_kernel", "source_selection", "official_revision", "architecture", "source_index", "provenance",
    "process_evidence", "identity_scope")
WORKLOAD_V4_FIELDS = ("schema_version", "source_identity", "stable_source_digest", "bound_inputs",
    "stable_context_digest", "compile_identity", "execution_facts", "grid", "block", "sm_count", "device_kernel",
    "source_selection", "official_revision", "architecture")
EFFECTIVE_COMPILE_FIELDS = ("target", "target_host", "opt_level", "pass_configs", "compile_flags", "compiler",
                            "capture_schema", "environment")
EXECUTION_FACT_FIELDS = ("dynamic_shared_bytes", "status", "selected_shared_bytes", "field_sources",
                         "allocations", "mechanisms", "cluster")
SELECTION_FIELDS = ("function", "prim_func_name", "kernel_id", "source_launch_id", "device_kernel")
BOUND_INPUT_FIELDS = ("parameters", "buffer_shapes", "input_values", "external_bindings", "binding_aliases")


@dataclass(frozen=True)
class SourceManifest:
    data: Mapping

    def __post_init__(self):
        from ..codec.source_manifest import identity_view
        identity_view(self.data)
        object.__setattr__(self, "data", _freeze_json_mapping("source manifest", self.data))

    def payload(self):
        return strict_json_loads(canonical_json(self.data))


@dataclass(frozen=True)
class RuntimeRecord:
    """Current prepared manifest and one observation with its captured receipt.

    NCU metric semantics are checked by runtime before constructing this record.
    This object never certifies or recreates a live PreparedAnalysis.
    """
    manifest: SourceManifest
    observation: Mapping

    def __post_init__(self):
        if not isinstance(self.manifest, SourceManifest):
            raise TypeError("RuntimeRecord requires a decoded source manifest")
        object.__setattr__(self, "observation", _freeze_json_mapping("runtime observation", self.observation))

    @property
    def receipt(self):
        return self.observation.get("provenance", {}).get("driver_receipt", {})
