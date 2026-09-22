"""Kernel-level compiler environment; never operation lowering evidence."""

from dataclasses import dataclass
import json
from math import prod

from tilesight_for_tilelang.contracts import content_digest


@dataclass(frozen=True)
class KernelExecutionSelection:
    """Same-capture adoption decision, not an additional owner of launch values."""
    schema_version: str
    source_kernel_id: str
    source_launch_id: str
    middle_launch_path: str
    status: str
    reason_code: str
    reason: str
    device_selection_json: str
    compile_identity_json: str
    artifact_hashes: tuple[tuple[str, str], ...]
    workload_digest: str
    semantic_digest: str

    def __post_init__(self):
        from tilesight_for_tilelang.contracts.codec.json import strict_json_loads
        if self.schema_version not in {"kernel-execution-selection/v1", "kernel-execution-selection/v2"} or self.status not in {"adopted", "not_applied"}:
            raise ValueError("invalid kernel execution selection version/status")
        if any(type(v) is not str or not v for v in (self.source_kernel_id, self.source_launch_id,
                self.middle_launch_path, self.reason_code, self.reason)):
            raise ValueError("incomplete kernel selection evidence")
        selection = strict_json_loads(self.device_selection_json)
        if (selection is not None and type(selection) is not dict) or (self.status == "adopted" and not selection):
            raise ValueError("adopted environment requires a device selection")
        if type(strict_json_loads(self.compile_identity_json)) is not dict:
            raise ValueError("kernel selection requires compiler identity")
        partial = self.schema_version == "kernel-execution-selection/v2"
        expected = {"source", "middle", "normalized", "lowering_failure"} if partial else {"source", "middle", "normalized", "host", "device"}
        if partial and (self.status != "not_applied" or selection is not None
                        or self.reason_code != "LOWERING_AFTER_MIDDLE_FAILED"
                        or strict_json_loads(self.compile_identity_json).get("capture_schema") != "kernel-ir-capture/v3"):
            raise ValueError("partial middle capture cannot claim a device association")
        if len(self.artifact_hashes) != len(expected) or set(dict(self.artifact_hashes)) != expected:
            raise ValueError("kernel selection requires complete capture artifacts")
        for value in (self.workload_digest, self.semantic_digest, *(h for _, h in self.artifact_hashes)):
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("invalid kernel selection digest")

    def digest(self):
        return content_digest(self)


@dataclass(frozen=True)
class DeviceSharedAllocation:
    allocation_id: str
    scope: str
    dtype: str
    shape: tuple[int, ...]
    declared_bytes: int

    def __post_init__(self):
        if self.scope not in {"shared.dyn", "shared", "shared.barrier", "shared.cluster_barrier"}:
            raise ValueError("unsupported device shared allocation scope")
        widths = {"uint8": 1, "int8": 1, "uint16": 2, "int16": 2,
                  "float16": 2, "bfloat16": 2, "uint32": 4, "int32": 4,
                  "float32": 4, "uint64": 8, "int64": 8, "float64": 8}
        if self.dtype not in widths or not self.shape or any(type(n) is not int or n < 0 for n in self.shape):
            raise ValueError("unproved device allocation size or dtype")
        if type(self.declared_bytes) is not int or self.declared_bytes != prod(self.shape) * widths[self.dtype]:
            raise ValueError("device allocation bytes disagree with its declaration")


@dataclass(frozen=True)
class DeviceExecutionContext:
    schema_version: str
    source_kernel_id: str
    source_launch_id: str
    device_symbol: str
    target_arch: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    cluster: tuple[int, int, int]
    allocations: tuple[DeviceSharedAllocation, ...]
    dynamic_shared_bytes: int | None
    mechanisms: tuple[str, ...]
    compile_identity_json: str
    artifact_hashes: tuple[tuple[str, str], ...]
    launch_binding_json: str
    workload_digest: str
    semantic_digest: str
    selected_shared_bytes: int
    shared_facts_complete: bool
    field_sources: tuple[tuple[str, str, str], ...]

    def __post_init__(self):
        if self.schema_version != "device-execution-context/v1":
            raise ValueError("unsupported device execution context version")
        for dims in (self.grid, self.block, self.cluster):
            if len(dims) != 3 or any(type(n) is not int or n <= 0 for n in dims):
                raise ValueError("device launch must contain three positive integer dimensions")
        if len({a.allocation_id for a in self.allocations}) != len(self.allocations):
            raise ValueError("duplicate device allocation")
        pools = [a for a in self.allocations if a.scope == "shared.dyn"]
        if len(pools) > 1 or (self.dynamic_shared_bytes is not None and pools and self.dynamic_shared_bytes != pools[0].declared_bytes):
            raise ValueError("dynamic shared launch differs from the unique allocation pool")
        if self.shared_facts_complete and self.dynamic_shared_bytes != sum(a.declared_bytes for a in pools):
            raise ValueError("complete allocation evidence requires the dynamic pool")
        sources = {name: (source, reason) for name, source, reason in self.field_sources}
        if set(sources) != {"launch", "shared", "mechanisms"} or len(sources) != len(self.field_sources):
            raise ValueError("device context requires every field selection source")
        if any(source not in {"compiler_device_ir", "middle_ir_estimate"} or not reason for source, reason in sources.values()):
            raise ValueError("invalid execution field provenance")
        if type(self.selected_shared_bytes) is not int or self.selected_shared_bytes < 0:
            raise ValueError("shared capacity input must be nonnegative bytes")
        if sources["shared"][0] == "compiler_device_ir" and (not self.shared_facts_complete or self.selected_shared_bytes != sum(a.declared_bytes for a in self.allocations)):
            raise ValueError("compiler shared selection requires complete allocation evidence")
        if set(dict(self.artifact_hashes)) != {"source", "middle", "normalized", "host", "device"}:
            raise ValueError("incomplete same-lowering artifact evidence")
        if any(len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for _, h in self.artifact_hashes):
            raise ValueError("invalid capture artifact digest")
        if len(self.workload_digest) != 64 or len(self.semantic_digest) != 64 or not self.source_kernel_id or not self.source_launch_id or not self.device_symbol:
            raise ValueError("incomplete device workload association")
        for value in (self.compile_identity_json, self.launch_binding_json):
            if not isinstance(json.loads(value), dict):
                raise ValueError("device provenance must be a JSON object")

    @property
    def threads(self):
        return prod(self.block)

    @property
    def declared_shared_bytes(self):
        return sum(a.declared_bytes for a in self.allocations) if self.shared_facts_complete else None

    @property
    def status(self):
        return "complete" if all(source == "compiler_device_ir" for _, source, _ in self.field_sources) else "partial"

    def field_source(self, field):
        return next((source, reason) for name, source, reason in self.field_sources if name == field)

    def digest(self):
        return content_digest(self)
