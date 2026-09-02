"""Frozen identity and conservation contracts for TileOps coverage scans.

This module deliberately contains no TileOps import, TIR decoder, model
routing, or numeric-cost logic.  It gives the coverage pipeline stable keys
for three different things which earlier scans accidentally conflated:

* an attempt to obtain a kernel entry;
* one concrete PrimFunc produced by that attempt; and
* one TileSight lowering obligation over that PrimFunc.

The constructors are fail-closed because these values are used as manifest,
cache, and regression identities by later coverage stages.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from .contracts import content_digest

COVERAGE_IDENTITY_SCHEMA_VERSION = "tileops-coverage-identity/v2"
STAGE0_BASELINE_SCHEMA_VERSION = "tileops-latency-stage0-baseline/v2"

_DIGEST_PATTERN = re.compile(r"(?:sha256:)?[0-9a-f]{64}")


def _require_text(name: str, value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty exact string")


def _require_digest(name: str, value: str) -> None:
    if type(value) is not str or _DIGEST_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _wire_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _wire_value(item) for key, item in value.items()}
    if type(value) in {list, tuple}:
        return [_wire_value(item) for item in value]
    return value


class EntryDisposition(str, Enum):
    CONCRETE_PRIMFUNC = "concrete_primfunc"
    ENTRY_PROVIDER_UNAVAILABLE = "entry_provider_unavailable"
    ADAPTER_ENTRY_FAILED = "adapter_entry_failed"
    EXTERNAL_LOWERING_FAILED = "external_lowering_failed"


class RequestRole(str, Enum):
    KERNEL_LATENCY = "kernel_latency"
    PERIODIC_WITNESS = "periodic_witness"


class RequestScope(str, Enum):
    FULL_NATIVE = "full_native"
    PERIODIC_DAG = "periodic_dag"


class SubjectSelectorKind(str, Enum):
    CANONICAL_NATIVE_ROOT = "canonical_native_root"
    PERIODIC_OCCURRENCE = "periodic_occurrence"


class LaunchDisposition(str, Enum):
    SINGLE = "single"
    REVIEWED_MULTI_UNSUPPORTED = "reviewed_multi_unsupported"
    UNRESOLVED = "launch_unresolved"
    FAILED = "launch_failed"


class SubjectResolutionStatus(str, Enum):
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    AMBIGUOUS = "ambiguous"
    REVIEWED_MULTI_UNSUPPORTED = "reviewed_multi_unsupported"


class LaunchProjectionOwnerKind(str, Enum):
    REQUEST = "request"
    CALL_OCCURRENCE = "call_occurrence"
    ACCESS_OCCURRENCE = "access_occurrence"
    EFFECT_OCCURRENCE = "effect_occurrence"


class SubjectOccurrenceKind(str, Enum):
    NATIVE_REGION = "native_region"
    PERIODIC_REGION = "periodic_region"


@dataclass(frozen=True)
class ModelingIntent:
    """Frozen achievable-bound policy; every lowering request owns this identity."""

    objective: str = "achievable_bound"
    direct_memory_policy: str = "ideal_coalesced"
    cache_policy: str = "capacity_only"
    multi_launch_policy: str = "reject"
    unknown_semantic_policy: str = "opaque"

    def __post_init__(self) -> None:
        expected = (
            "achievable_bound",
            "ideal_coalesced",
            "capacity_only",
            "reject",
            "opaque",
        )
        if tuple(asdict(self).values()) != expected:
            raise ValueError("Stage-0 only accepts the frozen achievable-bound intent")

    @property
    def digest(self) -> str:
        return content_digest(
            {"schema_version": "tilesight-modeling-intent/v1", **asdict(self)}
        )


DEFAULT_MODELING_INTENT = ModelingIntent()


@dataclass(frozen=True)
class EntryAttemptKey:
    tileops_revision: str
    entry_surface_id: str
    kernel_class: str
    specialization_digest: str

    def __post_init__(self) -> None:
        _require_text("tileops_revision", self.tileops_revision)
        _require_text("entry_surface_id", self.entry_surface_id)
        _require_text("kernel_class", self.kernel_class)
        if "." not in self.kernel_class:
            raise ValueError("kernel_class must be a fully-qualified Python symbol")
        _require_digest("specialization_digest", self.specialization_digest)

    @property
    def digest(self) -> str:
        return content_digest(
            _wire_value(
                {"schema_version": COVERAGE_IDENTITY_SCHEMA_VERSION, **asdict(self)}
            )
        )


@dataclass(frozen=True)
class CompiledKernelKey:
    entry_attempt: EntryAttemptKey
    primfunc_symbol: str
    primfunc_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.entry_attempt, EntryAttemptKey):
            raise TypeError("entry_attempt must be an EntryAttemptKey")
        _require_text("primfunc_symbol", self.primfunc_symbol)
        _require_digest("primfunc_digest", self.primfunc_digest)

    @property
    def digest(self) -> str:
        return content_digest(
            _wire_value(
                {"schema_version": COVERAGE_IDENTITY_SCHEMA_VERSION, **asdict(self)}
            )
        )


@dataclass(frozen=True)
class SubjectOccurrenceRecord:
    """Independent native/periodic region occurrence selected by requests."""

    kernel: CompiledKernelKey
    kind: SubjectOccurrenceKind
    subject_key: str
    region_id: str
    descriptor_id: str | None
    evidence_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("subject occurrence kernel must be a CompiledKernelKey")
        _require_text("subject occurrence key", self.subject_key)
        _require_text("subject occurrence region ID", self.region_id)
        if self.kind is SubjectOccurrenceKind.NATIVE_REGION:
            if (
                self.descriptor_id is not None
                or self.subject_key != f"region:{self.region_id}"
            ):
                raise ValueError("native subject occurrence identity is inconsistent")
        else:
            if type(self.descriptor_id) is not str or not self.descriptor_id:
                raise ValueError("periodic subject occurrence requires a descriptor ID")
            expected_key = f"periodic:{self.descriptor_id}:{self.region_id}"
            if self.subject_key != expected_key:
                raise ValueError("periodic subject occurrence identity is inconsistent")
        expected_evidence = content_digest(
            {
                "schema_version": "request-subject-occurrence/v1",
                "compiled_kernel_digest": self.kernel.digest,
                "kind": self.kind.value,
                "subject_key": self.subject_key,
                "region_id": self.region_id,
                "descriptor_id": self.descriptor_id,
            }
        )
        if self.evidence_digest != expected_evidence:
            raise ValueError("subject occurrence evidence digest is not canonical")

    @property
    def digest(self) -> str:
        return content_digest(
            {
                "schema_version": "request-subject-occurrence-record/v1",
                **_wire_value(asdict(self)),
            }
        )


@dataclass(frozen=True)
class SemanticOccurrenceOwnerRecord:
    """Recomputable owner identity for call/access/effect occurrences."""

    kernel: CompiledKernelKey
    kind: LaunchProjectionOwnerKind
    occurrence_digest: str
    local_occurrence_id: str
    source_occurrence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("semantic occurrence owner requires a compiled kernel")
        if self.kind is LaunchProjectionOwnerKind.REQUEST:
            raise ValueError("request is not a semantic occurrence kind")
        _require_text("local semantic occurrence ID", self.local_occurrence_id)
        if type(self.source_occurrence_ids) is not tuple or any(
            type(item) is not str or not item for item in self.source_occurrence_ids
        ):
            raise TypeError(
                "source occurrence IDs must be a tuple of non-empty strings"
            )
        if self.kind is LaunchProjectionOwnerKind.EFFECT_OCCURRENCE:
            expected = content_digest(
                {
                    "schema_version": "compiled-semantic-effect-occurrence/v1",
                    "compiled_kernel_digest": self.kernel.digest,
                    "operation_id": self.local_occurrence_id,
                }
            )
        else:
            semantic_kind = (
                "call"
                if self.kind is LaunchProjectionOwnerKind.CALL_OCCURRENCE
                else "access"
            )
            expected = content_digest(
                {
                    "schema_version": "compiled-semantic-occurrence/v1",
                    "compiled_kernel_digest": self.kernel.digest,
                    "kind": semantic_kind,
                    "local_fact_id": self.local_occurrence_id,
                    "source_occurrence_ids": list(self.source_occurrence_ids),
                }
            )
        if self.occurrence_digest != expected:
            raise ValueError(
                "semantic occurrence digest does not match its owner evidence"
            )


@dataclass(frozen=True)
class RequestContractSpec:
    contract_id: str
    version: str
    role: RequestRole
    scope: RequestScope
    selector_kind: SubjectSelectorKind

    def __post_init__(self) -> None:
        _require_text("contract_id", self.contract_id)
        _require_text("version", self.version)

    @property
    def digest(self) -> str:
        return content_digest(_wire_value(asdict(self)))


KERNEL_LATENCY_CONTRACT = RequestContractSpec(
    contract_id="tilesight.kernel-latency",
    version="1.0",
    role=RequestRole.KERNEL_LATENCY,
    scope=RequestScope.FULL_NATIVE,
    selector_kind=SubjectSelectorKind.CANONICAL_NATIVE_ROOT,
)
PERIODIC_WITNESS_CONTRACT = RequestContractSpec(
    contract_id="tilesight.periodic-witness",
    version="1.0",
    role=RequestRole.PERIODIC_WITNESS,
    scope=RequestScope.PERIODIC_DAG,
    selector_kind=SubjectSelectorKind.PERIODIC_OCCURRENCE,
)
REQUEST_CONTRACT_REGISTRY = {
    (item.contract_id, item.version): item
    for item in (KERNEL_LATENCY_CONTRACT, PERIODIC_WITNESS_CONTRACT)
}
REQUEST_CONTRACT_REGISTRY_DIGEST = content_digest(
    _wire_value([asdict(item) for item in REQUEST_CONTRACT_REGISTRY.values()])
)
CANONICAL_NATIVE_ROOT_SELECTOR_KEY = "selector-policy:canonical-native-root:v1"
CANONICAL_NATIVE_ROOT_POLICY_DIGEST = content_digest(
    {
        "schema_version": "request-subject-selector-policy/v1",
        "selector_key": CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
        "contract_id": KERNEL_LATENCY_CONTRACT.contract_id,
        "contract_version": KERNEL_LATENCY_CONTRACT.version,
        "rule": "select the unique actual native root without changing obligation identity",
    }
)


def periodic_selector_policy_digest(
    kernel: CompiledKernelKey, selector_key: str
) -> str:
    _require_text("periodic selector key", selector_key)
    return content_digest(
        {
            "schema_version": "periodic-occurrence-selector-policy/v1",
            "compiled_kernel_digest": kernel.digest,
            "selector_key": selector_key,
            "contract_id": PERIODIC_WITNESS_CONTRACT.contract_id,
            "contract_version": PERIODIC_WITNESS_CONTRACT.version,
        }
    )


@dataclass(frozen=True)
class LoweringRequestKey:
    kernel: CompiledKernelKey
    request_contract_id: str
    request_contract_version: str
    request_role: RequestRole
    request_scope: RequestScope
    subject_selector_kind: SubjectSelectorKind
    subject_selector_key: str
    selector_policy_contract_digest: str
    modeling_intent_digest: str
    contract_registry_digest: str = REQUEST_CONTRACT_REGISTRY_DIGEST

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("kernel must be a CompiledKernelKey")
        spec = REQUEST_CONTRACT_REGISTRY.get(
            (self.request_contract_id, self.request_contract_version)
        )
        if spec is None:
            raise ValueError("unknown lowering request contract/version")
        observed = (
            self.request_role,
            self.request_scope,
            self.subject_selector_kind,
        )
        expected = (spec.role, spec.scope, spec.selector_kind)
        if observed != expected:
            raise ValueError(
                "request role/scope/selector-kind does not match its registered contract"
            )
        _require_text("subject_selector_key", self.subject_selector_key)
        _require_digest(
            "selector_policy_contract_digest", self.selector_policy_contract_digest
        )
        _require_digest("modeling_intent_digest", self.modeling_intent_digest)
        if self.modeling_intent_digest != DEFAULT_MODELING_INTENT.digest:
            raise ValueError("request uses a foreign modeling intent")
        _require_digest("contract_registry_digest", self.contract_registry_digest)
        if self.contract_registry_digest != REQUEST_CONTRACT_REGISTRY_DIGEST:
            raise ValueError(
                "request key was built against a foreign contract registry"
            )
        if spec is KERNEL_LATENCY_CONTRACT:
            if self.subject_selector_key != CANONICAL_NATIVE_ROOT_SELECTOR_KEY:
                raise ValueError(
                    "kernel-latency request must use the canonical root selector"
                )
            if (
                self.selector_policy_contract_digest
                != CANONICAL_NATIVE_ROOT_POLICY_DIGEST
            ):
                raise ValueError(
                    "kernel-latency request uses a foreign selector policy"
                )
        else:
            if not self.subject_selector_key.startswith("periodic:"):
                raise ValueError(
                    "periodic request must identify one periodic occurrence"
                )
            expected_digest = periodic_selector_policy_digest(
                self.kernel, self.subject_selector_key
            )
            if self.selector_policy_contract_digest != expected_digest:
                raise ValueError("periodic request uses a foreign selector policy")

    @classmethod
    def build(
        cls,
        *,
        kernel: CompiledKernelKey,
        contract_id: str,
        contract_version: str,
        subject_selector_key: str,
        selector_policy_contract_digest: str,
        modeling_intent: ModelingIntent = DEFAULT_MODELING_INTENT,
    ) -> LoweringRequestKey:
        spec = REQUEST_CONTRACT_REGISTRY.get((contract_id, contract_version))
        if spec is None:
            raise ValueError("unknown lowering request contract/version")
        return cls(
            kernel=kernel,
            request_contract_id=contract_id,
            request_contract_version=contract_version,
            request_role=spec.role,
            request_scope=spec.scope,
            subject_selector_kind=spec.selector_kind,
            subject_selector_key=subject_selector_key,
            selector_policy_contract_digest=selector_policy_contract_digest,
            modeling_intent_digest=modeling_intent.digest,
        )

    @property
    def digest(self) -> str:
        return content_digest(
            _wire_value(
                {"schema_version": COVERAGE_IDENTITY_SCHEMA_VERSION, **asdict(self)}
            )
        )


def actual_subject_digest(request: LoweringRequestKey, subject_key: str) -> str:
    _require_text("actual subject key", subject_key)
    return content_digest(
        {
            "schema_version": "actual-request-subject/v2",
            "request_digest": request.digest,
            "compiled_kernel_digest": request.kernel.digest,
            "subject_key": subject_key,
        }
    )


@dataclass(frozen=True)
class EntryDispositionRecord:
    attempt: EntryAttemptKey
    disposition: EntryDisposition
    adapter_attempted: bool
    compiled: CompiledKernelKey | None
    diagnostic_code: str | None = None
    diagnostic_boundary: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.attempt, EntryAttemptKey):
            raise TypeError("attempt must be an EntryAttemptKey")
        if type(self.adapter_attempted) is not bool:
            raise TypeError("adapter_attempted must be an exact bool")
        if self.compiled is not None and self.compiled.entry_attempt != self.attempt:
            raise ValueError("compiled kernel belongs to another entry attempt")
        if self.disposition is EntryDisposition.ENTRY_PROVIDER_UNAVAILABLE:
            if self.adapter_attempted or self.compiled is not None:
                raise ValueError(
                    "entry-provider unavailable must precede adapter/materialization"
                )
        elif self.disposition is EntryDisposition.ADAPTER_ENTRY_FAILED:
            if not self.adapter_attempted or self.compiled is not None:
                raise ValueError("adapter entry failure must have no compiled PrimFunc")
            if not (self.diagnostic_boundary or "").startswith("adapter."):
                raise ValueError(
                    "adapter entry failure requires an adapter-owned boundary"
                )
        elif self.disposition is EntryDisposition.EXTERNAL_LOWERING_FAILED:
            if not self.adapter_attempted or self.compiled is None:
                raise ValueError(
                    "external lowering failure retains its compiled PrimFunc"
                )
            if (self.diagnostic_boundary or "").startswith("adapter."):
                raise ValueError(
                    "external lowering failure cannot use an adapter boundary"
                )
        elif self.disposition is EntryDisposition.CONCRETE_PRIMFUNC and (
            not self.adapter_attempted or self.compiled is None
        ):
            raise ValueError("concrete entry requires a compiled PrimFunc")


@dataclass(frozen=True)
class LaunchCardinalityRecord:
    kernel: CompiledKernelKey
    disposition: LaunchDisposition
    launch_domain_ids: tuple[str, ...]
    evidence_digest: str
    review_rule_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("kernel must be a CompiledKernelKey")
        if type(self.launch_domain_ids) is not tuple or any(
            type(item) is not str or not item for item in self.launch_domain_ids
        ):
            raise TypeError("launch_domain_ids must be a tuple of non-empty strings")
        if len(set(self.launch_domain_ids)) != len(self.launch_domain_ids):
            raise ValueError("launch-domain evidence cannot contain duplicates")
        _require_digest("evidence_digest", self.evidence_digest)
        if self.disposition is LaunchDisposition.SINGLE:
            if len(self.launch_domain_ids) != 1 or self.review_rule_id is not None:
                raise ValueError(
                    "single launch requires exactly one domain and no review rule"
                )
        elif self.disposition is LaunchDisposition.REVIEWED_MULTI_UNSUPPORTED:
            if len(self.launch_domain_ids) < 2 or not self.review_rule_id:
                raise ValueError(
                    "reviewed multi-launch requires >=2 domains and a rule"
                )
        elif self.disposition in {
            LaunchDisposition.UNRESOLVED,
            LaunchDisposition.FAILED,
        } and (self.launch_domain_ids or self.review_rule_id is not None):
            raise ValueError(
                "unresolved/failed launch cannot claim domains or a review rule"
            )


@dataclass(frozen=True)
class LaunchProjectionRecord:
    """Binds one request or semantic occurrence to its compiled launch evidence."""

    owner_kind: LaunchProjectionOwnerKind
    owner_digest: str
    kernel: CompiledKernelKey
    disposition: LaunchDisposition
    launch_evidence_digest: str

    def __post_init__(self) -> None:
        _require_digest("launch projection owner digest", self.owner_digest)
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("launch projection kernel must be a CompiledKernelKey")
        _require_digest(
            "launch projection evidence digest", self.launch_evidence_digest
        )


@dataclass(frozen=True)
class RequestSubjectResolution:
    request: LoweringRequestKey
    status: SubjectResolutionStatus
    actual_subject_keys: tuple[str, ...]
    occurrence_evidence_digests: tuple[str, ...]
    actual_subject_digests: tuple[str, ...]
    evidence_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.request, LoweringRequestKey):
            raise TypeError("request must be a LoweringRequestKey")
        if type(self.actual_subject_digests) is not tuple:
            raise TypeError("actual_subject_digests must be a tuple")
        if type(self.actual_subject_keys) is not tuple or any(
            type(item) is not str or not item for item in self.actual_subject_keys
        ):
            raise TypeError("actual_subject_keys must be a tuple of non-empty strings")
        if len(self.actual_subject_keys) != len(set(self.actual_subject_keys)):
            raise ValueError("actual subject key inventory contains duplicates")
        if type(self.occurrence_evidence_digests) is not tuple:
            raise TypeError("occurrence evidence digests must be a tuple")
        for item in self.occurrence_evidence_digests:
            _require_digest("subject occurrence evidence digest", item)
        if len(self.occurrence_evidence_digests) != len(self.actual_subject_keys):
            raise ValueError(
                "subject keys and occurrence evidence must have equal length"
            )
        if len(self.actual_subject_digests) != len(set(self.actual_subject_digests)):
            raise ValueError("actual subject inventory contains duplicates")
        for item in self.actual_subject_digests:
            _require_digest("actual subject digest", item)
        _require_digest("subject-resolution evidence digest", self.evidence_digest)
        expected_digests = tuple(
            actual_subject_digest(self.request, item)
            for item in self.actual_subject_keys
        )
        if self.actual_subject_digests != expected_digests:
            raise ValueError("actual subject digests do not match their canonical keys")
        if (
            self.request.request_role is RequestRole.PERIODIC_WITNESS
            and self.actual_subject_keys
            and self.actual_subject_keys != (self.request.subject_selector_key,)
        ):
            raise ValueError(
                "periodic resolution does not bind its requested occurrence"
            )
        expected_resolution_evidence = content_digest(
            {
                "schema_version": "request-subject-resolution-evidence/v1",
                "request_digest": self.request.digest,
                "status": self.status.value,
                "actual_subject_keys": list(self.actual_subject_keys),
                "occurrence_evidence_digests": list(self.occurrence_evidence_digests),
            }
        )
        if self.evidence_digest != expected_resolution_evidence:
            raise ValueError("subject resolution evidence digest is not canonical")
        if self.status is SubjectResolutionStatus.RESOLVED:
            if len(self.actual_subject_digests) != 1:
                raise ValueError("resolved request requires exactly one actual subject")
        elif self.status is SubjectResolutionStatus.UNRESOLVED:
            if self.actual_subject_digests:
                raise ValueError("unresolved request cannot claim an actual subject")
        elif (
            self.status is SubjectResolutionStatus.AMBIGUOUS
            and len(self.actual_subject_digests) < 2
        ):
            raise ValueError("ambiguous request requires at least two actual subjects")


@dataclass(frozen=True)
class AdapterHardFailureOccurrence:
    """Exact adapter-owned failure occurrence, not a class-level counter."""

    attempt: EntryAttemptKey
    compiled: CompiledKernelKey | None
    stage: str
    code: str
    boundary: str
    subject_key: str
    message: str
    exception_type: str
    exception_message: str
    evidence_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.attempt, EntryAttemptKey):
            raise TypeError("hard failure attempt must be an EntryAttemptKey")
        if self.compiled is not None and self.compiled.entry_attempt != self.attempt:
            raise ValueError("hard failure compiled kernel belongs to another attempt")
        for name in (
            "stage",
            "code",
            "boundary",
            "subject_key",
            "message",
            "exception_type",
            "exception_message",
        ):
            _require_text(name, getattr(self, name))
        _require_digest("hard failure evidence digest", self.evidence_digest)
        if self.code != "ARTIFACT_INVALID":
            raise ValueError(
                "Stage-0 hard failure must be adapter-owned ARTIFACT_INVALID"
            )
        expected_boundary = {
            "entry": "adapter.kernel.materialize",
            "semantic": "adapter.semantic_analysis",
        }.get(self.stage)
        if expected_boundary is None or self.boundary != expected_boundary:
            raise ValueError("hard failure stage/boundary contract is invalid")
        if (self.stage == "entry") != (self.compiled is None):
            raise ValueError(
                "entry failure has no PrimFunc; semantic failure must retain it"
            )
        if self.subject_key != f"stage:{self.stage}":
            raise ValueError("hard failure subject does not identify its exact stage")
        expected_evidence = content_digest(
            {
                "code": self.code,
                "exception_message": self.exception_message,
                "exception_type": self.exception_type,
                "kernel_class": self.attempt.kernel_class,
                "message": self.message,
                "stage": self.stage,
            }
        )
        if self.evidence_digest != expected_evidence:
            raise ValueError("hard failure evidence digest is not canonical")

    @property
    def digest(self) -> str:
        return content_digest(
            {
                "schema_version": "adapter-hard-failure-occurrence/v1",
                **_wire_value(asdict(self)),
            }
        )


@dataclass(frozen=True)
class Stage0EnvironmentIdentity:
    """Versioned toolchain and source snapshot that produced the fresh capture."""

    tileops_revision: str
    tilelang_version: str
    tilelang_source_identity: str
    tilesight_revision: str
    adapter_base_revision: str
    adapter_base_tree_digest: str
    source_file_digests: tuple[tuple[str, str], ...]
    python_version: str
    torch_version: str
    cuda_toolkit_version: str
    driver_version: str
    gpu_arch: str
    gpu_name: str
    locked_sm_clock_mhz: int
    locked_memory_clock_mhz: int
    capture_host_label: str

    def __post_init__(self) -> None:
        for name in (
            "tileops_revision",
            "tilelang_version",
            "tilelang_source_identity",
            "tilesight_revision",
            "adapter_base_revision",
            "python_version",
            "torch_version",
            "cuda_toolkit_version",
            "driver_version",
            "gpu_arch",
            "gpu_name",
            "capture_host_label",
        ):
            _require_text(name, getattr(self, name))
        _require_digest("adapter base tree digest", self.adapter_base_tree_digest)
        paths = []
        if type(self.source_file_digests) is not tuple or not self.source_file_digests:
            raise ValueError("environment identity requires capture source digests")
        for path, digest in self.source_file_digests:
            _require_text("source file path", path)
            _require_digest("source file digest", digest)
            paths.append(path)
        if len(paths) != len(set(paths)):
            raise ValueError("environment source file inventory contains duplicates")
        if self.locked_sm_clock_mhz <= 0 or self.locked_memory_clock_mhz <= 0:
            raise ValueError("locked H200 clocks must be positive")
        observed_target = (
            self.gpu_name,
            self.gpu_arch,
            self.locked_sm_clock_mhz,
            self.locked_memory_clock_mhz,
        )
        expected_target = ("NVIDIA H200", "sm_90a", 1500, 3201)
        if observed_target != expected_target:
            raise ValueError("Stage-0 requires the locked NVIDIA H200 target contract")

    @property
    def digest(self) -> str:
        return content_digest(
            {
                "schema_version": "tileops-stage0-environment/v1",
                **_wire_value(asdict(self)),
            }
        )


@dataclass(frozen=True)
class Stage0GeneratorIdentity:
    """Exact uncommitted source snapshot that interprets Stage-0 evidence."""

    adapter_base_revision: str
    adapter_base_tree_digest: str
    source_file_digests: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _require_text("generator adapter base revision", self.adapter_base_revision)
        _require_digest(
            "generator adapter base tree digest", self.adapter_base_tree_digest
        )
        if type(self.source_file_digests) is not tuple or not self.source_file_digests:
            raise ValueError("generator identity requires source file digests")
        paths = []
        for path, digest in self.source_file_digests:
            _require_text("generator source path", path)
            _require_digest("generator source digest", digest)
            paths.append(path)
        if len(paths) != len(set(paths)):
            raise ValueError("generator source inventory contains duplicates")

    @property
    def digest(self) -> str:
        return content_digest(
            {
                "schema_version": "tileops-stage0-generator/v1",
                **_wire_value(asdict(self)),
            }
        )


@dataclass(frozen=True)
class Stage0Baseline:
    tileops_revision: str
    environment: Stage0EnvironmentIdentity
    generator_identity: Stage0GeneratorIdentity
    entry_provider_snapshot_digest: str
    source_manifest_digests: tuple[str, ...]
    entries: tuple[EntryDispositionRecord, ...]
    requests: tuple[LoweringRequestKey, ...]
    launches: tuple[LaunchCardinalityRecord, ...]
    subject_resolutions: tuple[RequestSubjectResolution, ...]
    subject_occurrences: tuple[SubjectOccurrenceRecord, ...]
    semantic_occurrence_owners: tuple[SemanticOccurrenceOwnerRecord, ...]
    launch_projections: tuple[LaunchProjectionRecord, ...] = ()
    observed_call_occurrence_keys: tuple[str, ...] = ()
    semantic_access_occurrence_keys: tuple[str, ...] = ()
    semantic_effect_occurrence_keys: tuple[str, ...] = ()
    unconsumed_access_occurrence_keys: tuple[str, ...] = ()
    adapter_hard_failures: tuple[AdapterHardFailureOccurrence, ...] = ()
    cost_closed_result_conflict_request_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text("tileops_revision", self.tileops_revision)
        if not isinstance(self.environment, Stage0EnvironmentIdentity):
            raise TypeError("environment must be a Stage0EnvironmentIdentity")
        if self.environment.tileops_revision != self.tileops_revision:
            raise ValueError("environment targets another TileOps revision")
        if not isinstance(self.generator_identity, Stage0GeneratorIdentity):
            raise TypeError("generator_identity must be a Stage0GeneratorIdentity")
        if (
            self.generator_identity.adapter_base_revision
            != self.environment.adapter_base_revision
            or self.generator_identity.adapter_base_tree_digest
            != self.environment.adapter_base_tree_digest
        ):
            raise ValueError(
                "capture and generator identities use different adapter bases"
            )
        _require_digest(
            "entry provider snapshot digest", self.entry_provider_snapshot_digest
        )
        if not self.source_manifest_digests:
            raise ValueError(
                "Stage-0 baseline requires content-addressed source evidence"
            )
        for item in self.source_manifest_digests:
            _require_digest("source_manifest_digest", item)
        if len(set(self.source_manifest_digests)) != len(self.source_manifest_digests):
            raise ValueError("source manifest digests must be unique")
        for label, values in (
            ("observed call occurrence", self.observed_call_occurrence_keys),
            ("semantic access occurrence", self.semantic_access_occurrence_keys),
            ("semantic effect occurrence", self.semantic_effect_occurrence_keys),
            ("unconsumed access occurrence", self.unconsumed_access_occurrence_keys),
            (
                "cost-closed result conflict",
                self.cost_closed_result_conflict_request_digests,
            ),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} inventory contains duplicates")
            for item in values:
                _require_digest(f"{label} key", item)
        hard_failure_digests = [item.digest for item in self.adapter_hard_failures]
        if len(hard_failure_digests) != len(set(hard_failure_digests)):
            raise ValueError(
                "adapter hard failure occurrence inventory contains duplicates"
            )
        self._validate_conservation()

    def _validate_conservation(self) -> None:
        attempt_digests = [item.attempt.digest for item in self.entries]
        if len(attempt_digests) != len(set(attempt_digests)):
            raise ValueError("each EntryAttemptKey must have exactly one disposition")
        compiled = {
            item.compiled.digest: item.compiled
            for item in self.entries
            if item.compiled is not None
        }
        if len(compiled) != sum(item.compiled is not None for item in self.entries):
            raise ValueError(
                "each CompiledKernelKey must be owned by exactly one attempt"
            )
        request_digests = [item.digest for item in self.requests]
        if len(request_digests) != len(set(request_digests)):
            raise ValueError("LoweringRequestKey inventory contains duplicates")
        foreign_requests = [
            item.digest for item in self.requests if item.kernel.digest not in compiled
        ]
        if foreign_requests:
            raise ValueError("request inventory contains a foreign compiled kernel")
        resolution_requests = [item.request.digest for item in self.subject_resolutions]
        if set(resolution_requests) != set(request_digests) or len(
            resolution_requests
        ) != len(set(resolution_requests)):
            raise ValueError(
                "subject-resolution ledger must cover each request exactly once"
            )
        for resolution in self.subject_resolutions:
            if (
                resolution.request.request_role is RequestRole.PERIODIC_WITNESS
                and resolution.status is not SubjectResolutionStatus.RESOLVED
            ):
                raise ValueError("periodic witness must resolve its frozen occurrence")
        subject_by_owner_and_key = {
            (item.kernel.digest, item.subject_key): item
            for item in self.subject_occurrences
        }
        if len(subject_by_owner_and_key) != len(self.subject_occurrences):
            raise ValueError("subject occurrence universe contains duplicates")
        for occurrence in self.subject_occurrences:
            if occurrence.kernel.digest not in compiled:
                raise ValueError(
                    "subject occurrence belongs to a foreign compiled kernel"
                )
        referenced_subjects: list[tuple[str, str]] = []
        for resolution in self.subject_resolutions:
            occurrences = []
            for key in resolution.actual_subject_keys:
                occurrence = subject_by_owner_and_key.get(
                    (resolution.request.kernel.digest, key)
                )
                if occurrence is None:
                    raise ValueError(
                        "subject resolution references an unknown occurrence"
                    )
                occurrences.append(occurrence)
                referenced_subjects.append(
                    (occurrence.kernel.digest, occurrence.subject_key)
                )
            if tuple(item.evidence_digest for item in occurrences) != (
                resolution.occurrence_evidence_digests
            ):
                raise ValueError(
                    "subject resolution evidence does not match its occurrences"
                )
            if resolution.request.request_role is RequestRole.PERIODIC_WITNESS:
                if (
                    not occurrences
                    or occurrences[0].kind is not SubjectOccurrenceKind.PERIODIC_REGION
                ):
                    raise ValueError(
                        "periodic request does not select a periodic occurrence"
                    )
            elif any(
                item.kind is not SubjectOccurrenceKind.NATIVE_REGION
                for item in occurrences
            ):
                raise ValueError(
                    "kernel-latency request can only resolve native regions"
                )
        if Counter(referenced_subjects) != Counter(subject_by_owner_and_key.keys()):
            raise ValueError(
                "subject occurrence universe must be referenced exactly once"
            )
        for digest in compiled:
            products = [
                item
                for item in self.requests
                if item.kernel.digest == digest
                and item.request_role is RequestRole.KERNEL_LATENCY
            ]
            if len(products) != 1:
                raise ValueError(
                    "each compiled kernel must have exactly one kernel-latency obligation"
                )
        launch_by_kernel = [item.kernel.digest for item in self.launches]
        if set(launch_by_kernel) != set(compiled) or len(launch_by_kernel) != len(
            set(launch_by_kernel)
        ):
            raise ValueError(
                "launch four-way partition must cover each compiled kernel exactly once"
            )
        launch_records = {item.kernel.digest: item for item in self.launches}
        semantic_owner_by_digest = {
            item.occurrence_digest: item for item in self.semantic_occurrence_owners
        }
        if len(semantic_owner_by_digest) != len(self.semantic_occurrence_owners):
            raise ValueError("semantic occurrence owner ledger contains duplicates")
        expected_semantic_owner_keys = (
            set(self.observed_call_occurrence_keys)
            | set(self.semantic_access_occurrence_keys)
            | set(self.semantic_effect_occurrence_keys)
        )
        if set(semantic_owner_by_digest) != expected_semantic_owner_keys:
            raise ValueError(
                "semantic occurrence owner ledger must cover every occurrence"
            )
        for owner in self.semantic_occurrence_owners:
            if owner.kernel.digest not in compiled:
                raise ValueError(
                    "semantic occurrence owner references a foreign kernel"
                )
            expected_kind = (
                LaunchProjectionOwnerKind.CALL_OCCURRENCE
                if owner.occurrence_digest in self.observed_call_occurrence_keys
                else LaunchProjectionOwnerKind.ACCESS_OCCURRENCE
                if owner.occurrence_digest in self.semantic_access_occurrence_keys
                else LaunchProjectionOwnerKind.EFFECT_OCCURRENCE
            )
            if owner.kind is not expected_kind:
                raise ValueError("semantic occurrence owner kind is inconsistent")
        expected_projection_owners = {
            **{
                item.digest: LaunchProjectionOwnerKind.REQUEST for item in self.requests
            },
            **{
                item: LaunchProjectionOwnerKind.CALL_OCCURRENCE
                for item in self.observed_call_occurrence_keys
            },
            **{
                item: LaunchProjectionOwnerKind.ACCESS_OCCURRENCE
                for item in self.semantic_access_occurrence_keys
            },
            **{
                item: LaunchProjectionOwnerKind.EFFECT_OCCURRENCE
                for item in self.semantic_effect_occurrence_keys
            },
        }
        projection_owners = [item.owner_digest for item in self.launch_projections]
        if set(projection_owners) != set(expected_projection_owners) or len(
            projection_owners
        ) != len(set(projection_owners)):
            raise ValueError(
                "launch projection ledger must cover every request/effect exactly once"
            )
        for projection in self.launch_projections:
            if (
                projection.owner_kind
                is not expected_projection_owners[projection.owner_digest]
            ):
                raise ValueError(
                    "launch projection owner kind disagrees with its universe"
                )
            launch = launch_records.get(projection.kernel.digest)
            if launch is None:
                raise ValueError(
                    "launch projection references a foreign compiled kernel"
                )
            if (
                projection.disposition is not launch.disposition
                or projection.launch_evidence_digest != launch.evidence_digest
            ):
                raise ValueError(
                    "launch projection disagrees with compiled launch evidence"
                )
            if projection.owner_kind is LaunchProjectionOwnerKind.REQUEST:
                request = next(
                    item
                    for item in self.requests
                    if item.digest == projection.owner_digest
                )
                if projection.kernel != request.kernel:
                    raise ValueError(
                        "request launch projection belongs to another kernel"
                    )
            else:
                owner = semantic_owner_by_digest[projection.owner_digest]
                if projection.kernel != owner.kernel:
                    raise ValueError(
                        "semantic launch projection belongs to another kernel"
                    )
        if not set(self.unconsumed_access_occurrence_keys) <= set(
            self.semantic_access_occurrence_keys
        ):
            raise ValueError(
                "unconsumed accesses must belong to the semantic access universe"
            )
        for failure in self.adapter_hard_failures:
            if failure.attempt.digest not in attempt_digests:
                raise ValueError("adapter hard failure belongs to a foreign attempt")
            if failure.compiled is not None and failure.compiled.digest not in compiled:
                raise ValueError(
                    "adapter hard failure belongs to a foreign compiled kernel"
                )
            entry = next(
                item for item in self.entries if item.attempt == failure.attempt
            )
            expected_disposition = (
                EntryDisposition.ADAPTER_ENTRY_FAILED
                if failure.stage == "entry"
                else EntryDisposition.CONCRETE_PRIMFUNC
            )
            if entry.disposition is not expected_disposition:
                raise ValueError("hard failure contradicts its entry disposition")
        if not set(self.cost_closed_result_conflict_request_digests) <= set(
            request_digests
        ):
            raise ValueError(
                "cost-closed conflicts must belong to the request universe"
            )

    @property
    def payload_digest(self) -> str:
        return content_digest(self.to_payload())

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": STAGE0_BASELINE_SCHEMA_VERSION,
            "identity_schema_version": COVERAGE_IDENTITY_SCHEMA_VERSION,
            "request_contract_registry_digest": REQUEST_CONTRACT_REGISTRY_DIGEST,
            "tileops_revision": self.tileops_revision,
            "environment": _wire_value(asdict(self.environment)),
            "generator_identity": _wire_value(asdict(self.generator_identity)),
            "entry_provider_snapshot_digest": self.entry_provider_snapshot_digest,
            "source_manifest_digests": list(self.source_manifest_digests),
            "entries": [_wire_value(asdict(item)) for item in self.entries],
            "requests": [_wire_value(asdict(item)) for item in self.requests],
            "launches": [_wire_value(asdict(item)) for item in self.launches],
            "subject_resolutions": [
                _wire_value(asdict(item)) for item in self.subject_resolutions
            ],
            "subject_occurrences": [
                _wire_value(asdict(item)) for item in self.subject_occurrences
            ],
            "semantic_occurrence_owners": [
                _wire_value(asdict(item)) for item in self.semantic_occurrence_owners
            ],
            "launch_projections": [
                _wire_value(asdict(item)) for item in self.launch_projections
            ],
            "observed_call_occurrence_keys": list(self.observed_call_occurrence_keys),
            "semantic_access_occurrence_keys": list(
                self.semantic_access_occurrence_keys
            ),
            "semantic_effect_occurrence_keys": list(
                self.semantic_effect_occurrence_keys
            ),
            "unconsumed_access_occurrence_keys": list(
                self.unconsumed_access_occurrence_keys
            ),
            "adapter_hard_failures": [
                _wire_value(asdict(item)) for item in self.adapter_hard_failures
            ],
            "cost_closed_result_conflict_request_digests": list(
                self.cost_closed_result_conflict_request_digests
            ),
            "counts": {
                "attempts": len(self.entries),
                "compiled_kernels": sum(
                    item.compiled is not None for item in self.entries
                ),
                "requests": len(self.requests),
                "launch_records": len(self.launches),
                "subject_resolutions": len(self.subject_resolutions),
                "subject_occurrences": len(self.subject_occurrences),
                "semantic_occurrence_owners": len(self.semantic_occurrence_owners),
                "launch_projections": len(self.launch_projections),
                "subject_resolution_statuses": {
                    value.value: sum(
                        item.status is value for item in self.subject_resolutions
                    )
                    for value in SubjectResolutionStatus
                },
                "observed_call_occurrences": len(self.observed_call_occurrence_keys),
                "semantic_access_occurrences": len(
                    self.semantic_access_occurrence_keys
                ),
                "semantic_effect_occurrences": len(
                    self.semantic_effect_occurrence_keys
                ),
                "unconsumed_access_occurrences": len(
                    self.unconsumed_access_occurrence_keys
                ),
                "adapter_hard_failures": len(self.adapter_hard_failures),
                "cost_closed_result_conflicts": len(
                    self.cost_closed_result_conflict_request_digests
                ),
                "entry_dispositions": {
                    value.value: sum(item.disposition is value for item in self.entries)
                    for value in EntryDisposition
                },
                "launch_dispositions": {
                    value.value: sum(
                        item.disposition is value for item in self.launches
                    )
                    for value in LaunchDisposition
                },
            },
        }


def stage0_baseline_from_payload(payload: Mapping[str, Any]) -> Stage0Baseline:
    """Decode and revalidate a Stage-0 payload; serialized enums are untrusted."""

    if payload.get("schema_version") != STAGE0_BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported Stage-0 baseline schema")
    if payload.get("identity_schema_version") != COVERAGE_IDENTITY_SCHEMA_VERSION:
        raise ValueError("unsupported coverage identity schema")
    if (
        payload.get("request_contract_registry_digest")
        != REQUEST_CONTRACT_REGISTRY_DIGEST
    ):
        raise ValueError("Stage-0 payload uses a foreign request-contract registry")

    def attempt(value: Mapping[str, Any]) -> EntryAttemptKey:
        return EntryAttemptKey(**dict(value))

    def compiled(value: Mapping[str, Any]) -> CompiledKernelKey:
        raw = dict(value)
        raw["entry_attempt"] = attempt(raw["entry_attempt"])
        return CompiledKernelKey(**raw)

    entries = []
    for value in payload.get("entries", []):
        raw = dict(value)
        raw["attempt"] = attempt(raw["attempt"])
        raw["disposition"] = EntryDisposition(raw["disposition"])
        raw["compiled"] = (
            None if raw.get("compiled") is None else compiled(raw["compiled"])
        )
        entries.append(EntryDispositionRecord(**raw))
    requests = []
    for value in payload.get("requests", []):
        raw = dict(value)
        raw["kernel"] = compiled(raw["kernel"])
        raw["request_role"] = RequestRole(raw["request_role"])
        raw["request_scope"] = RequestScope(raw["request_scope"])
        raw["subject_selector_kind"] = SubjectSelectorKind(raw["subject_selector_kind"])
        requests.append(LoweringRequestKey(**raw))
    launches = []
    for value in payload.get("launches", []):
        raw = dict(value)
        raw["kernel"] = compiled(raw["kernel"])
        raw["disposition"] = LaunchDisposition(raw["disposition"])
        raw["launch_domain_ids"] = tuple(raw["launch_domain_ids"])
        launches.append(LaunchCardinalityRecord(**raw))
    resolutions = []
    for value in payload.get("subject_resolutions", []):
        raw = dict(value)
        request_raw = dict(raw["request"])
        request_raw["kernel"] = compiled(request_raw["kernel"])
        request_raw["request_role"] = RequestRole(request_raw["request_role"])
        request_raw["request_scope"] = RequestScope(request_raw["request_scope"])
        request_raw["subject_selector_kind"] = SubjectSelectorKind(
            request_raw["subject_selector_kind"]
        )
        raw["request"] = LoweringRequestKey(**request_raw)
        raw["status"] = SubjectResolutionStatus(raw["status"])
        raw["actual_subject_keys"] = tuple(raw["actual_subject_keys"])
        raw["occurrence_evidence_digests"] = tuple(raw["occurrence_evidence_digests"])
        raw["actual_subject_digests"] = tuple(raw["actual_subject_digests"])
        resolutions.append(RequestSubjectResolution(**raw))
    subject_occurrences = []
    for value in payload.get("subject_occurrences", []):
        raw = dict(value)
        raw["kernel"] = compiled(raw["kernel"])
        raw["kind"] = SubjectOccurrenceKind(raw["kind"])
        subject_occurrences.append(SubjectOccurrenceRecord(**raw))
    semantic_occurrence_owners = []
    for value in payload.get("semantic_occurrence_owners", []):
        raw = dict(value)
        raw["kernel"] = compiled(raw["kernel"])
        raw["kind"] = LaunchProjectionOwnerKind(raw["kind"])
        raw["source_occurrence_ids"] = tuple(raw["source_occurrence_ids"])
        semantic_occurrence_owners.append(SemanticOccurrenceOwnerRecord(**raw))
    projections = []
    for value in payload.get("launch_projections", []):
        raw = dict(value)
        raw["owner_kind"] = LaunchProjectionOwnerKind(raw["owner_kind"])
        raw["kernel"] = compiled(raw["kernel"])
        raw["disposition"] = LaunchDisposition(raw["disposition"])
        projections.append(LaunchProjectionRecord(**raw))
    hard_failures = []
    for value in payload.get("adapter_hard_failures", []):
        raw = dict(value)
        raw["attempt"] = attempt(raw["attempt"])
        raw["compiled"] = (
            None if raw.get("compiled") is None else compiled(raw["compiled"])
        )
        hard_failures.append(AdapterHardFailureOccurrence(**raw))
    environment_raw = dict(payload["environment"])
    environment_raw["source_file_digests"] = tuple(
        tuple(item) for item in environment_raw["source_file_digests"]
    )
    environment = Stage0EnvironmentIdentity(**environment_raw)
    generator_raw = dict(payload["generator_identity"])
    generator_raw["source_file_digests"] = tuple(
        tuple(item) for item in generator_raw["source_file_digests"]
    )
    generator_identity = Stage0GeneratorIdentity(**generator_raw)
    baseline = Stage0Baseline(
        tileops_revision=str(payload["tileops_revision"]),
        environment=environment,
        generator_identity=generator_identity,
        entry_provider_snapshot_digest=str(payload["entry_provider_snapshot_digest"]),
        source_manifest_digests=tuple(payload["source_manifest_digests"]),
        entries=tuple(entries),
        requests=tuple(requests),
        launches=tuple(launches),
        subject_resolutions=tuple(resolutions),
        subject_occurrences=tuple(subject_occurrences),
        semantic_occurrence_owners=tuple(semantic_occurrence_owners),
        launch_projections=tuple(projections),
        observed_call_occurrence_keys=tuple(
            payload.get("observed_call_occurrence_keys", ())
        ),
        semantic_access_occurrence_keys=tuple(
            payload.get("semantic_access_occurrence_keys", ())
        ),
        semantic_effect_occurrence_keys=tuple(
            payload.get("semantic_effect_occurrence_keys", ())
        ),
        unconsumed_access_occurrence_keys=tuple(
            payload.get("unconsumed_access_occurrence_keys", ())
        ),
        adapter_hard_failures=tuple(hard_failures),
        cost_closed_result_conflict_request_digests=tuple(
            payload.get("cost_closed_result_conflict_request_digests", ())
        ),
    )
    if "counts" in payload and baseline.to_payload()["counts"] != payload["counts"]:
        raise ValueError("Stage-0 derived counts do not match its conserved inventory")
    return baseline


__all__ = [
    "CANONICAL_NATIVE_ROOT_POLICY_DIGEST",
    "CANONICAL_NATIVE_ROOT_SELECTOR_KEY",
    "COVERAGE_IDENTITY_SCHEMA_VERSION",
    "DEFAULT_MODELING_INTENT",
    "KERNEL_LATENCY_CONTRACT",
    "PERIODIC_WITNESS_CONTRACT",
    "REQUEST_CONTRACT_REGISTRY_DIGEST",
    "STAGE0_BASELINE_SCHEMA_VERSION",
    "AdapterHardFailureOccurrence",
    "CompiledKernelKey",
    "EntryAttemptKey",
    "EntryDisposition",
    "EntryDispositionRecord",
    "LaunchCardinalityRecord",
    "LaunchDisposition",
    "LaunchProjectionOwnerKind",
    "LaunchProjectionRecord",
    "LoweringRequestKey",
    "ModelingIntent",
    "RequestRole",
    "RequestScope",
    "RequestSubjectResolution",
    "SemanticOccurrenceOwnerRecord",
    "Stage0Baseline",
    "Stage0EnvironmentIdentity",
    "Stage0GeneratorIdentity",
    "SubjectOccurrenceKind",
    "SubjectOccurrenceRecord",
    "SubjectResolutionStatus",
    "SubjectSelectorKind",
    "actual_subject_digest",
    "periodic_selector_policy_digest",
    "stage0_baseline_from_payload",
]
