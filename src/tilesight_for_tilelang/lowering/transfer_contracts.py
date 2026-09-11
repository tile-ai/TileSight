"""Data-only contracts for direct-memory Work and its cost composition.

The semantic side records only access-stream facts that can be proved from the
semantic tree and resolved execution domain.  The cost side keeps local
completion separate from resource service.  Neither contract selects a
calibration model or assumes that a memory service is blocking.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal, TypeAlias

AccessDirection = Literal["read", "write"]
CompletionRelation = Literal["blocking", "deferred"]
AccessScalar = int | str

COPY_CONVERSION_KEY = "tl.work.copy_conversion"
COPY_CONVERSION_SCHEMA = "typed-copy-conversion/v1"


def copy_storage_dtype(dtype: str) -> str:
    """Storage spelling aliases only; never equate different numeric widths."""
    return {"float": "float32", "half": "float16", "double": "float64"}.get(
        dtype, dtype
    )


@dataclass(frozen=True)
class CopyConversion:
    """Numeric conversion attached to one copy, with one repetition owner.

    The interpreter records intrinsic elements. Execution projection alone
    multiplies execution_multiplier; a backend consumes logical_elements once.
    Both read and write access identities are retained in source_access_ids.
    """

    source_dtype: str
    destination_dtype: str
    base_elements: int
    execution_multiplier: int
    source_access_ids: tuple[str, ...]
    schema_version: str = COPY_CONVERSION_SCHEMA

    def __post_init__(self):
        if self.schema_version != COPY_CONVERSION_SCHEMA:
            raise ValueError("unknown typed-copy conversion schema")
        if (
            not self.source_dtype
            or not self.destination_dtype
            or self.source_dtype == self.destination_dtype
        ):
            raise ValueError("conversion requires two different storage dtypes")
        for value in (self.base_elements, self.execution_multiplier):
            if type(value) is not int or value < 0:
                raise ValueError("conversion counts must be nonnegative integers")
        _require_ids("copy conversion source access IDs", self.source_access_ids)

    @property
    def logical_elements(self) -> int:
        return self.base_elements * self.execution_multiplier

    def payload(self) -> tuple:
        return tuple(
            sorted(
                (
                    ("schema_version", self.schema_version),
                    ("source_dtype", self.source_dtype),
                    ("destination_dtype", self.destination_dtype),
                    ("base_elements", self.base_elements),
                    ("execution_multiplier", self.execution_multiplier),
                    ("source_access_ids", self.source_access_ids),
                )
            )
        )


def copy_conversion(attrs) -> CopyConversion | None:
    """Read the single versioned Work attribute used by every consumer."""
    value = dict(attrs).get(COPY_CONVERSION_KEY)
    if value is None:
        return None
    fields = dict(value)
    if len(fields) != len(value):
        raise ValueError("duplicate typed-copy conversion fields")
    fields["source_access_ids"] = tuple(fields["source_access_ids"])
    return CopyConversion(**fields)


def _require_id(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty normalized string")


def _require_ids(label: str, values: tuple[str, ...], *, nonempty: bool = True) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if any(
        type(value) is not str or not value or value.strip() != value
        for value in values
    ):
        raise ValueError(f"{label} must contain normalized non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} cannot contain duplicates")


def _require_digest(label: str, value: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _require_nonnegative(label: str, value: float) -> None:
    if type(value) not in {int, float} or not isfinite(float(value)) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")


def _require_positive(label: str, value: float) -> None:
    _require_nonnegative(label, value)
    if value == 0:
        raise ValueError(f"{label} must be positive")


@dataclass(frozen=True)
class ExactAccessStreamFact:
    """One proved ideal-coalesced semantic read or write stream.

    ``semantic_access_bytes`` is the width of one semantic access by one
    participating thread.  It is deliberately not a SASS instruction width.
    """

    direction: AccessDirection
    total_logical_bytes: int
    participating_threads: int
    semantic_access_bytes: int
    total_access_count: int
    max_accesses_per_thread: int
    coalescing_policy: Literal["ideal_contiguous"]
    source_access_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.direction not in {"read", "write"}:
            raise ValueError(f"unknown access direction: {self.direction!r}")
        for label, value in (
            ("total logical bytes", self.total_logical_bytes),
            ("participating threads", self.participating_threads),
            ("semantic access bytes", self.semantic_access_bytes),
            ("total access count", self.total_access_count),
            ("maximum accesses per thread", self.max_accesses_per_thread),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{label} must be a positive integer")
        if self.coalescing_policy != "ideal_contiguous":
            raise ValueError("unsupported access-stream coalescing policy")
        _require_ids("source access IDs", self.source_access_ids)
        if self.total_logical_bytes != (
            self.total_access_count * self.semantic_access_bytes
        ):
            raise ValueError(
                "total logical bytes must equal access count times semantic width"
            )
        if self.total_access_count < self.participating_threads:
            raise ValueError(
                "every participating thread must issue at least one access"
            )
        if self.max_accesses_per_thread < ceil(
            self.total_access_count / self.participating_threads
        ):
            raise ValueError("maximum per-thread access count is too small")
        if self.max_accesses_per_thread > (
            self.total_access_count - self.participating_threads + 1
        ):
            raise ValueError("maximum per-thread access count is not realizable")

    def validate_execution_domain(self, execution_domain_threads: int) -> None:
        """Prove that stream participation fits its resolved execution domain."""

        if type(execution_domain_threads) is not int or execution_domain_threads <= 0:
            raise ValueError("execution-domain threads must be a positive integer")
        if self.participating_threads > execution_domain_threads:
            raise ValueError("participating threads exceed the execution domain")


@dataclass(frozen=True)
class ResolvedExecutionDomainFact:
    """A thread domain proved by one operation's semantic region ancestry."""

    owner_operation_id: str
    threads: int
    thread_axis_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("execution-domain owner operation", self.owner_operation_id)
        if type(self.threads) is not int or self.threads <= 0:
            raise ValueError("resolved execution-domain threads must be positive")
        _require_ids("resolved execution-domain thread axes", self.thread_axis_ids)
        _require_ids("resolved execution-domain evidence", self.evidence_ids)
        if not set(self.thread_axis_ids).issubset(self.evidence_ids):
            raise ValueError("thread axes must be retained as execution evidence")


_ACCESS_STREAM_FIELDS = frozenset(
    {
        "direction",
        "total_logical_bytes",
        "participating_threads",
        "semantic_access_bytes",
        "total_access_count",
        "max_accesses_per_thread",
        "coalescing_policy",
    }
)


@dataclass(frozen=True)
class UnresolvedAccessStreamFact:
    """An access stream with explicit unknowns and no invented numeric values."""

    direction: AccessDirection | None
    known_fields: tuple[tuple[str, AccessScalar], ...]
    unresolved_fields: tuple[str, ...]
    source_access_ids: tuple[str, ...]
    reason_code: str

    def __post_init__(self) -> None:
        if self.direction not in {None, "read", "write"}:
            raise ValueError(f"unknown access direction: {self.direction!r}")
        keys = tuple(key for key, _value in self.known_fields)
        expected_types = {
            "total_logical_bytes": int,
            "participating_threads": int,
            "semantic_access_bytes": int,
            "total_access_count": int,
            "max_accesses_per_thread": int,
            "coalescing_policy": str,
        }
        if any(
            type(key) is not str
            or key not in expected_types
            or type(value) is not expected_types.get(key)
            or type(value) is int
            and value <= 0
            or type(value) is str
            and (not value or value.strip() != value)
            for key, value in self.known_fields
        ):
            raise ValueError("known stream fields have an invalid type or value")
        if len(keys) != len(set(keys)) or tuple(sorted(keys)) != keys:
            raise ValueError("known stream fields must be sorted and unique")
        _require_ids("unresolved stream fields", self.unresolved_fields)
        if tuple(sorted(self.unresolved_fields)) != self.unresolved_fields:
            raise ValueError("unresolved stream fields must be sorted")
        if not set(self.unresolved_fields).issubset(_ACCESS_STREAM_FIELDS):
            raise ValueError("unresolved stream contains an unknown field name")
        if set(keys) & set(self.unresolved_fields):
            raise ValueError("known and unresolved stream fields must be disjoint")
        if self.direction is None and "direction" not in self.unresolved_fields:
            raise ValueError("unknown stream direction must be explicitly unresolved")
        if self.direction is not None and "direction" in self.unresolved_fields:
            raise ValueError("known stream direction cannot also be unresolved")
        covered = set(keys) | set(self.unresolved_fields)
        if self.direction is not None:
            covered.add("direction")
        if covered != _ACCESS_STREAM_FIELDS:
            raise ValueError("known and unresolved fields must cover the stream schema")
        known = dict(self.known_fields)
        coalescing = known.get("coalescing_policy")
        if coalescing is not None and coalescing != "ideal_contiguous":
            raise ValueError("known coalescing policy is unsupported")
        count = known.get("total_access_count")
        width = known.get("semantic_access_bytes")
        total_bytes = known.get("total_logical_bytes")
        if (
            count is not None
            and width is not None
            and total_bytes is not None
            and total_bytes != count * width
        ):
            raise ValueError("known access count, width and bytes disagree")
        participants = known.get("participating_threads")
        maximum = known.get("max_accesses_per_thread")
        if count is not None and participants is not None:
            if count < participants:
                raise ValueError(
                    "known access count cannot cover participating threads"
                )
            if maximum is not None and not (
                ceil(count / participants) <= maximum <= count - participants + 1
            ):
                raise ValueError("known maximum per-thread count is not realizable")
        _require_ids("source access IDs", self.source_access_ids)
        _require_id("unresolved stream reason code", self.reason_code)


AccessStreamFact: TypeAlias = ExactAccessStreamFact | UnresolvedAccessStreamFact


@dataclass(frozen=True)
class AccessStreamProjectionSet:
    """Versioned stream projection kept beside the legacy access footprint.

    The projection is deliberately not added to ``AccessProjectionSet`` v1.
    A future Work schema may consume it explicitly without changing the old
    public codec or historical report digests.
    """

    schema_version: Literal["tl.access-stream/v1"]
    owner_operation_id: str
    execution_domain_threads: int | None
    execution_domain_evidence_ids: tuple[str, ...]
    streams: tuple[AccessStreamFact, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != "tl.access-stream/v1":
            raise ValueError("unknown access-stream projection schema")
        _require_id("access-stream owner operation ID", self.owner_operation_id)
        if self.execution_domain_threads is not None and (
            type(self.execution_domain_threads) is not int
            or self.execution_domain_threads <= 0
        ):
            raise ValueError("access-stream execution domain must be positive")
        if not self.streams:
            raise ValueError("access-stream projection requires at least one stream")
        _require_ids(
            "access-stream execution-domain evidence IDs",
            self.execution_domain_evidence_ids,
            nonempty=self.execution_domain_threads is not None,
        )
        if (self.execution_domain_threads is None) != (
            not self.execution_domain_evidence_ids
        ):
            raise ValueError("execution-domain value and evidence must appear together")
        identities = tuple(
            (item.direction, item.source_access_ids) for item in self.streams
        )
        if len(identities) != len(set(identities)):
            raise ValueError("access-stream projection repeats a direction/source pair")
        for item in self.streams:
            if type(item) is ExactAccessStreamFact:
                if self.execution_domain_threads is None:
                    raise ValueError(
                        "exact stream requires a resolved execution domain"
                    )
                item.validate_execution_domain(self.execution_domain_threads)
        _require_ids("access-stream evidence IDs", self.evidence_ids)
        if not set(self.execution_domain_evidence_ids).issubset(self.evidence_ids):
            raise ValueError(
                "execution-domain evidence must be retained by the stream projection"
            )

    @property
    def status(self) -> Literal["exact", "unresolved"]:
        return (
            "exact"
            if all(type(item) is ExactAccessStreamFact for item in self.streams)
            else "unresolved"
        )

    @property
    def exact_read_bytes(self) -> int | None:
        if self.status != "exact":
            return None
        return sum(
            item.total_logical_bytes
            for item in self.streams
            if item.direction == "read"
        )

    @property
    def exact_write_bytes(self) -> int | None:
        if self.status != "exact":
            return None
        return sum(
            item.total_logical_bytes
            for item in self.streams
            if item.direction == "write"
        )


class UnresolvedAccessStreamError(ValueError):
    """Raised when an unresolved stream is offered to a calibration key."""


def access_stream_calibration_fields(
    stream: AccessStreamFact,
) -> tuple[tuple[str, int | str], ...]:
    """Return the source-independent key fields for one exact stream.

    This is intentionally the only public stream-to-calibration projection.
    It rejects unresolved input rather than encoding unknowns as zero or one.
    """

    if type(stream) is not ExactAccessStreamFact:
        raise UnresolvedAccessStreamError(
            "an unresolved access stream cannot produce a calibration key"
        )
    return (
        ("coalescing_policy", stream.coalescing_policy),
        ("direction", stream.direction),
        ("max_accesses_per_thread", stream.max_accesses_per_thread),
        ("participating_threads", stream.participating_threads),
        ("semantic_access_bytes", stream.semantic_access_bytes),
        ("total_access_count", stream.total_access_count),
        ("total_logical_bytes", stream.total_logical_bytes),
    )


@dataclass(frozen=True)
class LocalCompletionContribution:
    """CTA-local time until the semantic transfer operation can complete."""

    latency_s: float
    calibration_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_positive("local completion latency", self.latency_s)
        _require_id("local completion calibration ID", self.calibration_id)
        _require_id("local completion source ID", self.source_id)
        _require_digest("local completion payload digest", self.payload_digest)
        _require_ids("local completion assumptions", self.assumptions, nonempty=False)


@dataclass(frozen=True)
class EvidenceOwner:
    """Owner of one independently derived part of a cost contribution."""

    model_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id("evidence owner model ID", self.model_id)
        _require_id("evidence owner source ID", self.source_id)
        _require_digest("evidence owner payload digest", self.payload_digest)
        _require_ids("evidence owner assumptions", self.assumptions, nonempty=False)


@dataclass(frozen=True)
class ResourceCompletionBinding:
    """Per-resource ordering fact, independent of service-time calibration."""

    resource: str
    offset_s: float
    completion_relation: CompletionRelation
    owner: EvidenceOwner

    def __post_init__(self) -> None:
        _require_id("completion-binding resource", self.resource)
        _require_nonnegative("completion-binding offset", self.offset_s)
        if self.completion_relation not in {"blocking", "deferred"}:
            raise ValueError("unknown resource completion relation")


@dataclass(frozen=True)
class ResourceServiceContribution:
    """One resource interval with an explicit completion relationship."""

    resource: str
    service_time_s: float
    offset_s: float
    completion_relation: CompletionRelation
    calibration_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...]
    completion_owner: EvidenceOwner
    upstream_service_owners: tuple[EvidenceOwner, ...] = ()
    upstream_completion_owners: tuple[EvidenceOwner, ...] = ()

    def __post_init__(self) -> None:
        _require_id("resource", self.resource)
        _require_positive("resource service time", self.service_time_s)
        _require_nonnegative("resource service offset", self.offset_s)
        if self.completion_relation not in {"blocking", "deferred"}:
            raise ValueError("unknown resource completion relation")
        _require_id("resource calibration ID", self.calibration_id)
        _require_id("resource source ID", self.source_id)
        _require_digest("resource payload digest", self.payload_digest)
        _require_ids("resource assumptions", self.assumptions, nonempty=False)
        if len(self.upstream_service_owners) != len(set(self.upstream_service_owners)):
            raise ValueError("upstream resource-service owners must be unique")
        if len(self.upstream_completion_owners) != len(
            set(self.upstream_completion_owners)
        ):
            raise ValueError("upstream completion owners must be unique")


@dataclass(frozen=True)
class ResourceCostProvenance:
    """Persistent owner and source identity for one Phase resource service."""

    resource: str
    calibration_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...]
    completion_relation: CompletionRelation
    offset_s: float
    completion_owner: EvidenceOwner
    upstream_service_owners: tuple[EvidenceOwner, ...] = ()
    upstream_completion_owners: tuple[EvidenceOwner, ...] = ()

    def __post_init__(self) -> None:
        _require_id("resource provenance resource", self.resource)
        _require_id("resource provenance calibration ID", self.calibration_id)
        _require_id("resource provenance source ID", self.source_id)
        _require_digest("resource provenance payload digest", self.payload_digest)
        _require_ids(
            "resource provenance assumptions", self.assumptions, nonempty=False
        )
        if self.completion_relation not in {"blocking", "deferred"}:
            raise ValueError("unknown provenance completion relation")
        _require_nonnegative("resource provenance offset", self.offset_s)
        if len(self.upstream_service_owners) != len(set(self.upstream_service_owners)):
            raise ValueError("upstream resource provenance owners must be unique")
        if len(self.upstream_completion_owners) != len(
            set(self.upstream_completion_owners)
        ):
            raise ValueError("upstream completion provenance owners must be unique")


@dataclass(frozen=True)
class TransferCostContribution:
    """Complete pre-projection cost result for one semantic transfer Work."""

    local_completion: LocalCompletionContribution
    resource_services: tuple[ResourceServiceContribution, ...]

    def __post_init__(self) -> None:
        if not self.resource_services:
            raise ValueError("a transfer cost contribution requires resource service")
        names = tuple(item.resource for item in self.resource_services)
        if len(names) != len(set(names)):
            raise ValueError("transfer resource services must be unique")


@dataclass(frozen=True)
class BlockingPhaseCostProjection:
    """The portion that can be represented by one existing TileSight Phase."""

    latency_s: float
    local_completion: LocalCompletionContribution
    resource_services: tuple[ResourceServiceContribution, ...]

    def __post_init__(self) -> None:
        _require_nonnegative("blocking phase latency", self.latency_s)
        if not self.resource_services:
            raise ValueError("a blocking phase projection requires resource service")
        if any(
            item.completion_relation != "blocking" for item in self.resource_services
        ):
            raise ValueError(
                "blocking phase projection cannot contain deferred service"
            )
        service_names = tuple(item.resource for item in self.resource_services)
        if len(service_names) != len(set(service_names)):
            raise ValueError("blocking service resources must be unique")
        if (
            max(item.offset_s + item.service_time_s for item in self.resource_services)
            > self.latency_s + 1e-18
        ):
            raise ValueError("blocking resource interval exceeds phase completion")

    @property
    def resource_provenance(self) -> tuple[ResourceCostProvenance, ...]:
        """Derive provenance from services so duplicate facts cannot disagree."""

        return tuple(
            ResourceCostProvenance(
                resource=item.resource,
                calibration_id=item.calibration_id,
                source_id=item.source_id,
                payload_digest=item.payload_digest,
                assumptions=item.assumptions,
                completion_relation=item.completion_relation,
                offset_s=item.offset_s,
                completion_owner=item.completion_owner,
                upstream_service_owners=item.upstream_service_owners,
                upstream_completion_owners=item.upstream_completion_owners,
            )
            for item in self.resource_services
        )


@dataclass(frozen=True)
class LocalCompletionOnlyPhaseProjection:
    """A preserved local phase that still needs a calibrated issue resource.

    TileSight currently requires every Phase to own a resource interval.  This
    contract prevents an all-deferred transfer from losing its local
    completion while making the missing resource binding explicit.
    """

    latency_s: float
    local_completion: LocalCompletionContribution
    missing_binding: Literal["blocking_issue_resource"] = "blocking_issue_resource"

    def __post_init__(self) -> None:
        _require_positive("local-only phase latency", self.latency_s)
        if self.latency_s != self.local_completion.latency_s:
            raise ValueError("local-only phase must preserve local completion")
        if self.missing_binding != "blocking_issue_resource":
            raise ValueError("unknown local-only projection blocker")


@dataclass(frozen=True)
class DeferredMemoryPhaseProjection:
    """Contract for a future async memory Phase with finite backpressure.

    A deferred Phase is not a kernel-completion sink by default.  It may affect
    producer progress only through the declared finite buffer.
    """

    producer_phase_id: str
    phase_id: str
    actor_id: str
    resource_services: tuple[ResourceServiceContribution, ...]
    finite_buffer_id: str
    buffer_capacity_tokens: int
    backpressure_target_phase_id: str
    connects_kernel_completion_sink: bool = False
    completion_proof_id: str | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("producer phase ID", self.producer_phase_id),
            ("deferred phase ID", self.phase_id),
            ("deferred actor ID", self.actor_id),
            ("finite buffer ID", self.finite_buffer_id),
            ("backpressure target phase ID", self.backpressure_target_phase_id),
        ):
            _require_id(label, value)
        if self.phase_id == self.producer_phase_id:
            raise ValueError("deferred service must use an independent phase")
        if not self.resource_services or any(
            item.completion_relation != "deferred" for item in self.resource_services
        ):
            raise ValueError("a deferred phase requires only deferred services")
        names = tuple(item.resource for item in self.resource_services)
        if len(names) != len(set(names)):
            raise ValueError("deferred resource services must be unique")
        if (
            type(self.buffer_capacity_tokens) is not int
            or self.buffer_capacity_tokens <= 0
        ):
            raise ValueError("deferred finite-buffer capacity must be positive")
        if self.backpressure_target_phase_id != self.producer_phase_id:
            raise ValueError("deferred backpressure must target its producer phase")
        if self.connects_kernel_completion_sink and self.completion_proof_id is None:
            raise ValueError(
                "deferred memory phase cannot join kernel completion without proof"
            )
        if (
            not self.connects_kernel_completion_sink
            and self.completion_proof_id is not None
        ):
            raise ValueError("non-sink deferred phase cannot carry completion proof")
        if self.completion_proof_id is not None:
            _require_id("deferred completion proof ID", self.completion_proof_id)


@dataclass(frozen=True)
class KernelCompletionSinkProjection:
    """Explicit phase membership of the modeled kernel-completion endpoint."""

    sink_id: str
    phase_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("kernel completion sink ID", self.sink_id)
        _require_ids("kernel completion phase IDs", self.phase_ids)
        _require_ids("kernel completion evidence IDs", self.evidence_ids)

    def validate_deferred_phase(
        self, projection: DeferredMemoryPhaseProjection
    ) -> None:
        included = projection.phase_id in self.phase_ids
        if included != projection.connects_kernel_completion_sink:
            raise ValueError(
                "deferred phase completion flag disagrees with kernel sink membership"
            )
        if included and projection.completion_proof_id not in self.evidence_ids:
            raise ValueError("deferred completion proof is absent from sink evidence")


def project_blocking_transfer_cost(
    contribution: TransferCostContribution,
) -> tuple[
    BlockingPhaseCostProjection | LocalCompletionOnlyPhaseProjection,
    tuple[ResourceServiceContribution, ...],
]:
    """Split a contribution without silently forcing deferred service to block."""

    blocking = tuple(
        item
        for item in contribution.resource_services
        if item.completion_relation == "blocking"
    )
    deferred = tuple(
        item
        for item in contribution.resource_services
        if item.completion_relation == "deferred"
    )
    if not blocking:
        return (
            LocalCompletionOnlyPhaseProjection(
                contribution.local_completion.latency_s,
                contribution.local_completion,
            ),
            deferred,
        )
    latency = max(
        contribution.local_completion.latency_s,
        *(item.offset_s + item.service_time_s for item in blocking),
    )
    return (
        BlockingPhaseCostProjection(
            latency,
            contribution.local_completion,
            blocking,
        ),
        deferred,
    )


__all__ = [
    "AccessDirection",
    "AccessStreamFact",
    "AccessStreamProjectionSet",
    "BlockingPhaseCostProjection",
    "CompletionRelation",
    "DeferredMemoryPhaseProjection",
    "EvidenceOwner",
    "ExactAccessStreamFact",
    "KernelCompletionSinkProjection",
    "LocalCompletionContribution",
    "LocalCompletionOnlyPhaseProjection",
    "ResolvedExecutionDomainFact",
    "ResourceCompletionBinding",
    "ResourceCostProvenance",
    "ResourceServiceContribution",
    "TransferCostContribution",
    "UnresolvedAccessStreamError",
    "UnresolvedAccessStreamFact",
    "access_stream_calibration_fields",
    "project_blocking_transfer_cost",
]
