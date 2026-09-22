"""Source-intent transfer selections, never evidence of compiled instructions."""
from dataclasses import asdict, dataclass

from tilesight_for_tilelang.contracts import content_digest


WAIT_PUBLICATION_RULE = "tilelang.thread_sync.direct_wait.full_cta.v1"
PARTITION_WAIT_PUBLICATION_RULE = "tilelang.thread_sync.direct_wait.warp_aligned_actor.v1"
COMPILER_PUBLICATION_PROTOCOL = "explicit_commit_wait_compiler_or_cta_publish"


@dataclass(frozen=True)
class WaitPublicationPolicy:
    """Eligible compiler-guaranteed waits; actual adoption belongs to sync actions."""

    rule_id: str
    compile_identity_digest: str
    eligible_control_ids: tuple[str, ...]

    def __post_init__(self):
        if (self.rule_id not in {WAIT_PUBLICATION_RULE, PARTITION_WAIT_PUBLICATION_RULE}
                or type(self.compile_identity_digest) is not str
                or len(self.compile_identity_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.compile_identity_digest)
                or type(self.eligible_control_ids) is not tuple
                or not self.eligible_control_ids
                or any(type(c) is not str or not c for c in self.eligible_control_ids)
                or tuple(sorted(set(self.eligible_control_ids))) != self.eligible_control_ids):
            raise ValueError("invalid compiler wait publication policy")

    @property
    def evidence_ids(self):
        return ("compiler-publication-rule:" + self.rule_id,
                "compile-identity:" + self.compile_identity_digest)


@dataclass(frozen=True)
class TransferModelingSelection:
    operation_id: str
    access_ids: tuple[str, ...]
    status: str
    transport: str
    completion_protocol: str
    bundled_arrival: bool
    leader_scope_threads: int | None
    barrier_identity: str | None
    evidence_ids: tuple[str, ...]
    reason: str | None = None
    basis: str = "middle_ir_assumption"
    device_evidence_status: str = "not_adopted"
    device_evidence_reason: str = "no_reliable_per_op_device_evidence"

    def __post_init__(self):
        if (type(self.operation_id) is not str or not self.operation_id
                or any(type(ids) is not tuple or any(type(i) is not str or not i for i in ids)
                       for ids in (self.access_ids, self.evidence_ids))
                or self.status not in {"selected", "inactive", "unsupported"}
                or self.basis not in {"middle_ir_assumption", "high_level_ir_assumption"} or self.device_evidence_status != "not_adopted"
                or self.device_evidence_reason != "no_reliable_per_op_device_evidence"
                or type(self.bundled_arrival) is not bool):
            raise ValueError("invalid transfer modeling selection")
        expected = ("explicit_commit_wait_cta_publish" if self.transport == "cp_async" else
                    "explicit_mbarrier_wait_with_bundled_elected_arrival" if self.bundled_arrival else "explicit_mbarrier_wait")
        allowed = {expected, COMPILER_PUBLICATION_PROTOCOL} if self.transport == "cp_async" else {expected}
        if (self.transport not in {"cp_async", "tma"} or self.completion_protocol not in allowed
                or (self.transport == "cp_async" and (self.bundled_arrival or self.leader_scope_threads is not None))):
            raise ValueError("transfer transport/completion choice disagrees")
        if (self.status == "selected") != (self.reason is None):
            raise ValueError("transfer selection disposition/reason disagrees")
        if self.leader_scope_threads is not None and (type(self.leader_scope_threads) is not int
                or self.leader_scope_threads <= 0 or self.leader_scope_threads % 32):
            raise ValueError("invalid transfer leader scope")


@dataclass(frozen=True)
class TransferModelingPlan:
    semantic_digest: str
    bound_schedule_digest: str
    selections: tuple[TransferModelingSelection, ...]
    binding_context_digest: str
    schema_version: str = "source-transfer-modeling/v1"
    wait_publication_policy: WaitPublicationPolicy | None = None

    def __post_init__(self):
        if self.schema_version not in {"source-transfer-modeling/v1", "source-transfer-modeling/v2"}:
            raise ValueError("unsupported transfer modeling schema")
        if ((self.schema_version == "source-transfer-modeling/v2")
                != (type(self.wait_publication_policy) is WaitPublicationPolicy)):
            raise ValueError("transfer schema/publication policy mismatch")
        if self.wait_publication_policy is not None and not any(s.transport == "cp_async" for s in self.active):
            raise ValueError("publication policy requires active managed copies")
        for selection in self.selections:
            if selection.transport == "cp_async" and (
                    (selection.completion_protocol == COMPILER_PUBLICATION_PROTOCOL)
                    != (self.wait_publication_policy is not None)):
                raise ValueError("transfer completion/publication policy mismatch")
        if len({s.operation_id for s in self.selections}) != len(self.selections):
            raise ValueError("duplicate transfer modeling operation")
        if self.wait_publication_policy is not None and any(s.basis == "high_level_ir_assumption" for s in self.selections):
            raise ValueError("high-level source cannot claim compiler wait publication")
        if self.selections and any(type(d) is not str or len(d) != 64 or any(c not in "0123456789abcdef" for c in d)
                for d in (self.semantic_digest, self.bound_schedule_digest, self.binding_context_digest)):
            raise ValueError("invalid transfer modeling input digest")

    @property
    def active(self):
        return tuple(s for s in self.selections if s.status != "inactive")

    @property
    def assumptions(self):
        if any(s.basis == "high_level_ir_assumption" for s in self.active):
            return (
                "Copy transport and completion use high-level IR intent together; no per-operation compiled evidence was adopted.",
                "Modeled completion still requires explicit wait/publication and complete access-version proof; elected coordinates are abstract representatives, not observed lanes.",
            )
        if self.active and self.wait_publication_policy is not None and self.wait_publication_policy.rule_id == PARTITION_WAIT_PUBLICATION_RULE:
            return (
                "Copy transport and completion use middle-IR intent together; no reliable per-operation device evidence was adopted.",
                "Eligible waits may use registered compiler publication within their proved participating actor only; action evidence records the domain. Cross-actor visibility still requires explicit dependency proof.",
            )
        return (() if not self.active else (
            "Copy transport and completion use middle-IR intent together; no reliable per-operation device evidence was adopted.",
            ("Eligible full-CTA waits may use the registered compiler publication rule; adopted waits are identified by synchronization action evidence. Complete access-version proof is still required; elected coordinates are abstract representatives, not observed lanes."
             if self.wait_publication_policy is not None else
             "Modeled completion still requires explicit wait/publication and complete access-version proof; elected coordinates are abstract representatives, not observed lanes."),
        ))

    def _data(self):
        data = asdict(self)
        if self.schema_version == "source-transfer-modeling/v1":
            data.pop("wait_publication_policy")
        return data

    def digest(self):
        return content_digest(self._data())

    def payload(self):
        return {**self._data(), "digest": self.digest(), "assumptions": self.assumptions}

    @classmethod
    def from_payload(cls, payload):
        data = dict(payload)
        digest, assumptions = data.pop("digest"), data.pop("assumptions")
        policy = data.get("wait_publication_policy")
        if policy is not None:
            data["wait_publication_policy"] = WaitPublicationPolicy(**{
                **policy, "eligible_control_ids": tuple(policy["eligible_control_ids"])})
        data["selections"] = tuple(TransferModelingSelection(**{
            **s, "access_ids": tuple(s["access_ids"]), "evidence_ids": tuple(s["evidence_ids"])
        }) for s in data["selections"])
        plan = cls(**data)
        if plan.digest() != digest or tuple(assumptions) != plan.assumptions:
            raise ValueError("transfer modeling payload digest/assumptions mismatch")
        return plan
