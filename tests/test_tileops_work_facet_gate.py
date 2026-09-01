from __future__ import annotations

from tools.summarize_work_facet_gate import (
    _address_facet_records,
    _unmodeled_access_operation_ids,
)
from tools.tileops_scan_pytest_plugin import _semantic_access_audit


def test_gate_reads_address_failure_from_facet_evidence() -> None:
    profile = {
        "work_facet_audit": {
            "status": "complete",
            "operations": [
                {
                    "operation_id": "operation:pointwise",
                    "compute": {"status": "complete"},
                    "access": {
                        "status": "unsupported",
                        "value": {
                            "access_scopes": ["global"],
                            "unproved_access_ids": ["access:0"],
                        },
                        "evidence_ids": ["work.access.evidence.pointwise"],
                        "diagnostic_codes": ["DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE"],
                    },
                }
            ],
        }
    }
    assert _address_facet_records(profile) == [
        {
            "operation_id": "operation:pointwise",
            "access_scopes": ["global"],
            "unproved_access_ids": ["access:0"],
            "evidence_ids": ["work.access.evidence.pointwise"],
        }
    ]
    profile["work_facet_audit"]["operations"][0]["access"]["evidence_ids"] = []
    assert _address_facet_records(profile) == []


def test_atomic_global_access_is_not_classified_as_explicit_copy() -> None:
    audit = _semantic_access_audit(
        {
            "semantic": {
                "buffers": [
                    {
                        "id": "buffer:0",
                        "scope": "global",
                        "dtype": "float32",
                    }
                ],
                "accesses": [
                    {
                        "id": "access:0",
                        "buffer_id": "buffer:0",
                        "access_kind": "atomic",
                    }
                ],
                "operations": [
                    {
                        "id": "operation:atomic",
                        "kind": "atomic",
                        "call_identity": "tl.tileop.atomic_add",
                        "access_ids": ["access:0"],
                    }
                ],
            }
        }
    )
    assert audit["explicit_transfer_operation_ids"] == []
    assert audit["direct_global_nontransfer_operation_ids"] == ["operation:atomic"]
    facet_audit = {
        "operations": [
            {
                "operation_id": "operation:atomic",
                "compute": {"status": "unsupported", "value": None},
                "access": {
                    "status": "complete",
                    "value": {"access_scopes": ["global"]},
                },
            }
        ]
    }
    assert _unmodeled_access_operation_ids(facet_audit, audit) == [
        "operation:atomic"
    ]


def test_access_service_gate_distinguishes_scalar_state_and_direct_smem() -> None:
    audit = {
        "operations": [
            {
                "operation_id": "operation:state",
                "compute": {"value": {"kind": "pointwise"}},
                "access": {"value": {"access_scopes": ["scalar_state"]}},
            },
            {
                "operation_id": "operation:smem",
                "compute": {"value": {"kind": "pointwise"}},
                "access": {"value": {"access_scopes": ["dynamic_shared"]}},
            },
            {
                "operation_id": "operation:mma",
                "compute": {"value": {"kind": "contraction"}},
                "access": {"value": {"access_scopes": ["dynamic_shared"]}},
            },
        ]
    }
    semantic_audit = {
        "operations": [
            {"operation_id": "operation:state", "kind": "elementwise"},
            {"operation_id": "operation:smem", "kind": "elementwise"},
            {"operation_id": "operation:mma", "kind": "contraction"},
        ]
    }
    assert _unmodeled_access_operation_ids(audit, semantic_audit) == [
        "operation:smem"
    ]
