"""Compiler publication requires both original statement form and bound identity."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.transfer_modeling import (
    COMPILER_PUBLICATION_PROTOCOL, WAIT_PUBLICATION_RULE,
    TransferModelingPlan, TransferModelingSelection, WaitPublicationPolicy,
)
from tilesight_for_tilelang.model.semantics.catalog.wait_publication import (
    SUPPORTED_TILELANG_INSTALLATIONS, compiler_wait_publication,
)


def identity(**changes):
    return {"compiler": {"installed_tilelang_digest": next(iter(SUPPORTED_TILELANG_INSTALLATIONS))},
            "target": {"kind": "cuda"}, "pass_configs": {}, **changes}


def policy_source():
    path = "body.stmt[0]"
    call = "tirx.ptx_wait_group"
    control = NS(id="wait", region_id="wait_r", control_identity=call,
                 source=NS(source_ref=path, details={"direct_sequence_call": {
                     "schema": "evaluate-call-in-sequence/v1", "statement_path": path,
                     "sequence_path": "body", "call_identity": call}}))
    # Dataclasses rather than arbitrary objects are required by content_digest.
    from dataclasses import make_dataclass
    Semantic = make_dataclass("Semantic", ["regions", "controls", "expressions"])
    Fact = make_dataclass("Fact", ["id", "region_id", "control_identity", "source", "token_expr_ids"])
    Source = make_dataclass("Source", ["source_ref", "details"])
    Region = make_dataclass("Region", ["id", "parent_id", "kind", "child_ids", "control_id"])
    semantic = Semantic((Region("root", None, "sequence", ("wait_r",), None),
                         Region("wait_r", "root", "operation", (), "wait")),
                        (Fact(control.id, control.region_id, call,
                              Source(path, control.source.details), ()),), ())
    selection = NS(semantic_digest=content_digest(semantic), compile_identity_json=json.dumps(identity()))
    return NS(bundle=NS(semantic=semantic, execution_selection=selection))


def test_registered_policy_is_eligibility_not_claim_of_execution():
    source = policy_source()
    policy = compiler_wait_publication(source)
    assert policy.eligible_control_ids == ("wait",)
    assert policy.rule_id == WAIT_PUBLICATION_RULE
    assert policy.compile_identity_digest == content_digest(identity())


@pytest.mark.parametrize("change", ["missing", "unknown", "disabled", "stale", "target", "form", "call", "parent"])
def test_policy_rejects_missing_or_inconsistent_provenance(change):
    source = policy_source()
    selection = source.bundle.execution_selection
    if change == "missing":
        source.bundle.execution_selection = None
    elif change == "stale":
        selection.semantic_digest = "0" * 64
    elif change in {"unknown", "disabled", "target"}:
        overrides = {"unknown": {"compiler": {"installed_tilelang_digest": "0" * 64}},
                     "disabled": {"pass_configs": {"tl.disable_thread_storage_sync": True}},
                     "target": {"target": {"kind": "llvm"}}}[change]
        selection.compile_identity_json = json.dumps(identity(**overrides))
    else:
        form = source.bundle.semantic.controls[0].source.details["direct_sequence_call"]
        if change == "form":
            form.clear()
        else:
            form["call_identity" if change == "call" else "sequence_path"] = "wrong"
        selection.semantic_digest = content_digest(source.bundle.semantic)
    assert compiler_wait_publication(source) is None


def test_v1_payload_and_digest_remain_exactly_the_old_format():
    selected = TransferModelingSelection("copy", ("read", "write"), "selected", "cp_async",
                                        "explicit_commit_wait_cta_publish", False, None, None, ("copy",))
    old = {"semantic_digest": "a" * 64, "bound_schedule_digest": "b" * 64,
           "selections": (asdict(selected),), "binding_context_digest": "c" * 64,
           "schema_version": "source-transfer-modeling/v1"}
    payload = {**old, "digest": content_digest(old), "assumptions": (
        "Copy transport and completion use middle-IR intent together; no reliable per-operation device evidence was adopted.",
        "Modeled completion still requires explicit wait/publication and complete access-version proof; elected coordinates are abstract representatives, not observed lanes.")}
    plan = TransferModelingPlan.from_payload(json.loads(json.dumps(payload)))
    assert plan.payload() == payload
    assert plan.wait_publication_policy is None
    policy = WaitPublicationPolicy(WAIT_PUBLICATION_RULE, "d" * 64, ("wait",))
    upgraded = replace(plan, schema_version="source-transfer-modeling/v2", wait_publication_policy=policy,
                       selections=(replace(selected, completion_protocol=COMPILER_PUBLICATION_PROTOCOL),))
    assert TransferModelingPlan.from_payload(json.loads(json.dumps(upgraded.payload()))) == upgraded
    assert "may use" in upgraded.assumptions[1]
    with pytest.raises(ValueError, match="policy mismatch"):
        replace(upgraded, schema_version="source-transfer-modeling/v1")
    with pytest.raises(ValueError, match="policy mismatch"):
        replace(plan, selections=upgraded.selections)


@pytest.mark.parametrize("statement_type,parent_type,same,accepted", [
    ("Evaluate", "SeqStmt", True, True), ("Bind", "SeqStmt", True, False),
    ("Evaluate", "SeqStmt", False, False), ("Evaluate", "AttrStmt", True, False),
])
def test_extractor_uses_original_objects_not_normalized_region(statement_type, parent_type, same, accepted):
    from tilesight_for_tilelang.model.semantics.extract import _SemanticExtractor
    from tests.test_sibling_thread_partitions import sibling_fixture
    value = type("Call", (), {})()
    statement = type(statement_type, (), {})()
    statement.value = NS(same_as=lambda other: same and other is value)
    source = sibling_fixture().buffers[0].source
    extractor = NS(_source=lambda _: source,
                   occurrence_nodes={"o": statement}, occurrence_paths={"o": "body.stmt[0]"},
                   occurrence_index=NS(statements={"body": type(parent_type, (), {})()}))
    result = _SemanticExtractor._control_source(extractor, "o", value, "tirx.ptx_wait_group")
    assert ("direct_sequence_call" in result.details) is accepted


def bind_compiler(source, **changes):
    from tilesight_for_tilelang.contracts.schema.execution import KernelExecutionSelection
    semantic = source.bundle.semantic
    selection = KernelExecutionSelection(
        "kernel-execution-selection/v1", semantic.kernel_id, semantic.launch.id, "body",
        "not_applied", "TEST_POLICY", "contract fixture, no device association", "null",
        json.dumps(identity(**changes)), tuple((key, "0" * 64) for key in
            ("source", "middle", "normalized", "host", "device")), "0" * 64, content_digest(semantic))
    return replace(source, bundle=replace(source.bundle, execution_selection=selection))


@pytest.mark.parametrize("options,complete,adopted", [
    ({"barrier": False}, True, True),
    ({"barrier": False, "separate_groups": True, "wait": 1}, True, True),
    ({"barrier": False, "wait": 1}, False, False),
    ({"barrier": False, "commit": False}, False, False),
])
def test_real_tir_wait_publication_preserves_pending_groups(options, complete, adopted):
    from tests.test_managed_copy_groups import managed_source
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.model.graph.transfer_requests import resolve_transfer_modeling
    from tilesight_for_tilelang.contracts.source.synchronization import SourceSynchronizationPlan
    source = bind_compiler(managed_source(**options))
    plan = resolve_transfer_modeling(source)
    assert plan.wait_publication_policy is not None
    sync = build_source_synchronization_plan(source)
    assert (sync.synchronization_status == "complete") is complete, sync.unresolved
    used = [a for a in sync.actions if any(e.startswith("compiler-publication-rule:") for e in a.evidence_ids)]
    assert bool(used) is adopted
    assert sync.transfer_modeling == plan
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(sync.payload()))) == sync
    assert all(a.kind == "cp_async_wait_group" for a in used)


def test_real_tir_unknown_or_disabled_compiler_does_not_publish():
    from tests.test_managed_copy_groups import managed_source
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    source = managed_source(barrier=False)
    for changes in ({"compiler": {"installed_tilelang_digest": "0" * 64}},
                    {"pass_configs": {"tl.disable_thread_storage_sync": True}}):
        sync = build_source_synchronization_plan(bind_compiler(source, **changes))
        assert sync.synchronization_status == "incomplete"
        assert sync.transfer_modeling.wait_publication_policy is None
