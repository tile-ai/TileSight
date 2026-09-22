"""Known compiler publication guarantees, not observed device instructions.

The registered installation runs ThreadSyncAfterWaitGroupInserter in the shared
ThreadSync pass. Only its direct SeqStmt/Evaluate/Call subset is consumed here.
Unknown builds retain the explicit publication contract.
"""

import json

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.transfer_modeling import (
    WAIT_PUBLICATION_RULE, PARTITION_WAIT_PUBLICATION_RULE, WaitPublicationPolicy,
)
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface


SUPPORTED_TILELANG_INSTALLATIONS = frozenset({
    "642806107c1391b6bf2dad3bce3ea80fb1d2cbec7bcbdf79e9be2f0b2ed1fb71",
})


def compiler_wait_publication(source):
    """Return eligibility; sync must still prove the actual participating domain."""
    semantic = source.bundle.semantic
    selection = getattr(source.bundle, "execution_selection", None)
    if selection is None or selection.semantic_digest != content_digest(semantic):
        return None
    identity = json.loads(selection.compile_identity_json)
    if (identity.get("compiler", {}).get("installed_tilelang_digest")
            not in SUPPORTED_TILELANG_INSTALLATIONS
            or identity.get("target", {}).get("kind") != "cuda"
            or identity.get("pass_configs", {}).get("tl.disable_thread_storage_sync", False) not in (False, 0)):
        return None
    regions = {r.id: r for r in semantic.regions}
    controls = {c.id: c for c in semantic.controls}
    expressions = {e.id: e for e in semantic.expressions}
    eligible = []
    for control in semantic.controls:
        surface = resolve_call_surface(control.control_identity or "")
        if surface is None or surface.synchronization_protocol != "cp_async_wait_group":
            continue
        form = control.source.details.get("direct_sequence_call", {})
        path = control.source.source_ref
        if (form.get("schema") != "evaluate-call-in-sequence/v1"
                or form.get("statement_path") != path
                or form.get("sequence_path") != path.rpartition(".stmt[")[0]
                or not form.get("sequence_path")
                or form.get("call_identity") != control.control_identity):
            continue
        region = regions[control.region_id]
        parent = regions.get(region.parent_id)
        if parent is None or parent.kind != "sequence" or region.id not in parent.child_ids:
            continue
        index = parent.child_ids.index(region.id)
        if index + 1 < len(parent.child_ids):
            following = controls.get(regions[parent.child_ids[index + 1]].control_id)
            next_surface = resolve_call_surface(following.control_identity or "") if following else None
            if (next_surface and next_surface.synchronization_protocol == "storage_sync"
                    and len(following.token_expr_ids) == 1
                    and expressions[following.token_expr_ids[0]].literal == "shared"):
                continue  # Keep the existing explicit publication, without duplication.
        eligible.append(control.id)
    phases = getattr(getattr(source, "graph", None), "phases", ())
    rule = (PARTITION_WAIT_PUBLICATION_RULE if any(p.actor_id != "actor:generic" for p in phases)
            else WAIT_PUBLICATION_RULE)
    return (WaitPublicationPolicy(rule, content_digest(identity), tuple(sorted(eligible)))
            if eligible else None)
