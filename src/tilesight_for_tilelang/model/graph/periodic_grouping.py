"""Loop-owned selector groups; candidates are not synchronization authority."""
from dataclasses import dataclass

from tilesight_for_tilelang.model.graph.partition import (
    _initial_and_step, infer_warp_specialized_partitions,
    partition_thread_coordinates, prove_parameterized_selectors, selector_axis_reference,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex


@dataclass(frozen=True)
class SelectorLoopGroup:
    actor_key: str
    control_id: str
    members: tuple
    initial: int

    @property
    def loop_id(self):
        return self.members[0].periodic_loop_id

    @property
    def evidence_ids(self):
        return tuple(dict.fromkeys(e for p in self.members for e in p.evidence_ids))


@dataclass(frozen=True)
class SelectorGrouping:
    groups: tuple[SelectorLoopGroup, ...]
    rejected: tuple[tuple[str, str], ...]


def assess_selector_groups(semantic):
    """Retain every template, and retain rejected related controls as failures."""
    index = SourceSemanticIndex(semantic)
    proofs = prove_parameterized_selectors(semantic)
    accepted_controls = {p.control_fact_id for p in proofs}
    partitions = infer_warp_specialized_partitions(semantic)
    rejected = set()
    # A failed comparison/state proof in the same candidate template may not
    # disappear while another successful fragment authorizes the entire loop.
    for control in semantic.controls:
        if control.kind != "conditional_branch" or not control.condition_expr_id:
            continue
        ancestors = index.ancestor_ids[control.region_id]
        axes = [a for a in semantic.axes if a.kind in {"serial", "unrolled"}
                and type(a.extent) is int and a.extent > 1
                and any(l.axis_id == a.id and l.region_id in ancestors for l in semantic.loops)
                and selector_axis_reference(index, control.condition_expr_id, a, control.region_id)]
        # Missing/ambiguous candidate identity must fail closed, not erase a
        # failed member. A nested modulo-domain match is only rejection
        # evidence: it never establishes which variable is the candidate.
        modulo_domains = {index.expressions[e.operand_ids[1]].literal
            for eid in index.values.value_dependencies(control.condition_expr_id)
            for e in (index.expressions[eid],)
            if e.opcode.lower().removeprefix("tirx.").removeprefix("tir.") in {"mod", "floormod", "%"}
            and len(e.operand_ids) == 2}
        suspected = any(a.kind in {"serial", "unrolled"} and a.extent in modulo_domains
            and any(l.axis_id == a.id and l.region_id in ancestors for l in semantic.loops)
            for a in semantic.axes)
        if not axes and not suspected:
            continue
        dependencies = index.expression_dependencies(control.condition_expr_id)
        for carry in semantic.carries:
            loop = index.loops[carry.loop_id]
            if (loop.region_id in ancestors and set(carry.target_read_access_ids).intersection(
                    dependencies.access_ids) and control.id not in accepted_controls):
                rejected.add((loop.id, f"selector_fragment_unproved:{control.id}"))
    grouped = {}
    for proof in proofs:
        owners = [p for p in partitions if p.region_id in index.ancestor_ids[proof.periodic_region_id]]
        if len(owners) != 1:
            rejected.add((proof.periodic_loop_id, "selector_actor_ownership_unproved"))
            continue
        owner = owners[0]
        grouped.setdefault((owner.actor_key, proof.periodic_loop_id), []).append((owner, proof))
    result = []
    for (actor, loop_id), rows in sorted(grouped.items()):
        members = tuple(sorted((p for _, p in rows), key=lambda p: index.preorder[
            index.controls[p.control_fact_id].region_id]))
        keys = {(p.periodic_region_id, p.periodic_iterations, p.stages,
                 p.candidate_axis_id, p.candidate_domain_start, p.candidate_domain_extent,
                 p.state_carry_id, tuple(c.selected_iteration_count for c in p.candidate_counts))
                for p in members}
        operations = [o for p in members for o in p.source_template_operation_ids]
        if len(keys) != 1 or len(operations) != len(set(operations)):
            rejected.add((loop_id, "selector_group_conflict"))
        if any(lid == loop_id for lid, _ in rejected):
            continue
        carry = next(c for c in semantic.carries if c.id == members[0].state_carry_id)
        recurrence = _initial_and_step(semantic, index.expressions, carry)
        if recurrence is None:
            rejected.add((loop_id, "selector_state_recurrence_unproved"))
            continue
        result.append(SelectorLoopGroup(actor, rows[0][0].control_fact_id, members, recurrence[0]))
    return SelectorGrouping(tuple(sorted(result, key=lambda g: index.preorder[
        g.members[0].periodic_region_id])), tuple(sorted(rejected)))


def joint_selector_candidates(semantic, assessment):
    """Only the existing one-control two-actor, one-real-loop-per-actor form."""
    index = SourceSemanticIndex(semantic)
    partitions = infer_warp_specialized_partitions(semantic)
    by_control = {}
    for group in assessment.groups:
        by_control.setdefault(group.control_id, []).append(group)
    pairs = []
    for control_id, groups in sorted(by_control.items()):
        parts = [p for p in partitions if p.control_fact_id == control_id]
        if len(parts) != 2 or len(groups) != 2 or len({g.actor_key for g in groups}) != 2:
            continue
        domains = [partition_thread_coordinates(semantic, p, index=index) for p in parts]
        canonical = index.regions[semantic.root_region_id].source.extractor_version != "1"
        if canonical and any(d is None for d in domains):
            continue
        if any(d is not None and not d[1] for d in domains):
            continue
        if all(d is not None for d in domains) and set(domains[0][1]) & set(domains[1][1]):
            continue
        if {p.role for p in parts} != {"producer", "consumer"}:
            continue
        if len({(g.members[0].periodic_iterations, g.members[0].stages, g.initial)
                for g in groups}) != 1:
            continue
        scope = index.controls[control_id].region_id
        allowed = {g.loop_id for g in groups} | {g.members[0].candidate_axis_id for g in groups}
        if any(l.region_id in index.regions and scope in index.ancestor_ids[l.region_id]
               and index.axes[l.axis_id].kind in {"serial", "unrolled"}
               and l.id not in allowed and l.axis_id not in allowed for l in semantic.loops if l.axis_id):
            continue
        # A common slot family is necessary, never sufficient authorization.
        families = [{b for p in g.members for b in p.slot_family_buffer_ids} for g in groups]
        if not families[0].intersection(families[1]):
            continue
        pairs.append(tuple(groups))
    return tuple(pairs)
