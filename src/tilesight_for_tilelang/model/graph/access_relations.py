"""Direct access uses and conservative, same-CTA rectangular relations.

These queries consume semantic identities, not names or compiled artifacts.
An access use is not an additional execution of the access. In particular,
following a definition reference must not move the original load to its user.
"""

from __future__ import annotations

from dataclasses import dataclass

from tilesight_for_tilelang.model.queries.values import SemanticValueIndex
from tilesight_for_tilelang.model.values.resolver import external_scalar_id


@dataclass(frozen=True)
class AccessUse:
    access_id: str
    owner_fact_id: str
    region_id: str
    role: str
    evidence_ids: tuple[str, ...]


class AccessUseIndex:
    """Recover direct operation/control/header uses, including bound loops."""

    def __init__(self, semantic):
        self.semantic = semantic
        self._uses = {a.id: [] for a in semantic.accesses}
        expressions = {e.id: e for e in semantic.expressions}
        axes = {a.id: a for a in semantic.axes}
        accesses = {a.id: a for a in semantic.accesses}

        def direct_loads(roots):
            seen, pending, found = set(), list(roots), set()
            while pending:
                eid = pending.pop()
                if eid in seen:
                    continue
                seen.add(eid)
                expr = expressions.get(eid)
                if expr is None or expr.definition_id is not None:
                    continue
                if expr.access_leaf_id:
                    found.add(expr.access_leaf_id)
                    access = accesses[expr.access_leaf_id]
                    pending.extend(access.index_root_ids)
                    if access.predicate_expr_id:
                        pending.append(access.predicate_expr_id)
                pending.extend(expr.operand_ids)
            return found

        def add(aid, owner, role):
            if aid in self._uses:
                use = AccessUse(aid, owner.id, owner.region_id, role, (aid, owner.id))
                if use not in self._uses[aid]:
                    self._uses[aid].append(use)

        for op in semantic.operations:
            for aid in op.access_ids:
                add(aid, op, "operation_operand")
        explicit = {aid for aid, uses in self._uses.items() if uses}
        for op in semantic.operations:
            for aid in op.access_ids:
                access = accesses[aid]
                for role, roots in (
                    ("operation_address", access.index_root_ids),
                    ("operation_predicate", (access.predicate_expr_id,) if access.predicate_expr_id else ()),
                ):
                    for nested in direct_loads(roots) - explicit:
                        add(nested, op, role)
        # Only unowned loads can have a direct control/header execution owner.
        # Operations already retain all uses of a shared operation-owned access.
        unowned = {aid for aid, uses in self._uses.items() if not uses}
        owners = []
        for control in semantic.controls:
            roots = tuple(
                x for x in (control.condition_expr_id, *control.token_expr_ids) if x
            )
            owners.append((control, "control_operand", direct_loads(roots)))
        for loop in semantic.loops:
            axis = axes.get(loop.axis_id)
            roots = tuple(
                x
                for x in (
                    loop.trip_count_expr_id,
                    None
                    if axis is None
                    else axis.source.details.get("axis_min_expr_id"),
                )
                if x
            )
            owners.append((loop, "loop_bound", direct_loads(roots)))
        for access in semantic.accesses:
            if access.id not in unowned:
                continue
            for owner, role, loads in owners:
                # The extractor emits For minimum/extent loads at the For's
                # exact occurrence. This remains true after count binding.
                if access.id in loads or set(access.occurrence_ids).intersection(
                    owner.occurrence_ids
                ):
                    add(access.id, owner, role)
        self._uses = {aid: tuple(uses) for aid, uses in self._uses.items()}

    def uses(self, access_id):
        return self._uses.get(access_id, ())

    def regions(self, access_id):
        return tuple(dict.fromkeys(u.region_id for u in self.uses(access_id)))

    def owner_ids(self, access_id):
        """Roles describe uses; they do not create additional execution owners."""
        return tuple(dict.fromkeys(u.owner_fact_id for u in self.uses(access_id)))

    def uniquely_owned_access_ids(self, owner_id):
        return tuple(aid for aid in self._uses if self.owner_ids(aid) == (owner_id,))

    def loop_bound_axis_ids(self, access_id):
        ids = {u.owner_fact_id for u in self.uses(access_id) if u.role == "loop_bound"}
        return tuple(
            l.axis_id for l in self.semantic.loops if l.id in ids and l.axis_id
        )


@dataclass(frozen=True)
class AccessRelation:
    left_access_id: str
    right_access_id: str
    relation: str
    left_covers_right: bool
    reason: str
    evidence_ids: tuple[str, ...]
    comparison_scope: str = "same_cta_unaligned_iterations"


class AccessRelationIndex:
    """Prove only invariant-base rectangles; unknown means retain dependence.

    Block coordinates and explicit inputs are shared within one CTA. Thread and
    temporal coordinates are NOT common symbols, even when their fact IDs match.
    Bounded private-instance and integer-residue proofs may follow a unique
    dominating scalar store; they never execute mutable workload values.
    """

    def __init__(self, semantic, uses=None):
        self.semantic = semantic
        self.uses = uses or AccessUseIndex(semantic)
        self.values = SemanticValueIndex(semantic)
        self.axes = {a.id: a for a in semantic.axes}
        self.accesses = {a.id: a for a in semantic.accesses}
        self._forms = {}
        self._relations = {}
        from tilesight_for_tilelang.model.graph.dependency_proofs import SourceAccessProofs
        self.proofs = SourceAccessProofs(semantic, self.uses)

    def _form(self, eid, region, stack=frozenset()):
        key = (eid, region)
        if key in stack:
            return None
        if key in self._forms:
            return self._forms[key]
        expr = self.values.expressions.get(eid)
        if expr is None:
            return None
        stack = stack | {key}
        if type(expr.literal) is int:
            result = ({}, expr.literal)
        elif expr.definition_id is not None:
            definition = self.values.definition(expr.definition_id)
            result = self._form(definition.value_expr_id, definition.region_id, stack)
        else:
            opcode = expr.opcode.removeprefix("tirx.").removeprefix("tir.")
            details = expr.source.details
            axis = self.axes.get(details.get("bound_axis_fact_id"))
            external = external_scalar_id(details)
            if (
                opcode.startswith("var:")
                and axis is not None
                and (axis.binding_tag or "").startswith("blockIdx")
            ):
                result = ({("axis", axis.id): 1}, 0)
            elif opcode.startswith("var:") and external is not None:
                result = ({("input", *external): 1}, 0)
            elif opcode in {"add", "sub", "mul"} and len(expr.operand_ids) == 2:
                left, right = (self._form(x, region, stack) for x in expr.operand_ids)
                result = None
                if left is not None and right is not None:
                    if opcode == "mul":
                        if not left[0] or not right[0]:
                            scalar, form = (
                                (left[1], right) if not left[0] else (right[1], left)
                            )
                            result = (
                                {
                                    k: v * scalar
                                    for k, v in form[0].items()
                                    if v * scalar
                                },
                                form[1] * scalar,
                            )
                    else:
                        sign = -1 if opcode == "sub" else 1
                        terms = dict(left[0])
                        for k, v in right[0].items():
                            terms[k] = terms.get(k, 0) + sign * v
                        result = (
                            {k: v for k, v in terms.items() if v},
                            left[1] + sign * right[1],
                        )
            else:
                result = None
        self._forms[key] = result
        return result

    def compare(self, left_id, right_id):
        key = left_id, right_id
        if key in self._relations:
            return self._relations[key]
        result = self._compare(left_id, right_id)
        self._relations[key] = result
        return result

    def _compare(self, left_id, right_id):
        left, right = self.accesses[left_id], self.accesses[right_id]
        evidence = (left_id, right_id, *left.index_root_ids, *right.index_root_ids)

        def result(relation, covers, reason):
            return AccessRelation(left_id, right_id, relation, covers, reason, evidence)

        if left.buffer_id != right.buffer_id:
            return result("disjoint", False, "distinct_storage_identity")
        if any(
            type(n) is int and n == 0 for n in (*left.region_shape, *right.region_shape)
        ):
            return result("disjoint", False, "empty_region")
        lregions, rregions = self.uses.regions(left_id), self.uses.regions(right_id)
        if len(lregions) != 1 or len(rregions) != 1:
            return result("unknown", False, "nonunique_access_use")
        exclusion = self.proofs.private_exclusion(left, right, lregions[0], rregions[0])
        if exclusion:
            return AccessRelation(left_id, right_id, "disjoint", False,
                                  "private_invariant_opposite_branches",
                                  tuple(dict.fromkeys((*evidence, *exclusion))),
                                  "private_thread_instances_unaligned_iterations")
        if not (
            len(left.index_root_ids)
            == len(right.index_root_ids)
            == len(left.region_shape)
            == len(right.region_shape)
        ):
            return result("unknown", False, "incomplete_rectangle")
        modular = self.proofs.modular_disjoint(left, right, lregions[0], rregions[0])
        if modular:
            return AccessRelation(left_id, right_id, "disjoint", False,
                                  "integer_residue_rectangles",
                                  tuple(dict.fromkeys((*evidence, *modular))))
        all_known, covers = True, True
        for li, ri, ln, rn in zip(
            left.index_root_ids,
            right.index_root_ids,
            left.region_shape,
            right.region_shape,
        ):
            lform, rform = self._form(li, lregions[0]), self._form(ri, rregions[0])
            if (
                type(ln) is not int
                or type(rn) is not int
                or ln < 0
                or rn < 0
                or lform is None
                or rform is None
                or lform[0] != rform[0]
            ):
                all_known = covers = False
                continue
            lstart, rstart = lform[1], rform[1]
            if lstart + ln <= rstart or rstart + rn <= lstart:
                return result("disjoint", False, "invariant_base_rectangles")
            covers = covers and lstart <= rstart and lstart + ln >= rstart + rn
        return result(
            "may_overlap" if all_known else "unknown",
            covers,
            "invariant_base_rectangles"
            if all_known
            else "unaligned_or_unknown_coordinates",
        )
