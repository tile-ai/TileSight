"""Bounded source proofs; never execute the workload's mutable value solver."""

import re
from math import gcd

from tilesight_for_tilelang.contracts.relations import semantic_region_precedes
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.queries.values import PURE_VALUE_EFFECTS
from tilesight_for_tilelang.model.values.resolver import external_scalar_id


class SourceAccessProofs:
    def __init__(self, semantic, uses):
        self.semantic, self.uses = semantic, uses
        self.index = SourceSemanticIndex(semantic)
        self.buffers = {b.id: b for b in semantic.buffers}

    def _private(self, buffer_id):
        buffer = self.buffers[buffer_id]
        return (
            buffer.scope == "local"
            and buffer.source.details.get("allocation_origin") == "local_allocation"
        )

    def _private_for_exclusion(self, buffer_id):
        """Prove storage is thread-private; do not expand reaching-store scope.

        ``scalar_state`` is the normalized TileLang ``local.var`` scope. Its
        opposing branch arms operate on separate thread instances, provided
        that the allocation has no other storage view with unknown semantics.
        """
        if self._private(buffer_id):
            return True
        buffer = self.buffers[buffer_id]
        identity = buffer.source.details.get("storage_identity")
        return (
            buffer.scope == "scalar_state"
            and buffer.source.details.get("allocation_origin") == "local_allocation"
            and isinstance(identity, str)
            and bool(identity.strip())
            and not any(
                other.id != buffer.id
                and other.source.details.get("storage_identity") == identity
                for other in self.buffers.values()
            )
        )

    def _invariant(self, eid, stack=frozenset()):
        if eid in stack:
            return False
        expr = self.index.expressions.get(eid)
        if expr is None or expr.access_leaf_id or expr.expression_class == "unknown":
            return False
        call = self.index.result_calls.get(eid)
        if call is not None and (
            call.resolution != "exact" or set(call.effect_set) - PURE_VALUE_EFFECTS
        ):
            return False
        stack = stack | {eid}
        if expr.definition_id:
            definition = self.index.values.definition(expr.definition_id)
            return self._invariant(definition.value_expr_id, stack)
        if expr.literal is not None:
            return True
        opcode = expr.opcode.removeprefix("tirx.").removeprefix("tir.")
        if opcode.startswith("var:"):
            axis = self.index.axes.get(expr.source.details.get("bound_axis_fact_id"))
            if axis is None:
                return "parameter_index" in expr.source.details
            if (axis.binding_tag or "").startswith(("threadIdx.", "blockIdx.")):
                return True
            # Extent one alone is insufficient: its minimum may vary with k.
            return axis.extent == 1 and type(axis.source.details.get("axis_min")) is int
        if opcode not in {
            "add",
            "sub",
            "mul",
            "floordiv",
            "floormod",
            "div",
            "mod",
            "lt",
            "le",
            "gt",
            "ge",
            "eq",
            "ne",
            "and",
            "or",
            "not",
            "bitwise_and",
            "bitwise_or",
            "bitwise_xor",
            "shift_left",
            "shift_right",
            "cast",
            "min",
            "max",
        }:
            return False
        return bool(expr.operand_ids) and all(
            self._invariant(x, stack) for x in expr.operand_ids
        )

    def private_exclusion(self, left, right, lregion, rregion):
        if left.buffer_id != right.buffer_id or not self._private_for_exclusion(left.buffer_id):
            return ()
        rbranches = {
            cid: (eid, arm)
            for cid, eid, arm in self.index.branch_controls_by_region[rregion]
        }
        for cid, eid, arm in self.index.branch_controls_by_region[lregion]:
            other = rbranches.get(cid)
            if other is not None and other == (eid, not arm) and self._invariant(eid):
                return (cid, eid, left.buffer_id)
        return ()

    def _precedes(self, left, right):
        return semantic_region_precedes(self.semantic.regions, left, right)

    def _contexts(self, region):
        return {
            rid
            for rid in self.index.ancestor_ids[region]
            if self.index.regions[rid].kind
            in {"loop", "pipelined_loop", "persistent_loop"}
        }

    def _same_element(self, left, right):
        if len(left.index_root_ids) != len(right.index_root_ids):
            return False
        # Only fixed scalar elements are admitted; axis IDs are not executions.
        values = self.index.expressions
        return all(
            type(values[a].literal) is int and values[a].literal == values[b].literal
            for a, b in zip(left.index_root_ids, right.index_root_ids)
        )

    def _effects_are_described(self):
        """Exact call names alone do not specify their memory write sets."""
        if any(a.access_kind == "unknown" for a in self.semantic.accesses):
            return False
        for call in self.semantic.calls:
            if call.resolution != "exact" or "opaque" in call.effect_set:
                return False
            if not set(call.effect_set).intersection({"memory_write", "atomic"}):
                continue
            owners = [
                op
                for op in self.semantic.operations
                if op.call_occurrence_id == call.id
            ]
            if len(owners) != 1:
                return False
            writes = [
                self.index.accesses[aid]
                for aid in owners[0].access_ids
                if self.index.accesses[aid].access_kind
                in {"write", "read_write", "atomic"}
            ]
            if not writes or any(a.id not in call.argument_fact_ids for a in writes):
                return False
            if "atomic" in call.effect_set and not any(
                a.access_kind == "atomic" for a in writes
            ):
                return False
        return True

    def _guard_coverage(self, store_region, load_region, *, budget=1024):
        """Prove load guards cover store guards, preserving both occurrences.

        The existing identical-control path is unchanged. New matches require
        call-free, typed, immutable scalar DAGs. Query-local integer tokens
        intern structure without expanding shared subgraphs into trees; every
        expression and branch consumes budget before inspection.
        """
        store_guards = self.index.branch_controls_by_region[store_region]
        load_guards = self.index.branch_controls_by_region[load_region]
        exact = set(load_guards)
        unmatched = [guard for guard in store_guards if guard not in exact]
        if not unmatched:
            return ()
        if len(store_guards) + len(load_guards) > budget:
            return None
        remaining = budget - len(store_guards) - len(load_guards)

        arities = {
            **{op: 2 for op in (
                "add", "sub", "mul", "div", "mod", "floordiv", "floormod",
                "min", "max", "lt", "le", "gt", "ge", "eq", "ne", "and", "or",
            )},
            "not": 1, "cast": 1,
        }
        tokens, nodes = {}, {}
        definitions = self.index.values.definitions

        def signature(root):
            nonlocal remaining
            active = set()
            pending = [(root, False)]
            while pending:
                eid, finish = pending.pop()
                if eid in nodes:
                    continue
                expr = self.index.expressions.get(eid)
                if not finish:
                    if eid in active or remaining <= 0:
                        return None
                    remaining -= 1
                    if (
                        expr is None
                        or re.fullmatch(r"(?:bool|u?int(?:8|16|32|64))", expr.dtype) is None
                        or expr.access_leaf_id is not None
                        or expr.expression_class == "unknown"
                        or eid in self.index.result_calls
                    ):
                        return None
                    anchors = ()
                    if expr.definition_id is not None:
                        definition = definitions.get(expr.definition_id)
                        value = (None if definition is None else
                                 self.index.expressions.get(definition.value_expr_id))
                        if value is None or value.dtype != expr.dtype:
                            return None
                        children = (definition.value_expr_id,)
                        local = ("definition",)
                        anchors = (definition.id,)
                    elif expr.literal is not None:
                        if type(expr.literal) not in {int, bool} or expr.operand_ids:
                            return None
                        children = ()
                        local = ("literal", expr.dtype, type(expr.literal).__name__, expr.literal)
                    elif expr.opcode.startswith("var:"):
                        if expr.operand_ids:
                            return None
                        children = ()
                        axis_id = expr.source.details.get("bound_axis_fact_id")
                        if axis_id is not None:
                            axis = self.index.axes.get(axis_id)
                            if axis is None or not (
                                axis.kind == "block_binding"
                                and (axis.binding_tag or "").startswith("blockIdx.")
                                or axis.kind == "thread_binding"
                                and (axis.binding_tag or "").startswith("threadIdx.")
                            ):
                                return None
                            local = ("axis", expr.dtype, axis.id)
                            anchors = (axis.id,)
                        else:
                            external = external_scalar_id(expr.source.details)
                            if external is None:
                                return None
                            local = ("input", expr.dtype, external)
                    else:
                        if arities.get(expr.opcode) != len(expr.operand_ids):
                            return None
                        children = expr.operand_ids
                        local = ("operation", expr.dtype, expr.opcode)
                    active.add(eid)
                    pending.append((eid, (local, children, anchors)))
                    pending.extend((child, False) for child in reversed(children))
                else:
                    local, children, anchors = finish
                    if local == ("definition",):
                        token = nodes[children[0]][0]
                    else:
                        key = (*local, tuple(nodes[child][0] for child in children))
                        token = tokens.setdefault(key, len(tokens))
                    nodes[eid] = (token, children, anchors)
                    active.remove(eid)
            return nodes[root][0]

        def evidence(root):
            seen, result, pending = set(), [], [root]
            while pending:
                eid = pending.pop()
                if eid in seen:
                    continue
                seen.add(eid)
                _, children, anchors = nodes[eid]
                result.extend((eid, *anchors))
                pending.extend(reversed(children))
            return result

        # Build only once, not once per store predicate. Extra load guards need
        # not be supported: they only further restrict where the load executes.
        available = {}
        for cid, eid, arm in load_guards:
            token = signature(eid)
            if token is None:
                continue
            available.setdefault((token, arm), (cid, eid))
        proofs = []
        for cid, eid, arm in unmatched:
            token = signature(eid)
            if token is None or (token, arm) not in available:
                return None
            other_cid, other_eid = available[token, arm]
            proofs.extend((cid, other_cid, *evidence(eid), *evidence(other_eid)))
        return tuple(dict.fromkeys(proofs))

    def _reaching_store(self, load, region):
        if (
            not self._private(load.buffer_id)
            or load.access_kind != "read"
            or load.predicate_expr_id
        ):
            return None
        buffer = self.buffers[load.buffer_id]
        identity = buffer.source.details.get("storage_identity")
        # An alias is not a second private scalar with independent state.
        if identity is None or any(
            b.id != buffer.id and b.source.details.get("storage_identity") == identity
            for b in self.buffers.values()
        ):
            return None
        writers = []
        for access in self.semantic.accesses:
            if access.buffer_id != load.buffer_id or access.access_kind not in {
                "write",
                "read_write",
                "atomic",
            }:
                continue
            regions = self.uses.regions(access.id)
            if len(regions) != 1:
                return None
            where = regions[0]
            if self.private_exclusion(access, load, where, region):
                continue
            writers.append((access, where))
        candidates = [
            (a, r)
            for a, r in writers
            if a.access_kind == "write"
            and a.value_root_id
            and not a.predicate_expr_id
            and self._same_element(a, load)
            and self._precedes(r, region)
            and self._contexts(r) == self._contexts(region)
        ]
        for candidate, where in candidates:
            guard_evidence = self._guard_coverage(where, region)
            if guard_evidence is None:
                continue
            if all(
                a.id == candidate.id
                or self._precedes(r, where)
                or self._precedes(region, r)
                for a, r in writers
            ):
                # Unknown effects must not be treated as transparent stores.
                if not self._effects_are_described():
                    return None
                return candidate, where, guard_evidence
        return None

    def _residue(self, eid, region, stack=frozenset()):
        key = eid, region
        if key in stack:
            return None
        expr = self.index.expressions.get(eid)
        if expr is None:
            return None
        match = re.fullmatch(r"u?int(8|16|32|64)", expr.dtype)
        if match is None:
            return None
        width = 1 << int(match[1])
        stack = stack | {key}
        evidence = (eid,)
        if type(expr.literal) is int:
            return width, expr.literal % width, evidence
        if expr.definition_id:
            definition = self.index.values.definition(expr.definition_id)
            value = self._residue(definition.value_expr_id, definition.region_id, stack)
            return (
                None
                if value is None
                else (
                    min(width, value[0]),
                    value[1] % min(width, value[0]),
                    (*evidence, definition.id, *value[2]),
                )
            )
        if expr.access_leaf_id:
            access = self.index.accesses[expr.access_leaf_id]
            regions = self.uses.regions(access.id)
            reaching = (
                self._reaching_store(access, regions[0]) if len(regions) == 1 else None
            )
            if reaching:
                store, where, guard_evidence = reaching
                value = self._residue(store.value_root_id, where, stack)
                if value is not None:
                    modulus = min(width, value[0])
                    return (
                        modulus,
                        value[1] % modulus,
                        (*evidence, access.id, store.id, *guard_evidence, *value[2]),
                    )
            return 1, 0, evidence
        opcode = expr.opcode.removeprefix("tirx.").removeprefix("tir.")
        if (
            opcode == "address.from_value"
            and expr.expression_class == "reference"
            and len(expr.operand_ids) == 1
        ):
            value = self._residue(expr.operand_ids[0], region, stack)
            if value is None:
                return None
            modulus = min(width, value[0])
            return modulus, value[1] % modulus, (*evidence, *value[2])
        if opcode in {"add", "sub", "mul"} and len(expr.operand_ids) == 2:
            left, right = (self._residue(x, region, stack) for x in expr.operand_ids)
            if left is None or right is None:
                return None
            lm, lr, le = left
            rm, rr, revidence = right
            if opcode == "mul":
                modulus = gcd(width, gcd(lm * rm, gcd(lm * rr, rm * lr)))
                residue = lr * rr
            else:
                modulus = gcd(width, gcd(lm, rm))
                residue = lr + (-rr if opcode == "sub" else rr)
            return modulus, residue % modulus, (*evidence, *le, *revidence)
        # Casts/narrowing and unknown computations are not arithmetic identities.
        if opcode == "cast" or expr.expression_class == "unknown":
            return None
        return 1, 0, evidence

    def modular_disjoint(self, left, right, lregion, rregion):
        if self.buffers[left.buffer_id].scope != "global":
            return ()
        for li, ri, ln, rn in zip(
            left.index_root_ids,
            right.index_root_ids,
            left.region_shape,
            right.region_shape,
        ):
            if type(ln) is not int or type(rn) is not int or min(ln, rn) < 0:
                continue
            lvalue, rvalue = self._residue(li, lregion), self._residue(ri, rregion)
            if lvalue is None or rvalue is None:
                continue
            modulus = gcd(lvalue[0], rvalue[0])
            ls, rs = lvalue[1] % modulus, rvalue[1] % modulus
            if (
                ls + ln <= modulus
                and rs + rn <= modulus
                and (ls + ln <= rs or rs + rn <= ls)
            ):
                return (*lvalue[2], *rvalue[2])
        return ()
