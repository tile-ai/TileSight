"""Warp value exchange signatures and source-level collective contracts."""

from dataclasses import dataclass

from tilesight_for_tilelang.contracts.semantics.surface import CallSurface


@dataclass(frozen=True)
class ShuffleCallRule:
    operator: str
    mode: str
    selection: str

    @property
    def surface_id(self):
        return "TL.CALL." + self.operator.removeprefix("tl.").upper() + ".V1"

    @property
    def opcode(self):
        return "cuda.shuffle." + self.mode

    def surface(self):
        return CallSurface(
            self.surface_id,
            self.operator,
            None,
            ("pure_arithmetic",),
            semantic_opcode=self.opcode,
            operation_category="arithmetic",
        )

    def accepts(self, result_dtype, argument_dtypes, argument_literals):
        if argument_dtypes is None or argument_literals is None:
            return False
        if len(argument_dtypes) != 4 or len(argument_literals) != 4:
            return False
        mask, _, _, width = argument_literals
        return (
            result_dtype in {"float32", "int32", "uint32"}
            and argument_dtypes[0] == "uint32"
            and argument_dtypes[1] == result_dtype
            and argument_dtypes[2] in {"int32", "uint32"}
            and argument_dtypes[3] in {"int32", "uint32"}
            and type(mask) is int
            and mask == 0xFFFFFFFF
            and type(width) is int
            and width in {1, 2, 4, 8, 16, 32}
        )

    def member(self, call_id, expression_id, operand_ids, mask, width, axis_ids):
        return {
            "schema": "source.warp_shuffle/v1",
            "call_id": call_id,
            "call_identity": self.operator,
            "expression_id": expression_id,
            "mode": self.mode,
            "scope": "warp_subgroup",
            "mask": mask,
            "width": width,
            "operand_expr_ids": tuple(operand_ids),
            "mask_expr_id": operand_ids[0],
            "value_expr_id": operand_ids[1],
            "source_expr_id": operand_ids[2],
            "width_expr_id": operand_ids[3],
            "thread_axis_ids": tuple(axis_ids),
            "lane_selection": self.selection,
            "participation_assumption": (
                "valid source intrinsic: all non-exited lanes named by mask "
                "execute the same invocation with the same mask; selected source participates"
            ),
            "participation_proof": "source_validity_assumption",
        }

    def cost_assumptions(self):
        return (
            ("capacity_contract", "official_generic_scalar_throughput"),
            ("dedicated_operation_calibration", False),
            ("issue_equivalents_per_call", 1),
            ("shuffle_surface_id", self.surface_id),
            ("shuffle_scope", "warp_subgroup"),
            (
                "service_semantics",
                "issue_equivalent_throughput_not_communication_latency",
            ),
        )


SHUFFLE_CALL_RULES = (
    ShuffleCallRule("tl.shfl_sync", "index", "subgroup_base + (srcLane mod width)"),
    ShuffleCallRule(
        "tl.shfl_down_sync", "down", "lane + delta within subgroup, otherwise own lane"
    ),
    ShuffleCallRule(
        "tl.shfl_xor_sync",
        "xor",
        "source intrinsic XOR lane selection with width boundary semantics",
    ),
    ShuffleCallRule(
        "tl.shfl_up_sync", "up", "lane - delta within subgroup, otherwise own lane"
    ),
)
_BY_CALL = {rule.operator: rule for rule in SHUFFLE_CALL_RULES}
_BY_OPCODE = {rule.opcode: rule for rule in SHUFFLE_CALL_RULES}


def shuffle_call_rule(operator):
    return _BY_CALL.get(operator)


def shuffle_opcode_rule(opcode):
    return _BY_OPCODE.get(opcode)
