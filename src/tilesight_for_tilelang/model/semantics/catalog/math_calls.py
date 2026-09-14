"""Exact scalar math signatures and workload categories, not instruction costs."""

from dataclasses import dataclass

from tilesight_for_tilelang.contracts.semantics.surface import CallSurface


@dataclass(frozen=True)
class MathCallRule:
    """One source of truth for a supported call and its scalar-work meaning."""

    surface_id: str
    operator: str
    callee: str | None
    arity: int
    dtypes: tuple[str, ...]
    opcode: str
    category: str
    semantics: str

    def accepts(self, result_dtype: str, argument_dtypes: tuple[str, ...]) -> bool:
        # Extern callee is represented separately, not as a scalar operand.
        return (
            result_dtype in self.dtypes
            and argument_dtypes == (result_dtype,) * self.arity
        )

    def surface(self) -> CallSurface:
        effect = {"sfu": "sfu", "conversion": "conversion"}.get(
            self.category, "pure_arithmetic"
        )
        return CallSurface(
            self.surface_id, self.operator, self.callee, (effect,),
            semantic_opcode=self.opcode, operation_category=self.category,
        )

    def cost_assumptions(self) -> tuple[tuple[str, object], ...]:
        return (
            ("capacity_contract", "official_generic_scalar_throughput"),
            ("dedicated_operation_calibration", False),
            ("issue_equivalents_per_call", 1),
            ("math_surface_id", self.surface_id),
            ("math_semantics", self.semantics),
        )


_F32 = ("float32",)
_FLOAT = ("float16", "bfloat16", "float32")
MATH_CALL_RULES = (
    MathCallRule("TIRX.EXTERN.FDIVIDEF.V1", "tirx.call_extern", "__fdividef", 2,
                 _F32, "math.divide.fast.f32", "arithmetic", "fast floating division"),
    MathCallRule("TL.CALL.MAX_NAN.V1", "tl.max_nan", None, 2,
                 _FLOAT, "math.max.nan", "compare", "NaN-propagating maximum"),
    MathCallRule("TL.CALL.MIN_NAN.V1", "tl.min_nan", None, 2,
                 _FLOAT, "math.min.nan", "compare", "NaN-propagating minimum"),
    MathCallRule("TIRX.CALL.COPYSIGN.V1", "tirx.copysign", None, 2,
                 _F32, "math.copysign", "arithmetic", "copy sign including signed zero"),
    MathCallRule("TIRX.CALL.ROUND.V1", "tirx.round", None, 1,
                 _F32, "math.round", "conversion", "round with source intrinsic semantics"),
    MathCallRule("TIRX.CALL.FMOD.V1", "tirx.fmod", None, 2,
                 _F32, "math.fmod", "arithmetic", "floating remainder, not floor modulo"),
    MathCallRule("TL.CALL.FAST_LOG.V1", "tl.__log", None, 1,
                 _F32, "math.log.fast", "sfu", "fast natural logarithm"),
    MathCallRule("TIRX.CALL.LOG1P.V1", "tirx.log1p", None, 1,
                 _F32, "math.log1p", "sfu", "log1p without rewriting to log(1+x)"),
)
_BY_CALL = {(r.operator, r.callee): r for r in MATH_CALL_RULES}
_BY_OPCODE = {r.opcode: r for r in MATH_CALL_RULES}


def math_call_rule(operator: str, callee: str | None = None) -> MathCallRule | None:
    return _BY_CALL.get((operator, callee))


def math_opcode_rule(opcode: str) -> MathCallRule | None:
    return _BY_OPCODE.get(opcode)
