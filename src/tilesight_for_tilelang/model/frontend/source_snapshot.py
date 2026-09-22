"""Isolated get_tir evidence. Never pass these JSON objects to the compiler.

Source/target handling derives from the reviewed 413cf9b source-only entry.
Unlike that entry's live reference, this snapshot survives later native lowering.
"""
from dataclasses import asdict, dataclass
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.high_ir import HighIRSourceEvidence
from .capture import CaptureError, sha


def _text(value):
    # The printer may return an FFI String; central JSON stays strict.
    return value.encode("utf-8").decode("utf-8")


@dataclass(frozen=True)
class SourceIRSnapshot:
    source_prim_func: Any
    source_module: Any
    source_ir: str
    source_sha256: str
    source_json: str
    source_json_sha256: str
    target_arch: str
    target_origin: str

    def verify(self):
        from tilelang import tvm
        if sha(self.source_ir) != self.source_sha256 or _text(self.source_prim_func.script()) != self.source_ir:
            raise ValueError("prepared high-level source snapshot changed")
        if sha(self.source_json) != self.source_json_sha256 or _text(tvm.ir.save_json(self.source_module)) != self.source_json:
            raise ValueError("prepared raw high-level source snapshot changed")
        functions = tuple(self.source_module.functions.values())
        if len(functions) != 1 or not functions[0].same_as(self.source_prim_func):
            raise ValueError("prepared high-level source module root changed")

    def payload(self):
        return asdict(self.evidence())

    def evidence(self):
        return HighIRSourceEvidence(self.source_sha256, self.source_json_sha256,
                                    self.target_arch, self.target_origin)

    def digest(self):
        return content_digest(self.payload())


def snapshot_source_ir(prim_func, *, target=None, builder=None, ir_module=None, prim_func_name=None):
    """Freeze source intent before lowering; resolve declarations without a GPU."""
    from tilelang import tvm
    if ir_module is not None:
        functions = tuple(ir_module.functions.values())
        if len(functions) != 1:
            raise CaptureError("CAPTURE_MODULE_UNSUPPORTED", "multiple roots require a validated source call closure")
        if not tvm.ir.structural_equal(functions[0], prim_func, map_free_vars=False):
            raise CaptureError("CAPTURE_MODULE_ROOT_CONFLICT", "selected PrimFunc differs from source module root")
        module = ir_module
    else:
        name = prim_func_name or str((prim_func.attrs or {}).get("global_symbol", "main"))
        module = tvm.IRModule({name: prim_func})
    candidates = [(origin, value) for origin, value in (
        ("request", target), ("builder", getattr(builder, "target", None)),
        ("prim_func", (prim_func.attrs or {}).get("target")))
        if value is not None and str(value) != "auto"]
    if candidates:
        targets = [(origin, tvm.target.Target(value)) for origin, value in candidates]
        architectures = {(str(t.kind.name), str(t.attrs.get("arch", ""))) for _, t in targets}
        if len(architectures) != 1:
            raise CaptureError("MODEL_TARGET_CONFLICT", "source target architecture declarations disagree")
        kind, arch = next(iter(architectures))
        if kind != "cuda" or not arch:
            raise CaptureError("MODEL_TARGET_UNSUPPORTED", "source model requires an explicit CUDA architecture")
        origin = targets[0][0]
    else:
        arch, origin = "sm_90a", "source_model_default_h200"
    script = _text(prim_func.script())
    raw = _text(tvm.ir.save_json(module))
    evidence_module = tvm.ir.load_json(raw)
    evidence_prim = next(iter(evidence_module.functions.values()))
    snapshot = SourceIRSnapshot(evidence_prim, evidence_module, script, sha(script), raw, sha(raw), arch, origin)
    snapshot.verify()
    return snapshot
