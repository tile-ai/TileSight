"""Source-semantic normalization only: no target lowering or device access."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceNormalizationEvidence:
    schema_version: str
    pass_name: str
    tvm_version: str
    original_sha256: str
    analyzed_sha256: str
    original_script: str
    analyzed_script: str


def normalize_source_ir(prim_func):
    import tvm
    from tvm import tirx

    original = prim_func.script()
    normalized = tirx.transform.Simplify()(tvm.IRModule({"main": prim_func}))["main"]
    analyzed = normalized.script()
    evidence = SourceNormalizationEvidence(
        "source-normalization/v1",
        "tvm.tirx.transform.Simplify",
        tvm.__version__,
        hashlib.sha256(original.encode()).hexdigest(),
        hashlib.sha256(analyzed.encode()).hexdigest(),
        original,
        analyzed,
    )
    return normalized, evidence
