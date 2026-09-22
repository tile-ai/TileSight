"""Source-semantic normalization only: no target lowering or device access."""

import hashlib
from tilesight_for_tilelang.contracts.source.normalization import SourceNormalizationEvidence


def normalize_source_ir(prim_func):
    import tvm
    from tvm import tirx

    original = prim_func.script().encode("utf-8").decode("utf-8")
    normalized = tirx.transform.Simplify()(tvm.IRModule({"main": prim_func}))["main"]
    analyzed = normalized.script().encode("utf-8").decode("utf-8")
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
