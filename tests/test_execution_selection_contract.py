"""Selection is pure provenance, not a pseudo device environment."""
from dataclasses import replace

import pytest

from tilesight_for_tilelang.contracts import canonical_json, content_digest
from tilesight_for_tilelang.contracts.schema.execution import KernelExecutionSelection


def selection(bundle):
    return KernelExecutionSelection("kernel-execution-selection/v1", bundle.semantic.kernel_id,
        bundle.semantic.launch.id, "body.stmt[0]", "not_applied", "DEVICE_KERNEL_AMBIGUOUS",
        "multiple device definitions", "null", canonical_json({"capture_schema": "kernel-ir-capture/v2"}),
        tuple((key, content_digest(key)) for key in ("source", "middle", "normalized", "host", "device")),
        content_digest(({}, {}, {})), content_digest(bundle.semantic))


def test_selection_codec_optional_and_historical_bundle():
    from tests.test_cache_projection_contracts import _real_gemm_bundle
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle, decode_analysis_plan_bundle
    base = _real_gemm_bundle()
    record = selection(base)
    bundle = replace(base, execution_selection=record)
    assert bundle.device_execution is None
    assert bundle.facts_digest != base.facts_digest
    assert decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle)) == bundle
    historical = encode_analysis_plan_bundle(base)
    historical.pop("execution_selection")
    assert decode_analysis_plan_bundle(historical) == base
    with pytest.raises(ValueError, match="device selection"):
        replace(record, status="adopted")
    with pytest.raises(ValueError, match="complete capture"):
        replace(record, artifact_hashes=record.artifact_hashes[:-1])
    with pytest.raises(ValueError, match="another logical launch"):
        replace(bundle, execution_selection=replace(record, source_kernel_id="wrong"))


def test_capture_schema_revision_changes_runtime_identity():
    from tests.test_manifest_contracts import manifest_v4
    from tilesight_for_tilelang.contracts.codec.source_manifest import same_workload
    from copy import deepcopy
    old = manifest_v4()
    new = deepcopy(old)
    new["compile_identity"]["capture_schema"] = "kernel-ir-capture/v2"
    new["source_identity"]["compile_identity_sha256"] = content_digest(new["compile_identity"])
    new["stable_source_digest"] = content_digest(new["source_identity"])
    assert not same_workload(old, new)
