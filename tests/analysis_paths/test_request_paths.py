"""New path requests cannot reinterpret old captures or silently route them."""

import pytest

from tilesight_for_tilelang.contracts.analysis import (
    AnalysisRequest, ANALYSIS_REQUEST_SCHEMA, ANALYSIS_REQUEST_SCHEMA_V2,
)
from tilesight_for_tilelang.contracts.codec.json import strict_json_loads


def entry(**extra):
    return dict(file=__file__, function="kernel", factory_args={"n": 8192}, **extra)


def test_old_request_roundtrip_preserves_v1_and_implies_middle():
    original = AnalysisRequest.from_entry(entry())
    assert original.data["schema_version"] == ANALYSIS_REQUEST_SCHEMA
    assert original.analysis_path == "middle-ir"
    assert "analysis_path" not in original.payload()
    decoded = AnalysisRequest(strict_json_loads(original.canonical()))
    assert decoded.canonical() == original.canonical()
    assert AnalysisRequest.from_entry(decoded.file_kwargs()).canonical() == original.canonical()


@pytest.mark.parametrize("path", ["auto", "middle-ir", "high-ir"])
def test_explicit_path_is_v2_and_roundtrips(path):
    request = AnalysisRequest.from_entry(entry(analysis_path=path))
    assert request.data["schema_version"] == ANALYSIS_REQUEST_SCHEMA_V2
    assert request.analysis_path == path
    assert AnalysisRequest.from_entry(request.file_kwargs()).canonical() == request.canonical()


@pytest.mark.parametrize("path", [None, "source_only", "progressive", "", 1])
def test_invalid_explicit_path_rejected(path):
    with pytest.raises(ValueError):
        AnalysisRequest.from_entry(entry(analysis_path=path))


def test_decoding_does_not_invent_missing_path_or_accept_it_in_v1():
    payload = AnalysisRequest.from_entry(entry()).payload()
    payload["analysis_path"] = "auto"
    with pytest.raises(ValueError):
        AnalysisRequest(payload)
    del payload["analysis_path"]
    payload["schema_version"] = ANALYSIS_REQUEST_SCHEMA_V2
    with pytest.raises(ValueError):
        AnalysisRequest(payload)


def test_requested_strategy_is_part_of_request_identity():
    requests = [AnalysisRequest.from_entry(entry(analysis_path=path))
                for path in ("auto", "middle-ir", "high-ir")]
    assert len({r.canonical() for r in requests}) == 3


def test_pending_candidates_cannot_publish_manifest():
    from tilesight_for_tilelang.model.preparation import prepared_manifest_snapshot
    with pytest.raises(ValueError, match="selected prepared"):
        prepared_manifest_snapshot(object(), official_revision="revision", architecture="H200")
