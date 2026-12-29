"""Stable top-level exports for the experimental unified API."""


def test_semantic_native_and_resident_exports_are_public():
    import tilesight.core as api

    expected = (
        "LaunchTopology",
        "LegacyStageBoundary",
        "ResidentScheduleConfig",
        "ResourceScope",
        "SmallTileLatencyConfig",
        "make_elementwise",
        "make_gemm",
        "make_reduce",
        "schedule_resident_ctas",
    )
    assert all(hasattr(api, name) for name in expected)
