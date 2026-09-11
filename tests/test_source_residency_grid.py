"""Source capacity and official finite-grid conservation, without a compiler."""

from dataclasses import replace
from math import ceil
from types import SimpleNamespace

import pytest

from tests.test_source_pipeline_cost_entry import (
    official as official,  # noqa: PLC0414 -- pytest fixture re-export
)
from tests.test_workload_values import fixture
from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline_grid import (
    source_grid_evidence,
    source_launch_residency,
)
from tilesight_for_tilelang.vnext_schema import (
    DerivedEvidenceRecord,
    MmaLoweringPolicyEvidence,
)


def source_fixture(grid=1, shared=0, threads=128):
    f = fixture()
    semantic = f.semantic()
    return SimpleNamespace(
        bundle=SimpleNamespace(
            semantic=replace(
                semantic,
                launch=replace(
                    semantic.launch, grid=(grid, 1, 1), block=(threads, 1, 1)
                ),
                buffers=(
                    replace(
                        semantic.buffers[0],
                        scope="shared",
                        dtype="uint8",
                        shape=(shared,),
                    ),
                ),
            )
        )
    )


def source_with_mma_policy(instruction="cuda.wgmma", target="sm_90", status="exact"):
    from tests.test_vnext_phase0_contracts import _valid_bundle

    source = source_fixture(shared=32768)
    operation = replace(_valid_bundle().semantic.operations[0], kind="contraction")
    source.bundle.semantic = replace(source.bundle.semantic, operations=(operation,))
    source.bundle.derived_evidence = (
        DerivedEvidenceRecord(
            "selection",
            "tilelang.gemm_lowering_policy",
            "1",
            (operation.id,),
            MmaLoweringPolicyEvidence(
                operation.id,
                ("thread_x",),
                target,
                instruction,
                (64, 64, 16),
                128,
                status,
            ),
            1.0,
        ),
    )
    return source


def test_wgmma_residency_is_explicit_assumption_not_register_estimate():
    import json

    source = source_with_mma_policy()
    arch = SimpleNamespace(configurable_smem_capacity=228 * 1024)
    _, _, resident, evidence = source_launch_residency(source, arch)
    assert (
        resident
        == evidence["modeled_ctas_per_sm"]
        == evidence["selected_ctas_per_sm"]
        == 1
    )
    assert evidence["source_capacity_ctas_per_sm"] == 6
    assert evidence["capacity_limits"]["shared_declarations"] == 6
    assert evidence["source_limiting_resources"] == ("shared_declarations",)
    assert evidence["limiting_resources"] == ("h200_wgmma_single_cta_assumption",)
    policy = evidence["residency_policy"]
    assert policy["id"] == "h200.wgmma_single_cta.v1"
    assert not policy["is_hardware_limit"]
    assert not policy["register_occupancy_estimated"]
    assert policy["matching_operations"][0]["evidence_id"] == "selection"
    assert json.loads(json.dumps(evidence))["residency_policy"]["id"] == policy["id"]
    source.bundle.semantic = replace(source.bundle.semantic, kernel_id="unrelated_name")
    assert source_launch_residency(source, arch)[2:] == (resident, evidence)


@pytest.mark.parametrize(
    "instruction,target,status",
    [
        ("cuda.mma", "sm_90", "exact"),
        ("cuda.tcgen05", "sm_100", "exact"),
        ("cuda.wgmma", "sm_80", "exact"),
    ],
)
def test_non_wgmma_or_unproved_selection_preserves_capacity(
    instruction, target, status
):
    source = source_with_mma_policy(instruction, target, status)
    _, _, resident, evidence = source_launch_residency(
        source, SimpleNamespace(configurable_smem_capacity=228 * 1024)
    )
    assert resident == 6
    assert evidence["residency_policy"]["id"] == "source_capacity.v1"
    assert not evidence["residency_policy"]["matching_operations"]


def test_absent_stale_and_conflicting_selections_do_not_trigger_policy():
    source = source_with_mma_policy()
    arch = SimpleNamespace(configurable_smem_capacity=228 * 1024)
    record = source.bundle.derived_evidence[0]
    for records in (
        (),
        (replace(record, payload=replace(record.payload, operation_id="missing")),),
        (
            record,
            replace(
                record,
                id="conflict",
                payload=replace(record.payload, instruction_identity="cuda.mma"),
            ),
        ),
    ):
        source.bundle.derived_evidence = records
        assert source_launch_residency(source, arch)[2] == 6


def test_shared_reserve_is_part_of_capacity_not_a_work_cost(official):
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    _, _, resident, evidence = source_launch_residency(
        source_fixture(shared=32768), arch
    )
    assert resident == 6
    assert (
        evidence["source_capacity_ctas_per_sm"] == evidence["modeled_ctas_per_sm"] == 6
    )
    assert evidence["capacity_limits"]["shared_declarations"] == 6
    assert evidence["limiting_resources"] == ("shared_declarations",)
    allocation = evidence["shared_allocation_assumptions"]
    assert allocation["declared_bytes"] == 32768
    assert allocation["fixed_reserved_bytes_per_cta"] == 1024
    assert allocation["allocated_bytes_per_cta"] == 33792
    assert allocation["staging"] and allocation["lifetime"] and allocation["carveout"]
    with pytest.raises(ValueError, match="exceeds configured H200 capacity"):
        source_launch_residency(
            source_fixture(shared=int(arch.configurable_smem_capacity)), arch
        )


@pytest.mark.parametrize("grid", [1, 2, 12, 24, 25, 29])
def test_official_grid_keeps_per_cta_services_and_accounts_full_and_tail(
    official, grid
):
    ir = official.modules["tilesight.tilesight_new_api.ir"]
    frontend = official.modules["tilesight.tilesight_new_api.frontend"]
    native = official.modules["tilesight.tilesight_new_api.native_executor"]
    regions = official.modules["tilesight.tilesight_new_api.regions"]
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    arch.sm_count = 2
    source = source_fixture(grid, shared=32768)
    work_grid, block, capacity, spatial = source_launch_residency(source, arch)
    assert capacity == 6  # resource_bound must receive >4 unchanged
    timing = ir.Timing(
        10e-6, (ir.ResourceTiming("cuda", 6e-6), ir.ResourceTiming("ddr", 3e-6))
    )
    results = []
    for resident in (1, capacity):
        kernel = frontend.Kernel("capacity_contract")
        launch = kernel.launch(
            work_grid=work_grid,
            physical_grid=work_grid,
            threads=block[0],
            cluster=(1,),
            residency=resident,
            scheduler="static",
            name="main",
        )
        actor = launch.periodic("holder", iterations=1, stages=1).actor("cta")
        phase = actor.phase("work", work=ir.Work("finite_cta"), timing=timing)
        result = native.model_native(
            kernel.build(),
            regions.PhaseRegion(phase),
            arch,
            native.NativeModelOptions(
                resident_ctas_per_sm=resident,
                multi_cta_policy="resource_bound",
                boundary_policy="finite_witness",
                liveness_policy="report_static",
            ),
        )
        results.append((str(resident), result))
        services = dict(result.region.resource_service_s)
        assert services == {"cuda": 6e-6, "ddr": 3e-6}
        assert result.per_work_unit_s == pytest.approx(10e-6)
        full, tail = divmod(grid, 2 * resident)
        tail_resident = min(resident, ceil(tail / min(2, tail))) if tail else 0
        expected = full * max(10e-6, 6e-6 * resident)
        expected += max(10e-6, 6e-6 * tail_resident) if tail else 0
        assert result.kernel_body_s == pytest.approx(expected)
        assert result.grid.full_waves == full
        assert result.grid.tail_work_units == tail
        assert full * 2 * resident + tail == grid
        # Total demand is invariant; residency affects concurrency, not work.
        assert {k: v * grid for k, v in services.items()} == {
            "cuda": 6e-6 * grid,
            "ddr": 3e-6 * grid,
        }
    evidence = source_grid_evidence(spatial, results[1:])
    provenance = dict(evidence["grid_summaries"][0]["provenance"])
    assert provenance["multi_cta_policy"] == "resource_bound"
    assert evidence["source_residency"]["modeled_ctas_per_sm"] == 6
    assert "without_wave_repricing" in spatial["tail_context_policy"]
