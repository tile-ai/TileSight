"""Build and schedule an elementwise/reduction graph without a family adapter."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def build_conformance_bundle():
    from tilesight_for_tilelang.models import (
        AnalysisPlanBundle,
        BufferPlan,
        CopyOp,
        CoverageReport,
        ElementwiseOp,
        FactSource,
        KernelPlan,
        LaunchPlan,
        LoopPlan,
        OccupancyEstimate,
        PhysicalLaunchFacts,
        Provenance,
        ReductionOp,
        RegionPlan,
    )
    from tilesight_for_tilelang.primitive_graph import (
        PrimitiveGraphOptions,
        build_primitive_schedule_plan,
    )

    buffers = (
        BufferPlan("scores", "scores", (128, 128), "float32", "shared.dyn", "input"),
        BufferPlan("scaled", "scaled", (128, 128), "float32", "local.fragment", "workspace"),
        BufferPlan("capped", "capped", (128, 128), "float32", "local.fragment", "workspace"),
        BufferPlan("running_max", "running_max", (128,), "float32", "local.fragment", "workspace"),
        BufferPlan("normalized", "normalized", (128, 128), "float32", "local.fragment", "workspace"),
        BufferPlan("output", "output", (4, 128, 128), "float32", "global", "output"),
    )
    whole = ((0, 128), (0, 128))
    row = ((0, 128),)
    operations = (
        ElementwiseOp(
            "scale",
            "body.store[000]",
            ("kv",),
            (RegionPlan("scores", whole),),
            RegionPlan("scaled", whole),
            ("multiply",),
            128 * 128,
            scalar_flops_per_element=1.0,
        ),
        ElementwiseOp(
            "softcap",
            "body.store[001]",
            ("kv",),
            (RegionPlan("scaled", whole),),
            RegionPlan("capped", whole),
            ("divide", "tanh", "multiply"),
            128 * 128,
            scalar_flops_per_element=2.0,
            sfu_ops_per_element=1.0,
            attributes={"feature": "softcap"},
        ),
        ReductionOp(
            "row_max",
            "body.reduce[002]",
            ("kv",),
            RegionPlan("capped", whole),
            RegionPlan("running_max", row),
            "max",
            reduction_extent=128,
            output_elements=128,
            cross_thread=True,
            reads_destination=True,
            attributes={"state": "online"},
        ),
        ElementwiseOp(
            "normalize",
            "body.store[003]",
            ("kv",),
            (RegionPlan("capped", whole), RegionPlan("running_max", row)),
            RegionPlan("normalized", whole),
            ("subtract", "exp"),
            128 * 128,
            scalar_flops_per_element=1.0,
            sfu_ops_per_element=1.0,
        ),
        CopyOp(
            "store",
            "body.copy[004]",
            (),
            RegionPlan("normalized", whole),
            RegionPlan("output", ((0, 1),) + whole),
            {},
        ),
    )
    provenance = Provenance(
        "synthetic-contract",
        None,
        "sm_90a",
        "semantic_plan",
        {},
        "contract:primitive_graph_conformance",
    )
    semantic = KernelPlan(
        "0.1",
        "primitive_graph_conformance",
        provenance,
        LaunchPlan((4, 1, 1), (128, 1, 1)),
        buffers,
        (LoopPlan("kv", None, "serial", 8, None, {}),),
        operations,
        (),
        {},
        CoverageReport(5, 5, 0, 0, (), (), True, True),
        (),
    )
    schedule = build_primitive_schedule_plan(
        semantic,
        PrimitiveGraphOptions(
            periodic_loop_id="kv",
            periodic_graph_id="kv_graph",
            iterations=8,
            stages=None,
            work_grid=(4, 1, 1),
            boundary_anchor_operation_id="normalize",
        ),
    )
    source = FactSource(
        "user_assertion",
        "primitive_graph_contract",
        "handwritten_plan",
        "exact",
    )
    return AnalysisPlanBundle(
        "0.2",
        semantic,
        schedule,
        PhysicalLaunchFacts(
            physical_grid=(4, 1, 1),
            physical_block=(128, 1, 1),
            sources=(source,),
        ),
        OccupancyEstimate(1, ("contract",), {"contract": 1}, source),
    )


def main() -> None:
    args = _parse_args()
    root = args.tilesight_python_path.resolve()
    if not (root / "tilesight" / "tilesight_new_api").is_dir():
        raise ValueError(f"invalid TileSight source root: {root}")
    sys.path.insert(0, str(root))

    from tilesight.tilesight_new_api import NativeModelOptions
    from tilesight_for_tilelang.costs import (
        PhaseCost,
        ResourceCost,
        StaticPlanCostOracle,
    )
    from tilesight_for_tilelang.plan_validation import validate_analysis_plan
    from tilesight_for_tilelang.tilesight_new_api_bridge import (
        lower_periodic_dags,
        model_analysis_plan_native,
    )

    bundle = build_conformance_bundle()
    validation = validate_analysis_plan(bundle)
    if not validation.valid:
        raise AssertionError(validation.diagnostics)
    oracle = StaticPlanCostOracle(
        {
            "scale": PhaseCost(4e-9, (ResourceCost("cuda", 4e-9),)),
            "softcap": PhaseCost(
                12e-9,
                (
                    ResourceCost("cuda", 4e-9),
                    ResourceCost("sfu", 8e-9, 4e-9),
                ),
            ),
            "row_max": PhaseCost(16e-9, (ResourceCost("cuda", 12e-9),)),
            "normalize": PhaseCost(
                10e-9,
                (
                    ResourceCost("cuda", 3e-9),
                    ResourceCost("sfu", 7e-9, 3e-9),
                ),
            ),
            "store": PhaseCost(6e-9, (ResourceCost("tma_store", 6e-9),)),
        }
    )
    program, result = model_analysis_plan_native(
        bundle,
        arch=SimpleNamespace(
            sm_count=4,
            configurable_smem_capacity=128 * 1024,
            tmem_capacity_per_sm=0,
        ),
        cost_oracle=oracle,
        options=NativeModelOptions(
            launch_name="main",
            ii_mode="periodic_best",
            boundary_policy="finite_witness",
            resident_ctas_per_sm=1,
            kernel_launch_s=0.0,
        ),
    )
    loop = bundle.schedule.periodic_loops[0]
    dag = lower_periodic_dags(program)[loop.id]
    report = {
        "experiment": "generic_primitive_graph_elementwise_reduction",
        "graph_builder": bundle.schedule.extensions["graph_builder"],
        "phase_ids": [item.id for item in loop.phases],
        "dependencies": [
            {
                "source": item.source.phase_id,
                "target": item.target.phase_id,
                "reason": item.reason,
            }
            for item in loop.dependencies
        ],
        "states": [item.id for item in loop.states],
        "carries": [
            {
                "state": item.state_id,
                "source": item.source.phase_id,
                "target": item.target.phase_id,
                "distance": item.iteration_distance,
            }
            for item in loop.carries
        ],
        "resource_names": sorted(
            {
                use.resource
                for phase in dag.phases
                for use in phase.resources
            }
        ),
        "selected_ii_ns": next(
            item.selected_ii_s * 1e9
            for item in (
                result.region.children
                if result.region.kind == "sequence"
                else (result.region,)
            )
            if item.kind == "loop"
        ),
        "kernel_body_ns": result.kernel_body_s * 1e9,
        "validation": "complete",
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
