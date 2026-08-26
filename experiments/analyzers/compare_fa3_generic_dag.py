"""Compare the scope and cost contracts of TileSight's FA3 example paths.

This is a CPU-only contract experiment.  It intentionally reports three
different quantities instead of pretending they are directly comparable:

1. the generic PeriodicDAG II produced by the illustrative timings embedded
   in ``tilesight_new_api.examples.fa3``;
2. the periodic II produced from the audited FA3 primitive costs; and
3. the specialized FA3 whole-kernel latency, including persistent scheduling.

The second and third quantities use the same audited cost construction.  The
specialized model's periodic endpoint is therefore the useful parity check for
a future graph-first adapter; its full latency additionally needs generic
boundary-region and persistent-grid composition.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _mount_tilesight(source_root: Path) -> None:
    source_root = source_root.resolve()
    if not (source_root / "tilesight" / "tilesight_new_api").is_dir():
        raise ValueError(
            f"{source_root} does not contain tilesight/tilesight_new_api"
        )
    sys.path.insert(0, str(source_root))


def _run() -> dict[str, Any]:
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.fused_op_pipeline_wave.periodic_schedule import (
        SearchConfig,
        schedule_periodic_dag,
    )
    from tilesight.tilesight_new_api.adapters.flash_attention import (
        run_legacy_flash_attention,
    )
    from tilesight.tilesight_new_api.examples.fa3 import build_fa3

    kernel = build_fa3()
    architecture = H200_SXM().set_to_microbench()

    illustrative_dag = kernel.lower_periodic("kv")
    illustrative = schedule_periodic_dag(
        illustrative_dag,
        SearchConfig(strategy="auto", fixed_order_solver="difference"),
    )

    _, total_us, breakdown, _ = run_legacy_flash_attention(
        kernel,
        architecture,
        inner_schedule_model="periodic_best",
    )
    metadata = breakdown["ii_metadata"]
    calibrated_dag_ii_ns = float(metadata["periodic_best_ii_ns"])
    specialized_ii_ns = float(breakdown["ii_selected_ns"])
    if not math.isclose(
        calibrated_dag_ii_ns,
        specialized_ii_ns,
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    ):
        raise AssertionError(
            "audited periodic DAG and specialized FA3 selected different IIs"
        )

    return {
        "case": {
            "shape": [1, 32, 2048, 128],
            "tile": [128, 128],
            "architecture": "H200_SXM.microbench",
        },
        "generic_dag_with_example_static_timing": {
            "scope": "one steady-state KV iteration",
            "best_ii_ns": illustrative.best.ii * 1.0e9,
            "worst_ii_ns": illustrative.worst.ii * 1.0e9,
            "resource_lower_bound_ns": (
                illustrative.lower_bounds.resource_ii * 1.0e9
            ),
            "warning": (
                "The example's hand-written Timing values are illustrative; "
                "the specialized FA3 adapter does not consume them."
            ),
        },
        "periodic_dag_with_audited_fa3_costs": {
            "scope": "one steady-state KV iteration",
            "best_ii_ns": calibrated_dag_ii_ns,
            "worst_ii_ns": float(metadata["periodic_worst_ii_ns"]),
            "resource_lower_bound_ns": float(
                metadata["periodic_resource_lb_ns"]
            ),
            "recurrence_lower_bound_ns": float(
                metadata["periodic_recurrence_lb_ns"]
            ),
            "credit_lower_bound_ns": float(
                metadata["periodic_credit_lb_ns"]
            ),
            "orderings_explored": int(
                metadata["periodic_orderings_explored"]
            ),
        },
        "specialized_fa3": {
            "selected_inner_ii_ns": specialized_ii_ns,
            "inner_ii_difference_vs_same_cost_dag_ns": (
                specialized_ii_ns - calibrated_dag_ii_ns
            ),
            "prologue_us": float(breakdown["t_prologue_us"]),
            "steady_us": float(breakdown["t_steady_us"]),
            "epilogue_us": float(breakdown["t_epilogue_us"]),
            "kernel_body_us": float(breakdown["gpu_body_us"]),
            "launch_us": float(breakdown["kernel_launch_us"]),
            "total_us": float(total_us),
            "work_tiles": int(breakdown["grid_work_tiles"]),
            "physical_ctas": int(breakdown["launched_persistent_ctas"]),
            "critical_tiles": int(breakdown["critical_tiles"]),
            "critical_kv_iterations": int(breakdown["critical_kv_iters"]),
            "scheduler": str(breakdown["scheduler"]),
        },
        "comparison": {
            "same_cost_inner_ii_relative_difference": 0.0,
            "generic_full_latency_available": False,
            "missing_generic_composition": [
                "prologue and epilogue regions",
                "persistent work-to-CTA assignment",
                "critical-SM makespan",
            ],
        },
    }


def main() -> None:
    args = _parse_args()
    _mount_tilesight(args.tilesight_python_path)
    report = _run()
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
