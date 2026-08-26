"""Exercise TileSight's generic native and multi-order DAG contracts.

This runner deliberately does not import ``tilesight_for_tilelang``.  It
freezes the downstream facts that the future Kernel Plan and bridge must be
able to reproduce:

* the author's generic ``native_nested_regions`` example; and
* the author's exact-search DAG whose best/worst IIs are 4/7 time units.

No GPU is required.  All values are synthetic contract values, not a kernel
accuracy claim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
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


def _close(actual: float, expected: float) -> None:
    # The periodic feasibility solver can differ by a fraction of a
    # nanosecond across SciPy/HiGHS builds.  Contract structure and integer
    # synthetic IIs remain exact; whole-kernel seconds use this 1 ps floor.
    if not math.isclose(actual, expected, rel_tol=1.0e-7, abs_tol=1.0e-12):
        raise AssertionError(f"expected {expected!r}, got {actual!r}")


def _orders(witness: Any) -> dict[str, list[str]]:
    return {
        str(resource): list(phases)
        for resource, phases in sorted(witness.resource_orders.items())
    }


def _region(evaluation: Any) -> dict[str, Any]:
    return {
        "name": evaluation.name,
        "kind": evaluation.kind,
        "strategy": evaluation.strategy,
        "estimate_scope": evaluation.estimate_scope,
        "total_ns": evaluation.total_s * 1.0e9,
        "first_ns": evaluation.first_s * 1.0e9,
        "steady_ns": evaluation.steady_s * 1.0e9,
        "drain_ns": evaluation.drain_s * 1.0e9,
        "selected_ii_ns": (
            None
            if evaluation.selected_ii_s is None
            else evaluation.selected_ii_s * 1.0e9
        ),
        "ii_scope": evaluation.ii_scope,
        "children": [_region(child) for child in evaluation.children],
    }


def _find_region(evaluation: Any, name: str) -> Any:
    if evaluation.name == name:
        return evaluation
    for child in evaluation.children:
        try:
            return _find_region(child, name)
        except KeyError:
            pass
    raise KeyError(name)


def _native_nested_contract() -> dict[str, Any]:
    from tilesight.tilesight_new_api import NativeModelOptions, model_native
    from tilesight.tilesight_new_api.examples.native_nested_regions import (
        build_nested_native_example,
    )

    kernel, root = build_nested_native_example()
    arch = SimpleNamespace(
        sm_count=2,
        configurable_smem_capacity=128 * 1024,
        tmem_capacity_per_sm=0,
    )
    result = model_native(
        kernel,
        root,
        arch,
        NativeModelOptions(
            ii_mode="periodic_best",
            multi_cta_policy="resource_bound",
            kernel_launch_s=2.0e-6,
        ),
    )
    inner = _find_region(result.region, "inner_k")
    _close(inner.selected_ii_s, 8.0e-9)
    _close(result.region.total_s, 1.052e-6)
    _close(result.kernel_body_s, 3.072e-6)
    _close(result.total_s, 5.072e-6)
    if result.grid.work_units != 8 or result.grid.waves != 2:
        raise AssertionError("official native nested grid contract changed")
    provenance = dict(result.provenance)

    return {
        "source": "tilesight_new_api.examples.native_nested_regions",
        "synthetic_contract_only": True,
        "kernel_summary": kernel.summary(),
        "region": _region(result.region),
        "resident_ctas_per_sm": result.resident_ctas_per_sm,
        "residency_source": provenance["residency_source"],
        "spatial_scope": result.spatial_scope,
        "grid": {
            "work_units": result.grid.work_units,
            "physical_programs": result.grid.physical_programs,
            "active_work_units": result.grid.active_work_units,
            "active_physical_ctas": result.grid.active_physical_ctas,
            "waves": result.grid.waves,
            "full_waves": result.grid.full_waves,
            "tail_work_units": result.grid.tail_work_units,
        },
        "kernel_body_us": result.kernel_body_s * 1.0e6,
        "launch_us": result.launch_s * 1.0e6,
        "total_us": result.total_s * 1.0e6,
    }


def _multi_order_contract() -> dict[str, Any]:
    from tilesight.fused_op_pipeline_wave.periodic_schedule import (
        Dependency,
        PeriodicDAG,
        Phase,
        ResourceUse,
        SearchConfig,
        evaluate_resource_ordering,
        schedule_periodic_dag,
    )

    # Mirrors TileSight's official
    # test_best_and_worst_are_finite_work_conserving_order_envelope.
    dag = PeriodicDAG(
        phases=(
            Phase(
                "a",
                latency=3.0,
                resources=(ResourceUse("r0", 1.0), ResourceUse("r1", 1.0)),
            ),
            Phase("b", latency=3.0, resources=(ResourceUse("r1", 1.0),)),
            Phase("c", latency=3.0, resources=(ResourceUse("r0", 1.0),)),
            Phase("d", latency=1.0, resources=(ResourceUse("r1", 2.0),)),
        ),
        dependencies=(Dependency("c", "d", iteration_distance=1),),
    )
    envelope = schedule_periodic_dag(dag, SearchConfig(strategy="exact"))
    _close(envelope.lower_bounds.resource_ii, 4.0)
    _close(envelope.best.ii, 4.0)
    _close(envelope.worst.ii, 7.0)
    if not envelope.search_complete:
        raise AssertionError("official multi-order search is no longer exhaustive")

    best_fixed = evaluate_resource_ordering(dag, envelope.best.resource_orders)
    worst_fixed = evaluate_resource_ordering(dag, envelope.worst.resource_orders)
    _close(best_fixed.ii, envelope.best.ii)
    _close(worst_fixed.ii, envelope.worst.ii)

    return {
        "source": (
            "tests/test_periodic_schedule.py::"
            "test_best_and_worst_are_finite_work_conserving_order_envelope"
        ),
        "units": "synthetic_time_units",
        "dag": {
            "phases": [
                {
                    "name": phase.name,
                    "latency": phase.latency,
                    "iteration_offset": phase.iteration_offset,
                    "resources": [
                        {
                            "resource": use.resource,
                            "service_time": use.service_time,
                            "offset": use.offset,
                        }
                        for use in phase.resources
                    ],
                }
                for phase in dag.phases
            ],
            "dependencies": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "iteration_distance": edge.iteration_distance,
                    "min_delay": edge.min_delay,
                }
                for edge in dag.dependencies
            ],
        },
        "lower_bounds": {
            "resource_ii": envelope.lower_bounds.resource_ii,
            "recurrence_ii": envelope.lower_bounds.recurrence_ii,
            "credit_ii": envelope.lower_bounds.credit_ii,
            "overall": envelope.lower_bounds.overall,
        },
        "best": {
            "ii": envelope.best.ii,
            "phase_starts": dict(envelope.best.phase_starts),
            "resource_orders": _orders(envelope.best),
        },
        "worst": {
            "ii": envelope.worst.ii,
            "phase_starts": dict(envelope.worst.phase_starts),
            "resource_orders": _orders(envelope.worst),
        },
        "search": {
            "complete": envelope.search_complete,
            "orderings_explored": envelope.orderings_explored,
            "infeasible_orderings": envelope.infeasible_orderings,
            "unsupported_orderings": envelope.unsupported_orderings,
        },
        "fixed_order_replay": {
            "best_ii": best_fixed.ii,
            "worst_ii": worst_fixed.ii,
        },
    }


def main() -> None:
    args = _parse_args()
    _mount_tilesight(args.tilesight_python_path)
    report = {
        "experiment": "tilesight_new_api_dag_contract",
        "kernel_plan_used": False,
        "native_nested": _native_nested_contract(),
        "multi_order": _multi_order_contract(),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
