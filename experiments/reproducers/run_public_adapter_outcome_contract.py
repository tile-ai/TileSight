"""CPU-only contract for the structured public adapter outcome."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(args.tilesight_python_path.resolve()))

    from experiments.reproducers.profile_handwritten_dag_plan import build_nested_bundle
    from tilesight_for_tilelang.costs import StaticPlanCostOracle
    from tilesight_for_tilelang.outcome import profile_analysis_bundle
    from tilesight_for_tilelang.serialization import to_jsonable

    bundle, oracle = build_nested_bundle()
    arch = SimpleNamespace(
        sm_count=2,
        configurable_smem_capacity=128 * 1024,
        tmem_capacity_per_sm=0,
    )
    program, outcome = profile_analysis_bundle(
        bundle,
        arch=arch,
        cost_oracle=oracle,
    )
    _missing_program, missing = profile_analysis_bundle(
        bundle,
        arch=arch,
        cost_oracle=StaticPlanCostOracle({}),
    )
    print(
        json.dumps(
            {
                "outcome": to_jsonable(outcome),
                "missing_cost_outcome": to_jsonable(missing),
                "phase_to_semantic": to_jsonable(
                    program.phase_to_semantic_op_ids if program is not None else {}
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
