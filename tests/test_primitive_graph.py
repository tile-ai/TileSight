from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class PrimitiveGraphTest(unittest.TestCase):
    def test_registry_and_conformance_topology(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan
        from tilesight_for_tilelang.primitive_graph import (
            registered_primitive_graph_types,
        )

        self.assertEqual(
            registered_primitive_graph_types(),
            (
                "CopyOp",
                "ElementwiseOp",
                "FillOp",
                "MatmulOp",
                "OpaqueOp",
                "ReductionOp",
            ),
        )
        bundle = build_conformance_bundle()
        report = validate_analysis_plan(bundle)
        self.assertTrue(report.valid, report.diagnostics)
        schedule = bundle.schedule
        self.assertEqual(schedule.extensions["graph_builder"], "generic_primitive_graph_v0")
        loop = schedule.periodic_loops[0]
        self.assertEqual(
            tuple(item.id for item in loop.phases),
            ("scale", "softcap", "row_max", "normalize"),
        )
        edges = {
            (item.source.phase_id, item.target.phase_id, item.reason)
            for item in loop.dependencies
        }
        self.assertIn(("scale", "softcap", "raw:scaled"), edges)
        self.assertIn(("softcap", "row_max", "raw:capped"), edges)
        self.assertIn(("row_max", "normalize", "raw:running_max"), edges)
        self.assertEqual(tuple(item.id for item in loop.states), ("state_running_max",))
        self.assertEqual(len(loop.carries), 1)
        self.assertEqual(loop.carries[0].source.phase_id, "row_max")
        self.assertEqual(loop.carries[0].iteration_distance, 1)
        self.assertEqual(tuple(item.id for item in schedule.standalone_phases), ("store",))

    def test_state_requires_read_before_first_write(self):
        from dataclasses import replace

        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.models import ElementwiseOp
        from tilesight_for_tilelang.primitive_graph import (
            PrimitiveGraphOptions,
            build_primitive_schedule_plan,
        )

        original = build_conformance_bundle().semantic
        operations = list(original.operations)
        normalize = next(item for item in operations if item.id == "normalize")
        self.assertIsInstance(normalize, ElementwiseOp)
        # A prior writer in the same iteration means normalize's later RMW is
        # ordinary intra-iteration reuse, not a loop-carried value.
        operations[2] = replace(
            operations[2],
            destination=normalize.output,
            reads_destination=False,
        )
        operations[3] = replace(
            normalize,
            inputs=normalize.inputs + (normalize.output,),
        )
        semantic = replace(original, operations=tuple(operations))
        schedule = build_primitive_schedule_plan(
            semantic,
            PrimitiveGraphOptions(
                periodic_loop_id="kv",
                iterations=8,
                stages=2,
                work_grid=(1, 1, 1),
            ),
        )
        self.assertNotIn(
            f"state_{normalize.output.buffer_id}",
            tuple(item.id for item in schedule.periodic_loops[0].states),
        )
        phases = {item.id: item for item in schedule.periodic_loops[0].phases}
        self.assertEqual(phases["row_max"].write_buffer_ids, ("normalized__v0",))
        self.assertIn("normalized__v0", phases["normalize"].read_buffer_ids)
        self.assertEqual(phases["normalize"].write_buffer_ids, ("normalized__v1",))


if __name__ == "__main__":
    unittest.main()
