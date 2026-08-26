from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class _Component:
    schema_version = "1"

    def __init__(self, component_id: str) -> None:
        self.component_id = component_id

    def find_candidates(self, facts):
        return ()

    def build_key(self, candidate):
        raise NotImplementedError

    def decode_calibration(self, entry):
        raise NotImplementedError

    def resolve(self, candidate, observation, wave):
        raise NotImplementedError


class _Distribution:
    name = "test-plugin"
    version = "1.2.3"


class _EntryPoint:
    def __init__(self, name, value, provided) -> None:
        self.name = name
        self.value = value
        self.dist = _Distribution()
        self._provided = provided
        self.loads = 0

    def load(self):
        self.loads += 1
        return self._provided


class WorkloadContractTest(unittest.TestCase):
    def test_workload_key_is_order_stable_immutable_and_rejects_program_ids(self):
        from tilesight_for_tilelang.workload_models import WorkloadExecutionKey

        first = WorkloadExecutionKey(
            "1",
            "wgmma_dependency_chain",
            {"dtype": "float16", "shape": [64, 128, 16]},
            {"operand_mode": "shared_shared"},
        )
        second = WorkloadExecutionKey(
            "1",
            "wgmma_dependency_chain",
            {"shape": (64, 128, 16), "dtype": "float16"},
            {"operand_mode": "shared_shared"},
        )
        self.assertEqual(first.digest, second.digest)
        with self.assertRaises(TypeError):
            first.workload["dtype"] = "float32"
        with self.assertRaisesRegex(ValueError, "program IDs"):
            WorkloadExecutionKey("1", "bad", {"phase_id": "mma"})

    def test_cost_evidence_keeps_latency_and_resource_service_distinct(self):
        from tilesight_for_tilelang.workload_models import CostEvidence

        latency = CostEvidence(
            "latency",
            "wgmma_dependency_chain/v1",
            ("mma",),
            "completion_latency",
            206.592e-9,
            "measured",
        )
        service = CostEvidence(
            "service",
            "resource_capacity/v1",
            ("mma",),
            "resource_service",
            185.955e-9,
            "capacity",
            resource="tensor",
        )
        self.assertIsNone(latency.resource)
        self.assertEqual(service.resource, "tensor")
        with self.assertRaisesRegex(ValueError, "resource name"):
            CostEvidence(
                "bad",
                "resource_capacity/v1",
                ("mma",),
                "resource_service",
                1e-9,
                "capacity",
            )


class WorkloadModelRegistryTest(unittest.TestCase):
    schema = "wgmma_dependency_chain/v1"

    @staticmethod
    def _target():
        from tilesight_for_tilelang.workload_models import TargetCapabilities

        return TargetCapabilities("cuda", "sm_90a", "0.3")

    def _registration(
        self,
        implementation_id: str,
        *,
        arches=("sm_90a",),
        priority=0,
        factory=None,
    ):
        from tilesight_for_tilelang.workload_models import ComponentRegistration

        return ComponentRegistration(
            schema_id=self.schema,
            implementation_id=implementation_id,
            factory=factory or (lambda: _Component(self.schema)),
            supported_fact_schemas=("0.3",),
            target_kinds=("cuda",),
            target_arches=arches,
            calibration_schemas=("h200-wgmma-chain/v1",),
            distribution="test",
            distribution_version="1",
            priority=priority,
        )

    def test_snapshot_is_order_stable_and_not_changed_by_later_registration(self):
        from tilesight_for_tilelang.workload_models import WorkloadModelCatalog

        first = self._registration("a")
        second = self._registration("b", priority=1)
        catalog_a = WorkloadModelCatalog()
        catalog_a.register(first)
        catalog_a.register(second)
        snapshot_a = catalog_a.freeze(self._target())

        catalog_b = WorkloadModelCatalog()
        catalog_b.register(second)
        catalog_b.register(first)
        snapshot_b = catalog_b.freeze(self._target())
        self.assertEqual(snapshot_a.snapshot_digest, snapshot_b.snapshot_digest)

        catalog_a.register(self._registration("later", priority=2))
        self.assertEqual(len(snapshot_a.registrations()), 2)

    def test_specificity_then_explicit_priority_then_ambiguity(self):
        from tilesight_for_tilelang.workload_models import (
            AmbiguousComponentError,
            WorkloadModelCatalog,
        )

        catalog = WorkloadModelCatalog()
        catalog.register(self._registration("general", arches=("sm_90", "sm_90a")))
        catalog.register(self._registration("specific", arches=("sm_90a",)))
        registry = catalog.freeze(self._target())
        self.assertEqual(
            registry.resolve_registration(self.schema).implementation_id,
            "specific",
        )

        priority_catalog = WorkloadModelCatalog()
        priority_catalog.register(self._registration("low", priority=0))
        priority_catalog.register(self._registration("high", priority=10))
        priority_registry = priority_catalog.freeze(self._target())
        self.assertEqual(
            priority_registry.resolve_registration(self.schema).implementation_id,
            "high",
        )
        self.assertEqual(
            priority_registry.resolve_registration(
                self.schema, implementation_id="low"
            ).implementation_id,
            "low",
        )

        ambiguous_catalog = WorkloadModelCatalog()
        ambiguous_catalog.register(self._registration("one"))
        ambiguous_catalog.register(self._registration("two"))
        with self.assertRaisesRegex(AmbiguousComponentError, "one.*two"):
            ambiguous_catalog.freeze(self._target()).resolve_registration(self.schema)

    def test_duplicate_and_incompatible_registration_are_explicit(self):
        from tilesight_for_tilelang.workload_models import (
            ComponentNotFoundError,
            WorkloadModelCatalog,
        )

        catalog = WorkloadModelCatalog()
        registration = self._registration("one", arches=("sm_80",))
        catalog.register(registration)
        with self.assertRaisesRegex(ValueError, "already exists"):
            catalog.register(registration)
        with self.assertRaises(ComponentNotFoundError):
            catalog.freeze(self._target()).resolve_registration(self.schema)

    def test_factories_and_entry_points_are_lazy(self):
        from tilesight_for_tilelang.workload_models import (
            ComponentRegistration,
            WorkloadModelCatalog,
        )

        factory_calls = []

        def factory():
            factory_calls.append("called")
            return _Component(self.schema)

        entry = _EntryPoint(
            "wgmma_dependency_chain__v1",
            "test_plugin:registration",
            ComponentRegistration(
                schema_id=self.schema,
                implementation_id="plugin",
                factory=factory,
                supported_fact_schemas=("0.3",),
                target_kinds=("cuda",),
                target_arches=("sm_90a",),
            ),
        )
        catalog = WorkloadModelCatalog()
        catalog.index_entry_points((entry,))
        registry = catalog.freeze(self._target())
        self.assertEqual(entry.loads, 0)
        self.assertEqual(factory_calls, [])
        component = registry.resolve(self.schema)
        self.assertEqual(entry.loads, 1)
        self.assertEqual(factory_calls, ["called"])
        self.assertEqual(component.component_id, self.schema)
        self.assertIs(registry.resolve(self.schema), component)
        self.assertEqual(factory_calls, ["called"])


if __name__ == "__main__":
    unittest.main()
