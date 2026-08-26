from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class _Backend:
    backend_id = "dummy"
    graph_schemas = ("analysis-plan-bundle/0.3",)
    timing_schemas = ("phase-cost/v1",)

    def evaluate(self, bundle, **options):
        return bundle, options


class ModelBackendRegistryTest(unittest.TestCase):
    def test_explicit_backend_is_lazy_and_auditable(self):
        from tilesight_for_tilelang.model_backends import (
            ModelBackendRegistration,
            ModelBackendRegistry,
        )

        calls = []

        def factory():
            calls.append("loaded")
            return _Backend()

        registry = ModelBackendRegistry(
            (ModelBackendRegistration("dummy", "test/v1", factory),)
        )
        self.assertEqual(calls, [])
        backend = registry.resolve("dummy")
        self.assertEqual(calls, ["loaded"])
        self.assertIs(backend, registry.resolve("dummy"))
        self.assertEqual(backend.evaluate("graph", timing="evidence"), ("graph", {"timing": "evidence"}))
        self.assertEqual(len(registry.snapshot_digest), 64)

    def test_equal_priority_backends_are_ambiguous(self):
        from tilesight_for_tilelang.model_backends import (
            ModelBackendRegistration,
            ModelBackendRegistry,
        )

        registry = ModelBackendRegistry(
            (
                ModelBackendRegistration("dummy", "one", _Backend),
                ModelBackendRegistration("dummy", "two", _Backend),
            )
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            registry.resolve("dummy")
        self.assertIsInstance(
            registry.resolve("dummy", implementation_id="one"),
            _Backend,
        )

    def test_default_tilesight_backend_is_discovered_without_importing_solver(self):
        from tilesight_for_tilelang.model_backends import default_model_backend_registry

        backend = default_model_backend_registry().resolve("tilesight")
        self.assertEqual(backend.backend_id, "tilesight")
        self.assertIn("analysis-plan-bundle/0.3", backend.graph_schemas)


if __name__ == "__main__":
    unittest.main()
