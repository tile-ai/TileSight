from __future__ import annotations

import inspect
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from tilesight_for_tilelang._tileops.entry_provider import (
    SUPPORTED_TILEOPS_REVISION,
    TileOpsEntryProviderV1,
    encode_entry_resolution,
    validate_encoded_entry_candidate,
    validate_entry_resolution,
)
from tools.build_tileops_scan_candidate_r1 import build_candidate
from tools.tileops_scan_r0 import compare_baselines, validate_candidate_snapshot

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "docs" / "manifests"


def _primfunc(name: str = "main", script: str = "@T.prim_func\ndef main(): pass"):
    primfunc_type = type(
        "PrimFunc",
        (),
        {
            "script": lambda self: script,
        },
    )
    value = primfunc_type()
    value.attrs = {"global_symbol": name}
    return value


class _Builder:
    def __init__(self, function, result):
        self.signature = inspect.signature(function)
        self.result = result
        self.calls = []

    def get_tir(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        return self.result


class _Kernel:
    def __init__(self, builder, config):
        self.kernel = builder
        self.config = config
        self.dtype = "float16"
        self.M = 128


def _provider() -> TileOpsEntryProviderV1:
    return TileOpsEntryProviderV1(tileops_revision=SUPPORTED_TILEOPS_REVISION)


def test_signature_projection_uses_versioned_aliases_once() -> None:
    def signature(threads_arg, npt_arg):
        pass

    builder = _Builder(signature, _primfunc())
    kernel = _Kernel(
        builder,
        {"threads": 128, "num_per_thread": 4, "unused": "ignored"},
    )
    resolution = _provider().resolve(kernel)
    assert resolution.status == "single"
    assert builder.calls == [{"threads_arg": 128, "npt_arg": 4}]
    candidate = resolution.candidates[0]
    assert candidate.builder_kwargs == {"threads_arg": 128, "npt_arg": 4}
    assert candidate.concrete_specialization_id.startswith("tks1:")
    evidence = candidate.evidence[0]
    assert evidence.details["parameter_sources"] == {
        "threads_arg": "threads",
        "npt_arg": "num_per_thread",
    }
    assert evidence.details["ignored_config_keys"] == ["unused"]


def test_encoded_candidate_replays_stable_and_occurrence_identities() -> None:
    def signature(threads_arg):
        pass

    resolution = _provider().resolve(
        _Kernel(_Builder(signature, _primfunc()), {"threads": 128}),
        discovering_op="test.Op",
        launch_group_id="launch:test",
    )
    candidate = encode_entry_resolution(resolution)["candidates"][0]
    assert (
        validate_encoded_entry_candidate(
            candidate,
            discovering_op="test.Op",
            launch_group_id="launch:test",
        )
        == []
    )
    forged_surface = deepcopy(candidate)
    forged_surface["source_surface_id"] = "forged.surface"
    forged_surface["identity_payload"]["source_surface_id"] = "forged.surface"
    for evidence in forged_surface["evidence"]:
        evidence["source_surface_id"] = "forged.surface"
    assert "encoded candidate stable specialization identity drifted" in (
        validate_encoded_entry_candidate(
            forged_surface,
            discovering_op="test.Op",
            launch_group_id="launch:test",
        )
    )
    forged_entry = deepcopy(candidate)
    forged_entry["entry_id"] = "tke1:" + "0" * 64
    assert "encoded candidate entry identity drifted" in (
        validate_encoded_entry_candidate(
            forged_entry,
            discovering_op="test.Op",
            launch_group_id="launch:test",
        )
    )


def test_signature_projection_drops_stale_tile_n_without_class_routing() -> None:
    def signature(block_m, threads):
        pass

    builder = _Builder(signature, _primfunc())
    resolution = _provider().resolve(
        _Kernel(builder, {"block_m": 16, "threads": 256, "tile_n": 0})
    )
    assert resolution.status == "single"
    assert builder.calls == [{"block_m": 16, "threads": 256}]
    evidence = resolution.candidates[0].evidence[0]
    assert evidence.details["ignored_config_keys"] == ["tile_n"]


def test_missing_required_parameter_is_opaque_and_never_calls_builder() -> None:
    def signature(tile_n):
        pass

    builder = _Builder(signature, _primfunc())
    resolution = _provider().resolve(_Kernel(builder, {"threads": 128}))
    assert resolution.status == "opaque"
    assert resolution.candidates == ()
    assert builder.calls == []
    assert resolution.diagnostics[0].code == "TILEOPS_ENTRY_SPECIALIZATION_INCOMPLETE"


def test_materialized_module_splits_into_independent_candidates() -> None:
    class GlobalVar:
        def __init__(self, name):
            self.name_hint = name

    class Module:
        def __init__(self):
            self.functions = {
                GlobalVar("second"): _primfunc("second", "second-script"),
                GlobalVar("first"): _primfunc("first", "first-script"),
            }

    kernel = _Kernel(Module(), {})
    resolution = _provider().resolve(kernel, launch_group_id="launch:1")
    assert resolution.status == "multi_separable"
    assert [
        item.identity_payload["tir_global_symbol"] for item in resolution.candidates
    ] == [
        "first",
        "second",
    ]
    assert [item.execution_ordinal for item in resolution.candidates] == [0, 1]
    assert all(item.launch_group_id == "launch:1" for item in resolution.candidates)
    assert len({item.concrete_specialization_id for item in resolution.candidates}) == 2


def test_absent_entry_surface_is_explicit_opaque_not_failure() -> None:
    class NoEntry:
        def __init__(self):
            self.config = {"threads": 128}

    resolution = _provider().resolve(NoEntry())
    assert resolution.status == "opaque"
    assert resolution.diagnostics[0].code == "TILEOPS_ENTRY_SURFACE_OPAQUE"


def test_revision_mismatch_is_stable_provider_boundary_failure() -> None:
    provider = TileOpsEntryProviderV1(tileops_revision="different")
    resolution = provider.resolve(_Kernel(_primfunc(), {}))
    assert resolution.status == "failed"
    diagnostic = resolution.diagnostics[0]
    assert diagnostic.code == "TILEOPS_ENTRY_PROVIDER_REVISION_MISMATCH"
    assert diagnostic.boundary == "tileops.entry_provider.v1"


def test_identity_captures_runtime_shape_not_tensor_contents() -> None:
    def signature(threads=128):
        pass

    class Tensor:
        shape = (4, 8)
        dtype = "float16"
        device = "cuda:0"

        def stride(self):
            return (8, 1)

    left = _provider().resolve(
        _Kernel(_Builder(signature, _primfunc()), {}), call_args=(Tensor(),)
    )
    right = _provider().resolve(
        _Kernel(_Builder(signature, _primfunc()), {}), call_args=(Tensor(),)
    )
    assert left.candidates[0].concrete_specialization_id == (
        right.candidates[0].concrete_specialization_id
    )
    runtime = left.candidates[0].identity_payload[
        "normalized_runtime_selection_parameters"
    ]
    assert runtime["positional"][0] == {
        "kind": "tensor",
        "shape": [4, 8],
        "dtype": "float16",
        "device": "cuda:0",
        "strides": [8, 1],
    }


def test_materialization_exception_is_failed_with_typed_evidence() -> None:
    def signature(threads):
        pass

    class Broken(_Builder):
        def get_tir(self, **kwargs):
            self.calls.append(kwargs)
            raise RuntimeError("broken")

    builder = Broken(signature, None)
    resolution = _provider().resolve(_Kernel(builder, {"threads": 128}))
    assert resolution.status == "failed"
    assert resolution.diagnostics[0].code == "TILEOPS_ENTRY_MATERIALIZATION_FAILED"


def test_opaque_runtime_identity_is_rejected_before_stable_id() -> None:
    def signature(threads=128):
        pass

    class Opaque:
        pass

    resolution = _provider().resolve(
        _Kernel(_Builder(signature, _primfunc()), {}), call_args=(Opaque(),)
    )
    assert resolution.status == "opaque"
    assert resolution.candidates == ()
    assert resolution.diagnostics[0].code == "TILEOPS_ENTRY_IDENTITY_INCOMPLETE"


def test_resolution_codec_omits_live_objects_and_enforces_postconditions() -> None:
    def signature(threads=128):
        pass

    resolution = _provider().resolve(_Kernel(_Builder(signature, _primfunc()), {}))
    assert validate_entry_resolution(resolution) == []
    payload = encode_entry_resolution(resolution)
    assert "prim_func" not in payload["candidates"][0]
    assert "builder" not in payload["candidates"][0]
    forged = replace(resolution, status="multi_separable")
    assert "multi_separable entry resolution must contain at least two candidates" in (
        validate_entry_resolution(forged)
    )


def test_named_sequence_construction_value_is_exactly_normalized() -> None:
    class Shape(tuple):
        pass

    def signature(threads=128):
        pass

    kernel = _Kernel(_Builder(signature, _primfunc()), {})
    kernel.out_shape = Shape((4, 8))
    resolution = _provider().resolve(kernel)
    assert resolution.status == "single"
    assert resolution.candidates[0].identity_payload[
        "normalized_construction_parameters"
    ]["out_shape"] == {
        "kind": "sequence",
        "type": f"{Shape.__module__}.{Shape.__qualname__}",
        "items": [4, 8],
    }


def test_private_materialized_single_surface_is_resolved_structurally() -> None:
    def signature(threads=128):
        pass

    class PrivateKernel:
        def __init__(self):
            self.config = {}
            self._kernel_fn = _Builder(signature, _primfunc())

        def forward(self, value):
            return self._kernel_fn(value)

    resolution = _provider().resolve(PrivateKernel())
    assert resolution.status == "single"
    assert resolution.candidates[0].source_surface_id.endswith("._kernel_fn.V1")


def test_multiple_private_surfaces_require_proved_forward_order() -> None:
    def signature(threads=128):
        pass

    class OrderedKernel:
        def __init__(self):
            self.config = {}
            self._load_fn = _Builder(signature, _primfunc("load", "load"))
            self._compute_fn = _Builder(signature, _primfunc("compute", "compute"))

        def forward(self, value):
            loaded = self._load_fn(value)
            return self._compute_fn(loaded)

    resolution = _provider().resolve(OrderedKernel())
    assert resolution.status == "multi_separable"
    assert [item.execution_ordinal for item in resolution.candidates] == [0, 1]
    assert resolution.candidates[0].source_surface_id.endswith("._load_fn.V1")
    assert resolution.candidates[1].source_surface_id.endswith("._compute_fn.V1")

    class UnorderedKernel(OrderedKernel):
        def forward(self, value):
            return value

    unresolved = _provider().resolve(UnorderedKernel())
    assert unresolved.status == "multi_inseparable"
    assert unresolved.diagnostics[0].code == "TILEOPS_ENTRY_MULTI_INSEPARABLE"


def test_versioned_split_surface_selection_uses_runtime_predicate() -> None:
    def signature(threads=128):
        pass

    class ConditionalKernel:
        def __init__(self):
            self.config = {"num_split": 4, "block_N": 64}
            self.no_split_jit = _Builder(signature, _primfunc("short", "short"))
            self.split_jit = _Builder(signature, _primfunc("long", "long"))
            self.kernel = self.split_jit

        def forward(self, q, k, v, real_seqlen_kv):
            return q, k, v, real_seqlen_kv

    short = _provider().resolve(ConditionalKernel(), call_args=(None, None, None, 128))
    long = _provider().resolve(ConditionalKernel(), call_args=(None, None, None, 512))
    assert short.status == long.status == "single"
    assert short.candidates[0].source_surface_id.endswith(".no_split_jit.V1")
    assert long.candidates[0].source_surface_id.endswith(".split_jit.V1")
    assert short.candidates[0].evidence[-1].details["threshold"] == 256


def test_versioned_unmaterialized_catalog_distinguishes_dynamic_and_multi() -> None:
    def make_kernel(module: str, name: str):
        owner = type(name, (), {"__init__": lambda self: setattr(self, "config", {})})
        owner.__module__ = module
        return owner()

    dynamic = make_kernel("tileops.kernels.norm.rms_norm", "RMSNormKernel")
    multi = make_kernel("tileops.kernels.deltanet.deltanet_fwd", "DeltaNetFwdKernel")
    dynamic_resolution = _provider().resolve(dynamic)
    multi_resolution = _provider().resolve(multi)
    assert dynamic_resolution.status == "opaque"
    assert dynamic_resolution.diagnostics[0].code == (
        "TILEOPS_ENTRY_DYNAMIC_FACTORY_UNMATERIALIZED"
    )
    assert multi_resolution.status == "multi_inseparable"
    assert multi_resolution.diagnostics[0].code == "TILEOPS_ENTRY_MULTI_INSEPARABLE"
    assert multi_resolution.diagnostics[0].details["source_surfaces"] == (
        "fused_prepare_compute_w_u_tl",
        "_h_recurrence_tl",
        "_output_o_tl",
    )


def test_private_provider_is_not_exported_from_public_package() -> None:
    import tilesight_for_tilelang

    assert not hasattr(tilesight_for_tilelang, "TileOpsEntryProviderV1")


def test_real_r1_observation_and_transition_close_frozen_denominators() -> None:
    observation = json.loads(
        (MANIFESTS / "tileops-entry-provider-observation-r1.json").read_text()
    )
    stability = json.loads(
        (MANIFESTS / "tileops-entry-provider-stability-r1.json").read_text()
    )
    transition = json.loads(
        (MANIFESTS / "tileops-entry-transition-r1.json").read_text()
    )
    assert observation["record_count"] == 191
    assert observation["unique_kernel_class_count"] == 191
    assert observation["status_counts"] == {
        "single": 172,
        "multi_separable": 2,
        "multi_inseparable": 6,
        "opaque": 11,
    }
    assert stability["status"] == "passed"
    assert stability["cross_process_identity_drift"] == []
    assert stability["stable_specialization_id_count"] == 177
    assert transition["status"] == "passed"
    assert transition["legacy_unavailable_count"] == 28
    assert transition["closed_row_count"] == 28
    assert transition["r1_disposition_counts"] == {
        "single": 9,
        "multi_separable": 2,
        "multi_inseparable": 6,
        "opaque": 11,
    }


def test_r1_candidate_is_deterministic_and_split_aware() -> None:
    baseline = json.loads((MANIFESTS / "tileops-scan-baseline-r0.json").read_text())
    observation = json.loads(
        (MANIFESTS / "tileops-entry-provider-observation-r1.json").read_text()
    )
    published = json.loads((MANIFESTS / "tileops-scan-candidate-r1.json").read_text())
    rebuilt = build_candidate(baseline, observation, manifest_dir=MANIFESTS)
    assert rebuilt == published
    assert validate_candidate_snapshot(rebuilt, manifest_dir=MANIFESTS) == []
    assert rebuilt["payload"]["row_count"] == 234
    assert len(rebuilt["payload"]["identity_promotions"]) == 177
    delta = compare_baselines(baseline, rebuilt)
    assert len(delta["missing_lineage_ids"]) == 2
    assert len(delta["added_lineage_ids"]) == 5
    assert len(delta["added_specialization_ids"]) == 177
    assert delta["unclassified_payload_deltas"] == []
