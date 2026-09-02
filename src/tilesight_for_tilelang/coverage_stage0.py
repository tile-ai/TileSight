"""Build the frozen TileOps Stage-0 coverage baseline from scan evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite, isnan
from typing import Any

from .contracts import content_digest
from .coverage_contracts import (
    CANONICAL_NATIVE_ROOT_POLICY_DIGEST,
    CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
    KERNEL_LATENCY_CONTRACT,
    PERIODIC_WITNESS_CONTRACT,
    AdapterHardFailureOccurrence,
    CompiledKernelKey,
    EntryAttemptKey,
    EntryDisposition,
    EntryDispositionRecord,
    LaunchCardinalityRecord,
    LaunchDisposition,
    LaunchProjectionOwnerKind,
    LaunchProjectionRecord,
    LoweringRequestKey,
    RequestSubjectResolution,
    SemanticOccurrenceOwnerRecord,
    Stage0Baseline,
    Stage0EnvironmentIdentity,
    Stage0GeneratorIdentity,
    SubjectOccurrenceKind,
    SubjectOccurrenceRecord,
    SubjectResolutionStatus,
    actual_subject_digest,
    periodic_selector_policy_digest,
)

REVIEWED_MULTI_LAUNCH_RULE_ID = "TILEOPS.LAUNCH.REVIEWED_MULTI.V1"
LAUNCH_PROJECTOR_ID = "tilelang.tirx.repeated-block-binding-domain.v1"


def project_repeated_block_binding_domains(
    block_axes: Sequence[Mapping[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Partition ordered block axes at the first repeated binding tag.

    This is the sole executable definition of ``LAUNCH_PROJECTOR_ID``.  Both
    Stage-0 capture validation and later deltas reuse it so a serialized
    ``topology_kind`` can never become launch authority by itself.
    """

    if not block_axes:
        raise ValueError("launch projection requires ordered block axes")
    domains: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for raw_axis in block_axes:
        if not isinstance(raw_axis, Mapping):
            raise TypeError("launch block axis must be a mapping")
        axis = {str(key): value for key, value in raw_axis.items()}
        binding_tag = axis.get("binding_tag")
        if type(binding_tag) is not str or not binding_tag.startswith("blockIdx."):
            raise ValueError("launch block axis has an invalid binding tag")
        if binding_tag in seen_tags:
            domains.append(current)
            current = []
            seen_tags = set()
        current.append(axis)
        seen_tags.add(binding_tag)
    if current:
        domains.append(current)
    return domains


def entry_provider_catalog_index(
    value: Mapping[str, Any], *, tileops_revision: str
) -> tuple[str, dict[str, Mapping[str, Any]]]:
    """Return the validated Stage-0 entry-provider authority by kernel class."""

    return _entry_catalog(value, tileops_revision=tileops_revision)


def _required_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def _evidence_digest(value: Any) -> str:
    """Normalize legacy non-finite JSON before content addressing evidence."""

    if isinstance(value, Mapping):
        return_value = {
            str(key): _normalized_evidence(item) for key, item in value.items()
        }
        return content_digest(return_value)
    return content_digest(_normalized_evidence(value))


def _normalized_evidence(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalized_evidence(item) for key, item in value.items()}
    if type(value) in {list, tuple}:
        return [_normalized_evidence(item) for item in value]
    if type(value) is float and not isfinite(value):
        return {
            "kind": "nonfinite_float",
            "value": "nan" if isnan(value) else "inf" if value > 0 else "-inf",
        }
    return value


def _diagnostic_class_set(summary: Mapping[str, Any], code: str) -> set[str]:
    groups = _required_mapping(summary.get("diagnostic_groups"), "diagnostic_groups")
    group = _required_mapping(groups.get(code), f"diagnostic group {code}")
    values = group.get("kernel_classes")
    if not isinstance(values, list) or any(type(item) is not str for item in values):
        raise ValueError(f"diagnostic group {code} has no kernel class inventory")
    return set(values)


def _environment_identity(value: Mapping[str, Any]) -> Stage0EnvironmentIdentity:
    if value.get("schema_version") != "tileops-stage0-environment/v1":
        raise ValueError("unsupported Stage-0 environment schema")
    raw = {key: item for key, item in value.items() if key != "schema_version"}
    raw["source_file_digests"] = tuple(
        (str(item[0]), str(item[1])) for item in raw["source_file_digests"]
    )
    return Stage0EnvironmentIdentity(**raw)


def _generator_identity(value: Mapping[str, Any]) -> Stage0GeneratorIdentity:
    if value.get("schema_version") != "tileops-stage0-generator/v1":
        raise ValueError("unsupported Stage-0 generator schema")
    raw = {key: item for key, item in value.items() if key != "schema_version"}
    raw["source_file_digests"] = tuple(
        (str(item[0]), str(item[1])) for item in raw["source_file_digests"]
    )
    return Stage0GeneratorIdentity(**raw)


def _entry_catalog(
    value: Mapping[str, Any], *, tileops_revision: str
) -> tuple[str, dict[str, Mapping[str, Any]]]:
    if value.get("schema_version") != "tileops-entry-provider-observation/v1":
        raise ValueError("unsupported entry-provider catalog snapshot")
    if value.get("provider_revision") != tileops_revision:
        raise ValueError("entry-provider catalog targets another TileOps revision")
    if value.get("pytest_exitstatus") != 0:
        raise ValueError("entry-provider catalog capture did not complete")
    rows = value.get("records")
    if not isinstance(rows, list) or value.get("record_count") != len(rows):
        raise ValueError("entry-provider catalog inventory is invalid")
    by_class: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("entry-provider catalog row must be a mapping")
        kernel_class = row.get("kernel_class")
        if type(kernel_class) is not str or kernel_class in by_class:
            raise ValueError("entry-provider catalog classes must be unique strings")
        resolution = _required_mapping(row.get("resolution"), "entry resolution")
        if resolution.get("provider_id") != "tilesight_for_tilelang.tileops.entry":
            raise ValueError("entry-provider catalog uses an unknown provider")
        if resolution.get("provider_version") != "1.0":
            raise ValueError("entry-provider catalog version drifted")
        by_class[kernel_class] = row
    return _evidence_digest(value), by_class


def _catalog_entry_surface_id(
    *,
    row: Mapping[str, Any],
    entry_surface: str | None,
    specialization: Mapping[str, Any],
    adapter_attempted: bool = True,
) -> str:
    resolution = _required_mapping(row.get("resolution"), "entry resolution")
    candidates = resolution.get("candidates")
    if not isinstance(candidates, list):
        raise TypeError("entry-provider candidates must be a list")
    if entry_surface is None:
        if adapter_attempted and len(candidates) == 1:
            entry_id = candidates[0].get("entry_id")
            if type(entry_id) is str and entry_id.startswith("tke1:"):
                return entry_id
        launch_group_id = row.get("launch_group_id")
        if type(launch_group_id) is not str or not launch_group_id.startswith("tlg1:"):
            raise ValueError("unavailable entry has no catalog launch-group identity")
        return launch_group_id
    matches = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        if candidate.get("builder_kwargs") != dict(specialization):
            continue
        matches.append(candidate)
    if len(matches) > 1 and entry_surface is not None:
        matches = [
            candidate
            for candidate in matches
            if str(candidate.get("source_surface_id")).endswith(f".{entry_surface}.V1")
        ]
    if len(matches) == 1:
        entry_id = matches[0].get("entry_id")
        if type(entry_id) is not str or not entry_id.startswith("tke1:"):
            raise ValueError("entry-provider candidate has an invalid entry ID")
        return entry_id
    raise ValueError("fresh capture does not match exactly one catalog entry surface")


def compiled_semantic_occurrence_key(
    kernel: CompiledKernelKey, kind: str, item: Mapping[str, Any]
) -> str:
    local_id = item.get("id")
    if type(local_id) is not str or not local_id:
        raise ValueError(f"{kind} occurrence has no deterministic local fact id")
    occurrence_ids = item.get("occurrence_ids", ())
    if not isinstance(occurrence_ids, list) or any(
        type(value) is not str or not value for value in occurrence_ids
    ):
        raise ValueError(f"{kind} occurrence has invalid source occurrence ids")
    return content_digest(
        {
            "schema_version": "compiled-semantic-occurrence/v1",
            "compiled_kernel_digest": kernel.digest,
            "kind": kind,
            # Local fact IDs are deterministic within one frozen PrimFunc and
            # unique within their fact namespace.  Source paths make that
            # provenance explicit.  The current semantic ``stable_id`` is not
            # used here because TVM hashes free Vars by process identity.
            "local_fact_id": local_id,
            "source_occurrence_ids": occurrence_ids,
        }
    )


def _without_process_local_stable_ids(value: Any) -> Any:
    """Return the semantic identity projection promised by Stage 0.

    ``stable_id`` remains useful inside one lowering report, but its current
    TVM free-Var fingerprint is not a cross-process contract.  Stage 0 binds
    semantic facts through compiled identity plus deterministic local IDs and
    source occurrence paths, so this derived field must not contaminate the
    source evidence digest.
    """

    if isinstance(value, Mapping):
        return {
            str(key): _without_process_local_stable_ids(item)
            for key, item in value.items()
            if key != "stable_id"
        }
    if isinstance(value, (list, tuple)):
        return [_without_process_local_stable_ids(item) for item in value]
    return value


def _readiness_periodic_descriptors(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, Mapping):
        return []
    reports = value.get("reports")
    if not isinstance(reports, Mapping) or not isinstance(reports.get("$map"), list):
        return []
    result = []
    for entry in reports["$map"]:
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        request_id, report = entry
        if (
            not isinstance(report, Mapping)
            or report.get("requested_scope") != "periodic_dag"
        ):
            continue
        for region_id in report.get("selected_region_ids", ()):
            if type(request_id) is str and type(region_id) is str:
                result.append(
                    {
                        "descriptor_id": f"{request_id}:{region_id}",
                        "region_id": region_id,
                        "readiness_request_id": request_id,
                    }
                )
    return result


def _readiness_full_native_regions(value: Any) -> list[str]:
    if not isinstance(value, Mapping):
        return []
    reports = value.get("reports")
    if not isinstance(reports, Mapping) or not isinstance(reports.get("$map"), list):
        return []
    result = []
    for entry in reports["$map"]:
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        report = entry[1]
        if (
            not isinstance(report, Mapping)
            or report.get("requested_scope") != "full_native"
        ):
            continue
        result.extend(
            item for item in report.get("selected_region_ids", ()) if type(item) is str
        )
    return list(dict.fromkeys(result))


def _readiness_subject_evidence(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        return []
    reports = value.get("reports")
    entries = reports.get("$map") if isinstance(reports, Mapping) else None
    if not isinstance(entries, list):
        return []
    result = []
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        request_id, report = entry
        if not isinstance(report, Mapping):
            continue
        scope = report.get("requested_scope")
        if scope not in {"full_native", "periodic_dag"}:
            continue
        result.append(
            {
                "request_id": request_id,
                "requested_scope": scope,
                "selected_region_ids": list(report.get("selected_region_ids", ())),
            }
        )
    return result


def _capture_identity_evidence(capture: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude logs/timing while retaining every Stage-0 identity input."""

    profiles = []
    for item in capture.get("profile_observations", ()):
        profiles.append(
            {
                "kernel_class": item.get("kernel_class"),
                "disposition": item.get("disposition"),
                "entry_surface": item.get("entry_surface"),
                "specialization": item.get(
                    "entry_specialization", item.get("kernel_config", {})
                ),
                "entry_materialization": item.get("entry_materialization"),
                "semantic_universe": _without_process_local_stable_ids(
                    item.get("stage0_semantic_universe")
                ),
                "semantic_access_audit": _without_process_local_stable_ids(
                    item.get("semantic_access_audit")
                ),
                "request_subject_evidence": _readiness_subject_evidence(
                    item.get("readiness")
                ),
            }
        )
    return {
        "schema_version": "tileops-stage0-capture-identity-projection/v1",
        "profiles": sorted(profiles, key=lambda item: item["kernel_class"]),
    }


def build_stage0_baseline(
    *,
    capture: Mapping[str, Any],
    numeric_summary: Mapping[str, Any],
    calibration_summary: Mapping[str, Any],
    launch_review: Mapping[str, Any],
    environment_manifest: Mapping[str, Any],
    generator_manifest: Mapping[str, Any],
    entry_provider_catalog: Mapping[str, Any],
    tileops_revision: str,
) -> Stage0Baseline:
    """Project scan evidence into the fail-closed Stage-0 identity baseline."""

    if capture.get("schema_version") != "tileops-pytest-kernel-dispatch-observation/v1":
        raise ValueError("unsupported TileOps scan capture schema")
    if capture.get("pytest_exitstatus") != 0:
        raise ValueError("TileOps scan capture did not complete successfully")
    profiles = capture.get("profile_observations")
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("TileOps scan capture has no profile observations")
    classes = [item.get("kernel_class") for item in profiles]
    if any(type(item) is not str or not item for item in classes):
        raise ValueError("profile observation has an invalid kernel class")
    if len(classes) != len(set(classes)):
        raise ValueError(
            "Stage-0 requires exactly one specialization per observed class"
        )
    if capture.get("profile_observation_count") != len(profiles):
        raise ValueError("profile observation count does not match the inventory")
    environment = _environment_identity(environment_manifest)
    generator_identity = _generator_identity(generator_manifest)
    if environment.tileops_revision != tileops_revision:
        raise ValueError("environment manifest targets another TileOps revision")
    if capture.get("stage0_environment_identity_digest") != environment.digest:
        raise ValueError(
            "fresh capture is not bound to the Stage-0 environment identity"
        )
    entry_provider_snapshot_digest, entry_catalog_by_class = _entry_catalog(
        entry_provider_catalog, tileops_revision=tileops_revision
    )
    if set(entry_catalog_by_class) != set(classes):
        raise ValueError(
            "entry-provider catalog and fresh capture class universes differ"
        )

    adapter_hard_classes = _diagnostic_class_set(numeric_summary, "ARTIFACT_INVALID")
    external_classes = _diagnostic_class_set(numeric_summary, "COMPILATION_FAILED")
    legacy_multi_classes = _diagnostic_class_set(
        numeric_summary, "DAG_MULTIPLE_LAUNCH_DOMAINS_UNSUPPORTED"
    )
    if len(adapter_hard_classes) != 13:
        raise ValueError("Stage-0 expected exactly 13 frozen adapter hard failures")
    if external_classes != {"tileops.kernels.bmm.BmmFp8Kernel"}:
        raise ValueError("Stage-0 external failure boundary drifted")
    if len(legacy_multi_classes) != 5:
        raise ValueError("Stage-0 expected exactly five reviewed multi-launch kernels")
    if launch_review.get("schema_version") != "tileops-launch-cardinality-review/v1":
        raise ValueError("unsupported launch-cardinality review schema")
    if launch_review.get("tileops_revision") != tileops_revision:
        raise ValueError("launch-cardinality review targets another TileOps revision")
    if launch_review.get("review_status") != "accepted":
        raise ValueError("launch-cardinality review has not been accepted")
    if launch_review.get("projector_id") != LAUNCH_PROJECTOR_ID:
        raise ValueError("launch-cardinality review uses a foreign projector")
    if launch_review.get("source_capture_identity_digest") != _evidence_digest(
        _capture_identity_evidence(capture)
    ):
        raise ValueError("launch-cardinality review is not bound to this capture")
    review_rows = launch_review.get("reviewed_candidates")
    if not isinstance(review_rows, list):
        raise TypeError("launch-cardinality review inventory must be a list")
    review_by_class = {}
    for row in review_rows:
        if not isinstance(row, Mapping):
            raise TypeError("launch-cardinality review row must be a mapping")
        kernel_class = row.get("kernel_class")
        if type(kernel_class) is not str or kernel_class in review_by_class:
            raise ValueError("launch-cardinality review classes must be unique strings")
        if row.get("disposition") != "reviewed_multi_unsupported":
            raise ValueError("launch review row has an unsupported disposition")
        if type(row.get("compiled_kernel_digest")) is not str:
            raise ValueError("launch review row lacks compiled-kernel identity")
        if type(row.get("primfunc_digest")) is not str:
            raise ValueError("launch review row lacks PrimFunc identity")
        review_by_class[kernel_class] = row

    hard_failure_rows = [
        item
        for item in numeric_summary.get("hard_failures", ())
        if isinstance(item, Mapping) and item.get("code") == "ARTIFACT_INVALID"
    ]
    if len(hard_failure_rows) != 13:
        raise ValueError("Stage-0 requires exactly 13 adapter hard-failure occurrences")
    hard_failure_by_class = {item["kernel_class"]: item for item in hard_failure_rows}
    if set(hard_failure_by_class) != adapter_hard_classes:
        raise ValueError("adapter hard-failure rows and diagnostic group disagree")
    conflict_group = _required_mapping(
        calibration_summary.get("cost_closed_result_contract_failure"),
        "cost-closed result conflict group",
    )
    conflict_classes_raw = conflict_group.get("kernel_classes")
    if not isinstance(conflict_classes_raw, list) or any(
        type(item) is not str for item in conflict_classes_raw
    ):
        raise ValueError("cost-closed result conflict inventory is invalid")
    conflict_classes = set(conflict_classes_raw)
    if len(conflict_classes) != 19:
        raise ValueError("Stage-0 expected exactly 19 cost-closed result conflicts")

    entries: list[EntryDispositionRecord] = []
    requests: list[LoweringRequestKey] = []
    launches: list[LaunchCardinalityRecord] = []
    subject_resolutions: list[RequestSubjectResolution] = []
    subject_occurrences: list[SubjectOccurrenceRecord] = []
    semantic_occurrence_owners: list[SemanticOccurrenceOwnerRecord] = []
    compiled_by_class: dict[str, CompiledKernelKey] = {}
    attempt_by_class: dict[str, EntryAttemptKey] = {}
    product_by_class: dict[str, LoweringRequestKey] = {}
    call_keys: set[str] = set()
    access_keys: set[str] = set()
    effect_keys: set[str] = set()
    unconsumed_keys: set[str] = set()
    owner_kernel: dict[str, CompiledKernelKey] = {}
    hard_failures: list[AdapterHardFailureOccurrence] = []

    for profile in sorted(profiles, key=lambda item: item["kernel_class"]):
        kernel_class = profile["kernel_class"]
        specialization = profile.get(
            "entry_specialization", profile.get("kernel_config", {})
        )
        if not isinstance(specialization, Mapping):
            raise TypeError(f"{kernel_class}: specialization must be a mapping")
        materialization = profile.get("entry_materialization")
        if not isinstance(materialization, Mapping):
            raise TypeError(
                f"{kernel_class}: fresh Stage-0 capture lacks materialization evidence"
            )
        status = materialization.get("status")
        attempt = EntryAttemptKey(
            tileops_revision=tileops_revision,
            entry_surface_id=_catalog_entry_surface_id(
                row=entry_catalog_by_class[kernel_class],
                entry_surface=(
                    profile.get("entry_surface")
                    if status == "concrete_primfunc"
                    else None
                ),
                specialization=specialization,
                adapter_attempted=status != "entry_provider_unavailable",
            ),
            kernel_class=kernel_class,
            specialization_digest=content_digest(dict(specialization)),
        )
        attempt_by_class[kernel_class] = attempt
        compiled = None
        if status == "concrete_primfunc":
            compiled = CompiledKernelKey(
                entry_attempt=attempt,
                primfunc_symbol=str(materialization["primfunc_symbol"]),
                primfunc_digest=str(materialization["primfunc_digest"]),
            )
            compiled_by_class[kernel_class] = compiled

        if status == "entry_provider_unavailable":
            disposition = EntryDisposition.ENTRY_PROVIDER_UNAVAILABLE
            adapter_attempted = False
        elif status == "adapter_entry_failed":
            disposition = EntryDisposition.ADAPTER_ENTRY_FAILED
            adapter_attempted = True
        elif status == "concrete_primfunc" and kernel_class in external_classes:
            disposition = EntryDisposition.EXTERNAL_LOWERING_FAILED
            adapter_attempted = True
        elif status == "concrete_primfunc":
            disposition = EntryDisposition.CONCRETE_PRIMFUNC
            adapter_attempted = True
        else:
            raise ValueError(
                f"{kernel_class}: unknown entry materialization status {status!r}"
            )
        entries.append(
            EntryDispositionRecord(
                attempt=attempt,
                disposition=disposition,
                adapter_attempted=adapter_attempted,
                compiled=compiled,
                diagnostic_code=(
                    "COMPILATION_FAILED"
                    if disposition is EntryDisposition.EXTERNAL_LOWERING_FAILED
                    else materialization.get("diagnostic_code")
                ),
                diagnostic_boundary=(
                    "tilelang.compile"
                    if disposition is EntryDisposition.EXTERNAL_LOWERING_FAILED
                    else materialization.get("diagnostic_boundary")
                ),
            )
        )
        failure_row = hard_failure_by_class.get(kernel_class)
        if failure_row is not None:
            stage = str(failure_row["stage"])
            expected_compiled = compiled if stage == "semantic" else None
            stage_rows = [
                item
                for item in profile.get("stages", ())
                if isinstance(item, Mapping)
                and item.get("stage") == stage
                and item.get("status") == "failed"
            ]
            diagnostics = [
                diagnostic
                for item in stage_rows
                for diagnostic in item.get("diagnostics", ())
                if isinstance(diagnostic, Mapping)
            ]
            if len(diagnostics) != 1:
                raise ValueError(
                    f"{kernel_class}: hard failure occurrence is not unique"
                )
            diagnostic = diagnostics[0]
            details = _required_mapping(
                diagnostic.get("details"), f"{kernel_class} hard failure details"
            )
            for field, observed in (
                ("code", diagnostic.get("code")),
                ("message", diagnostic.get("message")),
                ("exception_type", details.get("exception_type")),
                ("exception_message", details.get("exception_message")),
            ):
                if failure_row.get(field) != observed:
                    raise ValueError(
                        f"{kernel_class}: hard failure {field} evidence drifted"
                    )
            hard_failures.append(
                AdapterHardFailureOccurrence(
                    attempt=attempt,
                    compiled=expected_compiled,
                    stage=stage,
                    code=str(failure_row["code"]),
                    boundary=str(diagnostic["boundary"]),
                    subject_key=f"stage:{stage}",
                    message=str(failure_row["message"]),
                    exception_type=str(failure_row["exception_type"]),
                    exception_message=str(failure_row["exception_message"]),
                    evidence_digest=_evidence_digest(failure_row),
                )
            )
        if compiled is None:
            continue

        product = LoweringRequestKey.build(
            kernel=compiled,
            contract_id=KERNEL_LATENCY_CONTRACT.contract_id,
            contract_version=KERNEL_LATENCY_CONTRACT.version,
            subject_selector_key=CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
            selector_policy_contract_digest=CANONICAL_NATIVE_ROOT_POLICY_DIGEST,
        )
        product_by_class[kernel_class] = product
        requests.append(product)
        owner_kernel[product.digest] = compiled

        launch_evidence = _required_mapping(
            materialization.get("tir_launch_evidence"),
            f"{kernel_class} TIR launch evidence",
        )
        if launch_evidence.get("status") != "complete":
            raise ValueError(f"{kernel_class}: launch evidence is not complete")
        axes = launch_evidence.get("block_axes")
        domains = launch_evidence.get("launch_domains")
        if (
            not isinstance(axes, list)
            or not axes
            or not isinstance(domains, list)
            or not domains
            or any(not isinstance(item, list) or not item for item in domains)
        ):
            raise TypeError(f"{kernel_class}: launch block-axis inventory is invalid")
        flattened = [axis for domain in domains for axis in domain]
        if flattened != axes:
            raise ValueError(
                f"{kernel_class}: launch domains do not partition block axes"
            )
        if domains != project_repeated_block_binding_domains(axes):
            raise ValueError(
                f"{kernel_class}: launch domains contradict the formal projector"
            )
        for domain in domains:
            tags = [axis.get("binding_tag") for axis in domain]
            if any(type(tag) is not str or not tag for tag in tags):
                raise ValueError(
                    f"{kernel_class}: launch domain has an invalid binding tag"
                )
            if len(tags) != len(set(tags)):
                raise ValueError(f"{kernel_class}: launch domain repeats a binding tag")
        is_multi = len(domains) > 1
        expected_topology = "review_candidate_multi" if is_multi else "single_candidate"
        if launch_evidence.get("topology_kind") != expected_topology:
            raise ValueError(f"{kernel_class}: launch topology kind is inconsistent")
        if is_multi:
            review = review_by_class.get(kernel_class)
            if review is None:
                raise ValueError(
                    f"{kernel_class}: structural multi-launch candidate is not reviewed"
                )
            signature = content_digest({"block_axes": axes, "launch_domains": domains})
            if review.get("launch_signature_digest") != signature:
                raise ValueError(f"{kernel_class}: reviewed launch evidence is stale")
            if review.get("compiled_kernel_digest") != compiled.digest:
                raise ValueError(
                    f"{kernel_class}: launch review binds another compiled kernel"
                )
            if review.get("primfunc_digest") != compiled.primfunc_digest:
                raise ValueError(
                    f"{kernel_class}: launch review binds another PrimFunc"
                )
            domain_ids = tuple(
                "launch-domain:" + content_digest(item)[:24] for item in domains
            )
            launch_disposition = LaunchDisposition.REVIEWED_MULTI_UNSUPPORTED
            review_rule_id = REVIEWED_MULTI_LAUNCH_RULE_ID
        else:
            domain_ids = ("launch-domain:canonical-native-root",)
            launch_disposition = LaunchDisposition.SINGLE
            review_rule_id = None
        launches.append(
            LaunchCardinalityRecord(
                kernel=compiled,
                disposition=launch_disposition,
                launch_domain_ids=domain_ids,
                evidence_digest=content_digest(
                    {
                        "tir_launch_evidence": launch_evidence,
                        "review": review_by_class.get(kernel_class),
                    }
                ),
                review_rule_id=review_rule_id,
            )
        )

        universe = profile.get("stage0_semantic_universe")
        native_roots = (
            list(universe.get("native_root_region_ids", ()))
            if isinstance(universe, Mapping)
            else []
        )
        if not native_roots:
            native_roots = _readiness_full_native_regions(profile.get("readiness"))
        native_subject_keys = tuple(f"region:{region_id}" for region_id in native_roots)
        native_occurrences = tuple(
            SubjectOccurrenceRecord(
                kernel=compiled,
                kind=SubjectOccurrenceKind.NATIVE_REGION,
                subject_key=key,
                region_id=region_id,
                descriptor_id=None,
                evidence_digest=content_digest(
                    {
                        "schema_version": "request-subject-occurrence/v1",
                        "compiled_kernel_digest": compiled.digest,
                        "kind": SubjectOccurrenceKind.NATIVE_REGION.value,
                        "subject_key": key,
                        "region_id": region_id,
                        "descriptor_id": None,
                    }
                ),
            )
            for key, region_id in zip(native_subject_keys, native_roots, strict=True)
        )
        subject_occurrences.extend(native_occurrences)
        native_subjects = tuple(
            actual_subject_digest(product, key) for key in native_subject_keys
        )
        if is_multi:
            resolution_status = SubjectResolutionStatus.REVIEWED_MULTI_UNSUPPORTED
        elif len(native_subjects) == 1:
            resolution_status = SubjectResolutionStatus.RESOLVED
        elif not native_subjects:
            resolution_status = SubjectResolutionStatus.UNRESOLVED
        else:
            resolution_status = SubjectResolutionStatus.AMBIGUOUS
        subject_resolutions.append(
            RequestSubjectResolution(
                request=product,
                status=resolution_status,
                actual_subject_keys=native_subject_keys,
                occurrence_evidence_digests=tuple(
                    item.evidence_digest for item in native_occurrences
                ),
                actual_subject_digests=native_subjects,
                evidence_digest=content_digest(
                    {
                        "schema_version": "request-subject-resolution-evidence/v1",
                        "request_digest": product.digest,
                        "status": resolution_status.value,
                        "actual_subject_keys": list(native_subject_keys),
                        "occurrence_evidence_digests": [
                            item.evidence_digest for item in native_occurrences
                        ],
                    }
                ),
            )
        )
        if not isinstance(universe, Mapping) or universe.get("status") != "complete":
            if kernel_class not in adapter_hard_classes:
                raise ValueError(
                    f"{kernel_class}: semantic universe evidence is missing"
                )
            continue
        local_access_keys: dict[str, str] = {}
        for call in universe.get("calls", ()):
            key = compiled_semantic_occurrence_key(compiled, "call", call)
            call_keys.add(key)
            owner_kernel[key] = compiled
            semantic_occurrence_owners.append(
                SemanticOccurrenceOwnerRecord(
                    kernel=compiled,
                    kind=LaunchProjectionOwnerKind.CALL_OCCURRENCE,
                    occurrence_digest=key,
                    local_occurrence_id=str(call["id"]),
                    source_occurrence_ids=tuple(call.get("occurrence_ids", ())),
                )
            )
        for access in universe.get("accesses", ()):
            key = compiled_semantic_occurrence_key(compiled, "access", access)
            access_keys.add(key)
            owner_kernel[key] = compiled
            semantic_occurrence_owners.append(
                SemanticOccurrenceOwnerRecord(
                    kernel=compiled,
                    kind=LaunchProjectionOwnerKind.ACCESS_OCCURRENCE,
                    occurrence_digest=key,
                    local_occurrence_id=str(access["id"]),
                    source_occurrence_ids=tuple(access.get("occurrence_ids", ())),
                )
            )
            local_id = access.get("id")
            if type(local_id) is str:
                local_access_keys[local_id] = key
        access_audit = profile.get("semantic_access_audit")
        if (
            not isinstance(access_audit, Mapping)
            or access_audit.get("status") != "complete"
        ):
            raise ValueError(
                f"{kernel_class}: semantic access consumption audit is missing"
            )
        for operation in access_audit.get("operations", ()):
            operation_id = operation.get("operation_id")
            if type(operation_id) is not str or not operation_id:
                raise ValueError(
                    f"{kernel_class}: semantic operation has no stable local ID"
                )
            effect_key = content_digest(
                {
                    "schema_version": "compiled-semantic-effect-occurrence/v1",
                    "compiled_kernel_digest": compiled.digest,
                    "operation_id": operation_id,
                }
            )
            effect_keys.add(effect_key)
            owner_kernel[effect_key] = compiled
            semantic_occurrence_owners.append(
                SemanticOccurrenceOwnerRecord(
                    kernel=compiled,
                    kind=LaunchProjectionOwnerKind.EFFECT_OCCURRENCE,
                    occurrence_digest=effect_key,
                    local_occurrence_id=operation_id,
                    source_occurrence_ids=(),
                )
            )
            if operation.get("is_explicit_transfer"):
                continue
            for access in operation.get("accesses", ()):
                access_id = access.get("access_id")
                if access_id in local_access_keys:
                    unconsumed_keys.add(local_access_keys[access_id])
        periodic_descriptors = list(universe.get("periodic_descriptors", ()))
        if not periodic_descriptors:
            periodic_descriptors = _readiness_periodic_descriptors(
                profile.get("readiness")
            )
        for descriptor in periodic_descriptors:
            selector_key = (
                f"periodic:{descriptor['descriptor_id']}:{descriptor['region_id']}"
            )
            periodic_request = LoweringRequestKey.build(
                kernel=compiled,
                contract_id=PERIODIC_WITNESS_CONTRACT.contract_id,
                contract_version=PERIODIC_WITNESS_CONTRACT.version,
                subject_selector_key=selector_key,
                selector_policy_contract_digest=periodic_selector_policy_digest(
                    compiled, selector_key
                ),
            )
            requests.append(periodic_request)
            owner_kernel[periodic_request.digest] = compiled
            periodic_occurrence = SubjectOccurrenceRecord(
                kernel=compiled,
                kind=SubjectOccurrenceKind.PERIODIC_REGION,
                subject_key=selector_key,
                region_id=str(descriptor["region_id"]),
                descriptor_id=str(descriptor["descriptor_id"]),
                evidence_digest=content_digest(
                    {
                        "schema_version": "request-subject-occurrence/v1",
                        "compiled_kernel_digest": compiled.digest,
                        "kind": SubjectOccurrenceKind.PERIODIC_REGION.value,
                        "subject_key": selector_key,
                        "region_id": descriptor["region_id"],
                        "descriptor_id": descriptor["descriptor_id"],
                    }
                ),
            )
            subject_occurrences.append(periodic_occurrence)
            subject_resolutions.append(
                RequestSubjectResolution(
                    request=periodic_request,
                    status=SubjectResolutionStatus.RESOLVED,
                    actual_subject_keys=(selector_key,),
                    occurrence_evidence_digests=(periodic_occurrence.evidence_digest,),
                    actual_subject_digests=(
                        actual_subject_digest(periodic_request, selector_key),
                    ),
                    evidence_digest=content_digest(
                        {
                            "schema_version": "request-subject-resolution-evidence/v1",
                            "request_digest": periodic_request.digest,
                            "status": SubjectResolutionStatus.RESOLVED.value,
                            "actual_subject_keys": [selector_key],
                            "occurrence_evidence_digests": [
                                periodic_occurrence.evidence_digest
                            ],
                        }
                    ),
                )
            )

    observed_classes = set(classes)
    for label, expected in (
        ("adapter hard failure", adapter_hard_classes),
        ("external failure", external_classes),
        ("reviewed multi-launch", legacy_multi_classes),
        ("cost-closed result conflict", conflict_classes),
    ):
        foreign = expected - observed_classes
        if foreign:
            raise ValueError(
                f"{label} inventory contains unobserved classes: {sorted(foreign)}"
            )
    missing_hard_attempts = adapter_hard_classes - set(attempt_by_class)
    if missing_hard_attempts:
        raise ValueError("adapter hard-failure attempt identity is incomplete")
    missing_conflict_requests = conflict_classes - set(product_by_class)
    if missing_conflict_requests:
        raise ValueError("cost-closed conflict request identity is incomplete")
    observed_multi_classes = {
        item.kernel.entry_attempt.kernel_class
        for item in launches
        if item.disposition is LaunchDisposition.REVIEWED_MULTI_UNSUPPORTED
    }
    if not legacy_multi_classes <= observed_multi_classes:
        raise ValueError("a previously reviewed multi-launch boundary disappeared")
    if set(review_by_class) != observed_multi_classes:
        raise ValueError("launch review contains a non-candidate or misses a candidate")

    launch_by_kernel = {item.kernel.digest: item for item in launches}
    launch_projections = []
    request_digests = {item.digest for item in requests}
    for owner_digest, kernel in owner_kernel.items():
        launch = launch_by_kernel[kernel.digest]
        if owner_digest in request_digests:
            owner_kind = LaunchProjectionOwnerKind.REQUEST
        elif owner_digest in call_keys:
            owner_kind = LaunchProjectionOwnerKind.CALL_OCCURRENCE
        elif owner_digest in access_keys:
            owner_kind = LaunchProjectionOwnerKind.ACCESS_OCCURRENCE
        elif owner_digest in effect_keys:
            owner_kind = LaunchProjectionOwnerKind.EFFECT_OCCURRENCE
        else:  # pragma: no cover - local construction invariant
            raise AssertionError("launch projection owner is outside every universe")
        launch_projections.append(
            LaunchProjectionRecord(
                owner_kind=owner_kind,
                owner_digest=owner_digest,
                kernel=kernel,
                disposition=launch.disposition,
                launch_evidence_digest=launch.evidence_digest,
            )
        )

    return Stage0Baseline(
        tileops_revision=tileops_revision,
        environment=environment,
        generator_identity=generator_identity,
        entry_provider_snapshot_digest=entry_provider_snapshot_digest,
        source_manifest_digests=(
            _evidence_digest(_capture_identity_evidence(capture)),
            _evidence_digest(numeric_summary),
            _evidence_digest(calibration_summary),
            _evidence_digest(launch_review),
            environment.digest,
            generator_identity.digest,
            entry_provider_snapshot_digest,
        ),
        entries=tuple(entries),
        requests=tuple(sorted(requests, key=lambda item: item.digest)),
        launches=tuple(sorted(launches, key=lambda item: item.kernel.digest)),
        subject_resolutions=tuple(
            sorted(subject_resolutions, key=lambda item: item.request.digest)
        ),
        subject_occurrences=tuple(
            sorted(subject_occurrences, key=lambda item: item.digest)
        ),
        semantic_occurrence_owners=tuple(
            sorted(
                semantic_occurrence_owners,
                key=lambda item: item.occurrence_digest,
            )
        ),
        launch_projections=tuple(
            sorted(launch_projections, key=lambda item: item.owner_digest)
        ),
        observed_call_occurrence_keys=tuple(sorted(call_keys)),
        semantic_access_occurrence_keys=tuple(sorted(access_keys)),
        semantic_effect_occurrence_keys=tuple(sorted(effect_keys)),
        unconsumed_access_occurrence_keys=tuple(sorted(unconsumed_keys)),
        adapter_hard_failures=tuple(
            sorted(hard_failures, key=lambda item: item.digest)
        ),
        cost_closed_result_conflict_request_digests=tuple(
            sorted(product_by_class[item].digest for item in conflict_classes)
        ),
    )


__all__ = [
    "LAUNCH_PROJECTOR_ID",
    "REVIEWED_MULTI_LAUNCH_RULE_ID",
    "build_stage0_baseline",
    "compiled_semantic_occurrence_key",
    "entry_provider_catalog_index",
    "project_repeated_block_binding_domains",
]
