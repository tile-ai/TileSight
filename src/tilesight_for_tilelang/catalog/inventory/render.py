"""Deterministic human-readable views derived from catalog and manifest."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..registry import CatalogRegistry
from ..types import ArtifactInstructionSurface, TileLangSurface
from .manifest import ManifestValidationError, validate_manifest_catalog_binding
from .types import CompatibilityManifestEnvelope

SURFACE_MATRIX_PATH = Path("docs/generated/tilelang-surface-matrix-cn.md")
RULE_CATALOG_PATH = Path("docs/generated/hardening-rule-catalog-cn.md")


def _cell(values: object) -> str:
    if type(values) is tuple:
        text = ", ".join(str(item) for item in values) or "—"
    else:
        text = str(values) if values not in (None, "") else "—"
    return text.replace("|", "\\|").replace("\n", " ")


def _surface_matrix(
    catalog: CatalogRegistry, manifest: CompatibilityManifestEnvelope
) -> str:
    proofs = {item.surface_id: item for item in manifest.payload.surface_proofs}
    expected = {item.id for item in catalog.surfaces()}
    if set(proofs) != expected:
        raise ManifestValidationError(
            "manifest surface proof set is not catalog-complete"
        )
    relation_results = {
        item.relation_id: item.result.value
        for item in manifest.payload.relation_evaluations
    }
    expected_relations = {item.id for item in catalog.relations()}
    if set(relation_results) != expected_relations:
        raise ManifestValidationError(
            "manifest relation evaluation set is not catalog-complete"
        )
    gates_by_surface = {
        surface.id: tuple(
            gate.id for gate in catalog.gates() if surface.id in gate.surface_ids
        )
        for surface in catalog.surfaces()
    }
    lines = [
        "# TileLang / H200 Surface Matrix",
        "",
        "> 本页由 compatibility manifest 与 catalog 自动生成；JSON manifest/catalog 是权威事实源。",
        "",
        f"- Profile: `{manifest.payload.profile_id}`",
        f"- Target: `{manifest.payload.target_architecture}`",
        f"- Catalog digest: `{manifest.payload.catalog_snapshot_digest}`",
        f"- Inventory digest: `{manifest.payload.inventory_capture_digest}`",
        f"- Capture mode: `{manifest.payload.capture_mode.value}`",
        "",
        "| Surface | Revision | Layer | Selectors | Providers | Fallback | Emitted facts | Relations | Components | Gates | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for surface in catalog.surfaces():
        if type(surface) is TileLangSurface:
            layer = "semantic"
            emitted = surface.emitted_fact_kinds
            components = surface.producer_component_ids
        else:
            assert type(surface) is ArtifactInstructionSurface
            layer = surface.artifact_level.value
            emitted = surface.emitted_physical_kinds
            components = surface.extractor_component_ids
        related = tuple(
            f"{relation.id}={relation_results[relation.id]}"
            for relation in catalog.relations_for_surface(surface.id)
        )
        proof = proofs[surface.id]
        lines.append(
            "| "
            + " | ".join(
                _cell(item)
                for item in (
                    surface.id,
                    tuple(sorted({item.revision for item in surface.authority_refs})),
                    layer,
                    tuple(selector.value for selector in surface.selectors),
                    tuple(selector.provider_symbol for selector in surface.selectors),
                    surface.fallback.value,
                    emitted,
                    related,
                    components,
                    gates_by_surface[surface.id],
                    proof.status.value,
                )
            )
            + " |"
        )
    summary = manifest.payload.reconciliation_summary
    lines.extend(
        (
            "",
            "## Reconciliation Summary",
            "",
            (
                f"Matched `{summary.matched_count}`; info `{summary.info_count}`; "
                f"warning `{summary.warning_count}`; error `{summary.error_count}`."
            ),
            "",
        )
    )
    return "\n".join(lines)


def _rule_catalog(catalog: CatalogRegistry) -> str:
    family_titles = {item.id: item.title for item in catalog.rule_families()}
    gates_by_rule = {
        rule.id: tuple(gate.id for gate in catalog.gates() if rule.id in gate.rule_ids)
        for rule in catalog.rules()
    }
    lines = [
        "# Hardening Rule Catalog",
        "",
        "> 本页由 catalog 自动生成，不维护第二份手写规则表。",
        "",
        "| Family | Rule | Authority facts | Producers | Projectors | Validators | Diagnostics | Failure | Tests | Gates |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rule in catalog.rules():
        family = f"{rule.family_id}: {family_titles[rule.family_id]}"
        lines.append(
            "| "
            + " | ".join(
                _cell(item)
                for item in (
                    family,
                    rule.id,
                    rule.authority_fact_kinds,
                    rule.producer_component_ids,
                    rule.projector_component_ids,
                    rule.validator_component_ids,
                    rule.diagnostic_codes,
                    rule.failure_policy.value,
                    rule.test_ids,
                    gates_by_rule[rule.id],
                )
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class GeneratedCatalogDocs:
    surface_matrix: str
    rule_catalog: str


def render_catalog_docs(
    catalog: CatalogRegistry, manifest: CompatibilityManifestEnvelope
) -> GeneratedCatalogDocs:
    """Render both fixed Markdown views without filesystem or clock input."""

    validate_manifest_catalog_binding(manifest, catalog)
    return GeneratedCatalogDocs(
        _surface_matrix(catalog, manifest),
        _rule_catalog(catalog),
    )


def synchronize_catalog_docs(
    repository_root: Path,
    docs: GeneratedCatalogDocs,
    *,
    check: bool,
) -> None:
    """Write generated docs, or reject any stale checked-in representation."""

    root = repository_root.resolve()
    outputs = (
        (SURFACE_MATRIX_PATH, docs.surface_matrix),
        (RULE_CATALOG_PATH, docs.rule_catalog),
    )
    stale: list[str] = []
    for relative, expected in outputs:
        destination = (root / relative).resolve()
        try:
            destination.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "generated documentation path escapes repository"
            ) from error
        if check:
            try:
                actual = destination.read_text(encoding="utf-8")
            except OSError:
                stale.append(relative.as_posix())
                continue
            if actual != expected:
                stale.append(relative.as_posix())
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(expected, encoding="utf-8", newline="\n")
    if stale:
        raise ValueError("INV_GENERATED_DOC_STALE: " + ", ".join(stale))


__all__ = [
    "RULE_CATALOG_PATH",
    "SURFACE_MATRIX_PATH",
    "GeneratedCatalogDocs",
    "render_catalog_docs",
    "synchronize_catalog_docs",
]
