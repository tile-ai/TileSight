"""Inventory executable artifact providers and review-only bare patterns."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path

from ....physical_extractors.tilelang_cuda import ArtifactPatternProvider
from ....physical_overlay import default_physical_extractor_registry
from ...types import ArtifactInstructionSurface, ProviderMode
from ..registry import InventoryContext, ScannerResult
from ..types import InventoryObservation, ObservationKind, ScanCompleteness
from ._common import SCANNER_EVIDENCE_ERRORS, scanner_result, source_evidence


class _ArtifactModuleImportError(Exception):
    """Normalize arbitrary module-initialization failures at the import boundary."""


def _assigned_names(target: ast.expr) -> tuple[str, ...]:
    if type(target) is ast.Name:
        return (target.id,)
    if type(target) in {ast.Tuple, ast.List}:
        return tuple(name for item in target.elts for name in _assigned_names(item))
    return ()


def _bare_pattern_declarations(source_text: str, filename: str) -> tuple[str, ...]:
    """Return names assigned directly from a statically bound ``re.compile``."""

    tree = ast.parse(source_text, filename=filename)
    re_aliases = {"re"}
    compile_aliases: set[str] = set()
    for statement in tree.body:
        if type(statement) is ast.Import:
            for alias in statement.names:
                if alias.name == "re":
                    re_aliases.add(alias.asname or alias.name)
        elif type(statement) is ast.ImportFrom and statement.module == "re":
            for alias in statement.names:
                if alias.name == "compile":
                    compile_aliases.add(alias.asname or alias.name)

    names: list[str] = []
    for statement in tree.body:
        targets: tuple[ast.expr, ...]
        value: ast.expr | None
        if type(statement) is ast.Assign:
            targets = tuple(statement.targets)
            value = statement.value
        elif type(statement) is ast.AnnAssign:
            targets = (statement.target,)
            value = statement.value
        else:
            continue
        if type(value) is not ast.Call:
            continue
        function = value.func
        direct_compile = type(function) is ast.Name and function.id in compile_aliases
        qualified_compile = (
            type(function) is ast.Attribute
            and function.attr == "compile"
            and type(function.value) is ast.Name
            and function.value.id in re_aliases
        )
        if not direct_compile and not qualified_compile:
            continue
        for target in targets:
            names.extend(_assigned_names(target))
    return tuple(sorted(set(names)))


class ArtifactProviderScanner:
    scanner_id = "builtin.artifact_providers"
    scanner_version = "1.0"
    scope_id = "adapter.artifact_patterns"
    observation_kinds = (
        ObservationKind.ARTIFACT_PATTERN_CANDIDATE,
        ObservationKind.ARTIFACT_PROVIDER,
        ObservationKind.KNOWN_FINGERPRINT,
    )

    @staticmethod
    def _module_names(context: InventoryContext) -> tuple[str, ...]:
        declared_modules = {
            selector.provider_symbol.rsplit(".", 1)[0]
            for surface in context.catalog_registry.surfaces()
            if type(surface) is ArtifactInstructionSurface
            for selector in surface.selectors
            if selector.provider_mode is ProviderMode.PYTHON_OBJECT
        }
        live_modules = {
            registration.implementation_symbol.rsplit(".", 1)[0]
            for registration in default_physical_extractor_registry().registrations()
        }
        return tuple(sorted(declared_modules | live_modules))

    def _scan_module(
        self, context: InventoryContext, module_name: str
    ) -> list[InventoryObservation]:
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            raise _ArtifactModuleImportError(module_name) from error
        source = inspect.getsourcefile(module)
        if source is None:
            raise ValueError(
                f"cannot locate source for artifact module {module_name!r}"
            )
        source_path = Path(source)
        source_text = source_path.read_text(encoding="utf-8")
        candidate_names = _bare_pattern_declarations(source_text, str(source_path))
        provider_names = tuple(
            sorted(
                name
                for name, value in vars(module).items()
                if type(value) is ArtifactPatternProvider
            )
        )

        observations: list[InventoryObservation] = []
        for name in provider_names:
            value = vars(module)[name]
            symbol = f"{module_name}.{name}"
            evidence = (source_evidence(context, source_path, symbol),)
            observations.append(
                InventoryObservation(
                    ObservationKind.ARTIFACT_PROVIDER,
                    f"artifact_provider:{symbol}",
                    (
                        ("emitted_physical_kinds", value.emitted_physical_kinds),
                        ("fallback_policy", value.fallback_policy),
                        ("fingerprint_families", value.fingerprint_families),
                        ("flags", value.regex.flags),
                        ("implementation_symbol", symbol),
                        ("pattern", value.regex.pattern),
                        ("surface_id", value.surface_id),
                    ),
                    evidence,
                    self.scanner_id,
                    self.scanner_version,
                )
            )
            for family in value.fingerprint_families:
                observations.append(
                    InventoryObservation(
                        ObservationKind.KNOWN_FINGERPRINT,
                        f"known_fingerprint:{value.surface_id}:{family}:{symbol}",
                        (
                            ("family", family),
                            ("provider_symbol", symbol),
                            ("surface_id", value.surface_id),
                        ),
                        evidence,
                        self.scanner_id,
                        self.scanner_version,
                    )
                )

        for name in candidate_names:
            value = vars(module).get(name)
            if type(value) is not re.Pattern:
                raise ValueError(
                    f"artifact pattern declaration {module_name}.{name} "
                    "does not resolve to an exact compiled regex"
                )
            symbol = f"{module_name}.{name}"
            observations.append(
                InventoryObservation(
                    ObservationKind.ARTIFACT_PATTERN_CANDIDATE,
                    f"artifact_pattern_candidate:{symbol}",
                    (
                        ("flags", value.flags),
                        ("implementation_symbol", symbol),
                        ("pattern", value.pattern),
                    ),
                    (source_evidence(context, source_path, symbol),),
                    self.scanner_id,
                    self.scanner_version,
                )
            )
        return observations

    def scan(self, context: InventoryContext) -> ScannerResult:
        try:
            module_names = self._module_names(context)
        except SCANNER_EVIDENCE_ERRORS:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        if not module_names:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )

        observations: list[InventoryObservation] = []
        failed_modules = 0
        for module_name in module_names:
            try:
                observations.extend(self._scan_module(context, module_name))
            except (
                *SCANNER_EVIDENCE_ERRORS,
                _ArtifactModuleImportError,
                SyntaxError,
                UnicodeError,
            ):
                failed_modules += 1

        if failed_modules:
            successful_modules = len(module_names) - failed_modules
            completeness = (
                ScanCompleteness.PARTIAL
                if successful_modules
                else ScanCompleteness.FAILED
            )
            diagnostic = (
                "INV_SCANNER_PARTIAL" if successful_modules else "INV_SCANNER_FAILED"
            )
            return scanner_result(
                self,
                observations,
                completeness=completeness,
                diagnostic_codes=(diagnostic,),
            )
        return scanner_result(self, observations)


__all__ = ["ArtifactProviderScanner"]
