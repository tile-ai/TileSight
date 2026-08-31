"""Verify catalog-declared SourceLocator objects against a pinned TileLang checkout."""

from __future__ import annotations

import ast
import re
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ...types import SourceLocator
from ..registry import InventoryContext, ScannerResult
from ..types import (
    InventoryObservation,
    ObservationKind,
    ScanCompleteness,
    SourceEvidence,
)
from ._common import scanner_result

_DESCRIPTIVE_WORDS = {"lowering", "rendering"}
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TIR_TILE_OP_REGISTRATION = re.compile(
    r"(?<![A-Za-z0-9_])TIR_REGISTER_TL_TILE_OP"
    r"\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)"
    r"(?![A-Za-z0-9_])"
)
_TVM_OP_LOCATOR = re.compile(r'^TVM_REGISTER_OP\("([^"]+)"\)/TLOpBuilder$')
_EMITTED_LITERAL_LOCATORS = {
    "__launch_bounds__ rendering": "__launch_bounds__",
}


@dataclass(frozen=True)
class _CppStringLiteral:
    start: int
    stop: int
    value: str


@dataclass(frozen=True)
class _CppLexicalView:
    commentless: str
    code_only: str
    code_positions: tuple[bool, ...]
    depths: tuple[tuple[int, int, int], ...]
    string_literals: tuple[_CppStringLiteral, ...]


def _cpp_lexical_view(source: str) -> _CppLexicalView:
    """Mask comments and literals without changing source offsets."""

    commentless = list(source)
    code_only = list(source)
    code_positions = [True] * len(source)
    literals: list[_CppStringLiteral] = []

    def mask(start: int, stop: int, *, comment: bool) -> None:
        for position in range(start, stop):
            code_positions[position] = False
            if source[position] not in "\r\n":
                code_only[position] = " "
                if comment:
                    commentless[position] = " "

    index = 0
    while index < len(source):
        if source.startswith("//", index):
            stop = source.find("\n", index + 2)
            stop = len(source) if stop < 0 else stop
            mask(index, stop, comment=True)
            index = stop
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            stop = len(source) if end < 0 else end + 2
            mask(index, stop, comment=True)
            index = stop
            continue
        if source.startswith('R"', index):
            delimiter_end = source.find("(", index + 2)
            if delimiter_end >= 0:
                delimiter = source[index + 2 : delimiter_end]
                terminator = f'){delimiter}"'
                end = source.find(terminator, delimiter_end + 1)
                stop = len(source) if end < 0 else end + len(terminator)
                literal_end = end if end >= 0 else stop
                literals.append(
                    _CppStringLiteral(
                        index,
                        stop,
                        source[delimiter_end + 1 : literal_end],
                    )
                )
                mask(index, stop, comment=False)
                index = stop
                continue
        if source[index] in {'"', "'"}:
            quote = source[index]
            stop = index + 1
            escaped = False
            while stop < len(source):
                character = source[stop]
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == quote:
                    stop += 1
                    break
                stop += 1
            if quote == '"':
                value = source[index + 1 : max(index + 1, stop - 1)]
                literals.append(
                    _CppStringLiteral(
                        index,
                        stop,
                        value.replace(r"\"", '"').replace(r"\\", "\\"),
                    )
                )
            mask(index, stop, comment=False)
            index = stop
            continue
        index += 1
    depths: list[tuple[int, int, int]] = []
    paren = brace = bracket = 0
    for position, character in enumerate(source):
        depths.append((paren, brace, bracket))
        if not code_positions[position]:
            continue
        if character == "(":
            paren += 1
        elif character == ")":
            paren = max(0, paren - 1)
        elif character == "{":
            brace += 1
        elif character == "}":
            brace = max(0, brace - 1)
        elif character == "[":
            bracket += 1
        elif character == "]":
            bracket = max(0, bracket - 1)
    return _CppLexicalView(
        "".join(commentless),
        "".join(code_only),
        tuple(code_positions),
        tuple(depths),
        tuple(literals),
    )


def _first_code_match(pattern: re.Pattern[str], view: _CppLexicalView):
    return next(
        (
            match
            for match in pattern.finditer(view.commentless)
            if view.code_positions[match.start()]
        ),
        None,
    )


def _statement_stop(view: _CppLexicalView, start: int) -> int | None:
    baseline = view.depths[start]
    for position in range(start, len(view.commentless)):
        if (
            view.commentless[position] == ";"
            and view.code_positions[position]
            and view.depths[position] == baseline
        ):
            return position + 1
    return None


def _receiver_member_call_starts(
    view: _CppLexicalView, start: int, stop: int
) -> tuple[int, ...]:
    """Parse one uninterrupted ``receiver.member(...).member(...)`` chain."""

    baseline = view.depths[start]
    cursor = start
    result: list[int] = []

    def skip_space(position: int) -> int:
        while position < stop and view.commentless[position].isspace():
            position += 1
        return position

    while True:
        cursor = skip_space(cursor)
        if (
            cursor >= stop
            or view.commentless[cursor] != "."
            or not view.code_positions[cursor]
            or view.depths[cursor] != baseline
        ):
            return tuple(result)
        member_start = cursor
        cursor = skip_space(cursor + 1)
        identifier = re.match(r"[A-Za-z_][A-Za-z0-9_]*", view.commentless[cursor:stop])
        if identifier is None:
            return tuple(result)
        cursor += identifier.end()
        cursor = skip_space(cursor)
        if cursor < stop and view.commentless[cursor] == "<":
            angle_depth = 0
            while cursor < stop:
                character = view.commentless[cursor]
                if view.code_positions[cursor]:
                    if character == "<":
                        angle_depth += 1
                    elif character == ">":
                        angle_depth -= 1
                        if angle_depth == 0:
                            cursor += 1
                            break
                cursor += 1
            if angle_depth:
                return tuple(result)
            cursor = skip_space(cursor)
        if (
            cursor >= stop
            or view.commentless[cursor] != "("
            or not view.code_positions[cursor]
            or view.depths[cursor] != baseline
        ):
            return tuple(result)
        close_depth = (baseline[0] + 1, baseline[1], baseline[2])
        close = next(
            (
                position
                for position in range(cursor + 1, stop)
                if view.commentless[position] == ")"
                and view.code_positions[position]
                and view.depths[position] == close_depth
            ),
            None,
        )
        if close is None:
            return tuple(result)
        result.append(member_start)
        cursor = close + 1


def _identifier_components(identifier: str) -> tuple[str, ...]:
    result: list[str] = []
    for snake_part in identifier.split("_"):
        if not snake_part:
            continue
        camel_parts = re.findall(
            r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+", snake_part
        )
        result.extend(camel_parts or [snake_part])
    return tuple(item.casefold() for item in result)


def _identifier_group_on_line(required: tuple[str, ...], line: str) -> bool:
    required_components = {
        component for token in required for component in _identifier_components(token)
    }
    return any(
        required_components.issubset(set(_identifier_components(identifier)))
        for identifier in _TOKEN.findall(line)
    )


def _has_emitted_literal(view: _CppLexicalView, expected: str) -> bool:
    emission = re.compile(r"\b(?:stream|ss)\s*<<")
    for match in emission.finditer(view.code_only):
        stop = _statement_stop(view, match.start())
        if stop is None:
            continue
        baseline = view.depths[match.start()]
        shift_pattern = re.compile(r"<<")
        shifts = [
            item
            for item in shift_pattern.finditer(view.code_only, match.start(), stop)
            if view.depths[item.start()] == baseline
        ]
        for position, shift in enumerate(shifts):
            operand_stop = (
                shifts[position + 1].start() if position + 1 < len(shifts) else stop - 1
            )
            literals = tuple(
                literal
                for literal in view.string_literals
                if shift.end() <= literal.start and literal.stop <= operand_stop
            )
            if not literals:
                continue
            residue = view.code_only[shift.end() : operand_stop]
            if residue.strip():
                continue
            if expected in "".join(item.value for item in literals):
                return True
    return False


def _catalog_locators(context: InventoryContext) -> tuple[SourceLocator, ...]:
    locators = {
        locator
        for item in (
            *context.catalog_registry.surfaces(),
            *context.catalog_registry.relations(),
        )
        for locator in item.authority_refs
        if locator.repository == "tile-ai/tilelang"
    }
    return tuple(
        sorted(
            locators,
            key=lambda item: (
                item.repository,
                item.revision,
                item.relative_path,
                item.symbol,
                item.locator_kind,
            ),
        )
    )


def _checkout_revision(root: Path) -> str:
    completed = subprocess.run(
        ("git", "-C", str(root), "rev-parse", "HEAD"),
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    revision = completed.stdout.strip()
    if completed.returncode != 0 or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise OSError("cannot resolve pinned TileLang checkout revision")
    return revision


def _cpp_symbol_anchors(symbol: str, source_text: str) -> tuple[str, tuple[str, ...]]:
    view = _cpp_lexical_view(source_text)
    normalized = " ".join(symbol.split())
    registration = _TIR_TILE_OP_REGISTRATION.fullmatch(normalized)
    if registration is not None:
        expected = re.compile(
            r"(?<![A-Za-z0-9_])TIR_REGISTER_TL_TILE_OP\(\s*"
            + re.escape(registration.group(1))
            + r"\s*,\s*"
            + re.escape(registration.group(2))
            + r"\s*\)(?![A-Za-z0-9_])"
        )
        match = _first_code_match(expected, view)
        return (
            "cpp_macro_invocation",
            (" ".join(match.group(0).split()),) if match is not None else (),
        )

    tvm_registration = _TVM_OP_LOCATOR.fullmatch(normalized)
    if tvm_registration is not None:
        op_pattern = re.compile(
            r"(?<![A-Za-z0-9_])TVM_REGISTER_OP\(\s*\""
            + re.escape(tvm_registration.group(1))
            + r"\"\s*\)(?![A-Za-z0-9_])"
        )
        op_match = _first_code_match(op_pattern, view)
        chain_stop = (
            _statement_stop(view, op_match.start()) if op_match is not None else None
        )
        builder_pattern = re.compile(
            r"\.\s*set_attr\s*<\s*OpBuilderFunc\s*>\s*"
            r'\(\s*"TLOpBuilder"\s*,'
        )
        receiver_members = (
            set(_receiver_member_call_starts(view, op_match.end(), chain_stop - 1))
            if op_match is not None and chain_stop is not None
            else set()
        )
        builder_match = next(
            (
                match
                for match in builder_pattern.finditer(
                    view.commentless,
                    op_match.end() if op_match is not None else 0,
                    chain_stop if chain_stop is not None else 0,
                )
                if view.code_positions[match.start()]
                and view.depths[match.start()] == view.depths[op_match.start()]
                and match.start() in receiver_members
            ),
            None,
        )
        if op_match is None or builder_match is None:
            return "cpp_registered_op_builder", ()
        return (
            "cpp_registered_op_builder",
            (" ".join(op_match.group(0).split()), builder_match.group(0)),
        )

    emitted_literal = _EMITTED_LITERAL_LOCATORS.get(normalized)
    if emitted_literal is not None:
        if not _has_emitted_literal(view, emitted_literal):
            return "cpp_emitted_literal", ()
        return "cpp_emitted_literal", (emitted_literal,)

    source_lines = view.code_only.splitlines()
    anchors: list[str] = []
    for group in normalized.split("/"):
        required = tuple(
            token
            for token in _TOKEN.findall(group)
            if token.lower() not in _DESCRIPTIVE_WORDS
        )
        if not required:
            return "cpp_identifier_group", ()
        matching_line = next(
            (
                line.strip()
                for line in source_lines
                if _identifier_group_on_line(required, line)
            ),
            None,
        )
        if matching_line is None:
            return "cpp_identifier_group", ()
        anchors.append("/".join(required))
    return "cpp_identifier_group", tuple(anchors)


def _symbol_anchors(
    locator: SourceLocator, source_text: str
) -> tuple[str, tuple[str, ...]]:
    if locator.relative_path.endswith(".py"):
        tree = ast.parse(source_text, filename=locator.relative_path)
        names = {
            item.name
            for item in tree.body
            if type(item) in {ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef}
        }
        return (
            "python_top_level_symbol",
            (locator.symbol,) if locator.symbol in names else (),
        )
    return _cpp_symbol_anchors(locator.symbol, source_text)


class UpstreamSourceLocatorScanner:
    scanner_id = "builtin.upstream_source_locators"
    scanner_version = "1.0"
    scope_id = "tilelang.v0.1.12.source_locators"
    observation_kinds = (ObservationKind.UPSTREAM_SOURCE_LOCATOR,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        locators = _catalog_locators(context)
        if not locators:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        root = context.tilelang_source_root
        if root is None:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.PARTIAL,
                diagnostic_codes=("INV_SCANNER_PARTIAL",),
            )
        if not root.is_dir():
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        try:
            checkout_revision = _checkout_revision(root)
        except (OSError, subprocess.SubprocessError):
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        expected_revisions = {item.revision for item in locators}
        if len(expected_revisions) != 1 or checkout_revision not in expected_revisions:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_UPSTREAM_REVISION_MISMATCH",),
            )

        observations: list[InventoryObservation] = []
        failures = 0
        for locator in locators:
            source = (root / locator.relative_path).resolve()
            try:
                source.relative_to(root.resolve())
                source_bytes = source.read_bytes()
                source_text = source_bytes.decode("utf-8")
                anchor_kind, anchors = _symbol_anchors(locator, source_text)
                if not anchors:
                    raise LookupError(f"cannot prove source symbol {locator.symbol!r}")
            except (OSError, UnicodeError, SyntaxError, LookupError, ValueError):
                failures += 1
                continue
            digest = f"sha256:{sha256(source_bytes).hexdigest()}"
            evidence = SourceEvidence(
                locator.repository,
                locator.revision,
                locator.relative_path,
                locator.symbol,
                digest,
            )
            observations.append(
                InventoryObservation(
                    ObservationKind.UPSTREAM_SOURCE_LOCATOR,
                    "upstream_source_locator:"
                    f"{locator.repository}:{locator.revision}:"
                    f"{locator.relative_path}:{locator.symbol}",
                    (
                        ("anchor_kind", anchor_kind),
                        ("anchors", anchors),
                        ("file_digest", digest),
                        ("locator_kind", locator.locator_kind),
                        ("path", locator.relative_path),
                        ("repository", locator.repository),
                        ("revision", locator.revision),
                        ("revision_verified", True),
                        ("symbol", locator.symbol),
                        ("symbol_verified", True),
                    ),
                    (evidence,),
                    self.scanner_id,
                    self.scanner_version,
                )
            )

        if failures:
            completeness = (
                ScanCompleteness.PARTIAL if observations else ScanCompleteness.FAILED
            )
            diagnostics = (
                ("INV_EVIDENCE_UNRESOLVED",)
                if observations
                else ("INV_SCANNER_FAILED",)
            )
        else:
            completeness = ScanCompleteness.COMPLETE
            diagnostics = ()
        return scanner_result(
            self,
            observations,
            completeness=completeness,
            diagnostic_codes=diagnostics,
        )


__all__ = ["UpstreamSourceLocatorScanner"]
