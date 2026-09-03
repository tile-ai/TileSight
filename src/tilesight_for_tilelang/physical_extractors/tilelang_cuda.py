"""Versioned TileLang CUDA, metadata, and runtime physical extractors."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

from ..contracts import content_digest, text_digest
from ..models import Diagnostic, FactSource
from ..physical_overlay import (
    PhysicalArtifactIdentityError,
    PhysicalArtifactInputs,
    PhysicalExtractionFragment,
    compiled_kernel_id,
)
from ..vnext_schema import (
    ActorIntentEvidence,
    AnalysisPlanBundle,
    CompiledScheduleConstraints,
    MmaLoweringPolicyEvidence,
    PhysicalCheckpoint,
    PhysicalControlGroup,
    PhysicalInstructionGroup,
    PhysicalLaunchEvidence,
    PhysicalMemoryAllocationEvidence,
    PhysicalOccupancyEvidence,
    PhysicalOccurrenceCoverage,
    PhysicalReductionEvidence,
    PhysicalRegisterPolicyEvidence,
    PhysicalThreadGroup,
    PhysicalTransportEvidence,
    PhysicalUnknownGroup,
    SemanticPhysicalBinding,
    physical_group_coverage_signature,
)


@dataclass(frozen=True)
class ArtifactPatternProvider:
    """Executable regex plus the catalog identity it authoritatively owns.

    The extractor and maintainability catalog both consume this object.  This
    prevents a second metadata-only regex declaration from drifting away from
    the pattern that actually classifies generated CUDA.
    """

    surface_id: str
    fallback_policy: str
    fingerprint_families: tuple[str, ...]
    emitted_physical_kinds: tuple[str, ...]
    regex: re.Pattern[str]

    def __post_init__(self) -> None:
        if not self.surface_id.startswith("TL.PHY."):
            raise ValueError("artifact pattern provider requires a physical surface ID")
        if self.fallback_policy not in {"reject", "physical_unknown_partial"}:
            raise ValueError("artifact pattern provider has an invalid fallback policy")
        if not self.fingerprint_families or not self.emitted_physical_kinds:
            raise ValueError("artifact pattern provider metadata cannot be empty")
        if not isinstance(self.regex, re.Pattern):
            raise TypeError("artifact pattern provider regex must be compiled")

    def finditer(self, text: str, *args: Any, **kwargs: Any) -> Any:
        return self.regex.finditer(text, *args, **kwargs)


_KERNEL_DEFINITION = ArtifactPatternProvider(
    "TL.PHY.HOPPER.LAUNCH_BOUNDS.V1",
    "physical_unknown_partial",
    ("launch_bounds:{threads}:{min_blocks}",),
    ("physical.launch", "physical.occupancy_constraint"),
    re.compile(
        r'extern\s+"C"\s+__global__\s+void\s+'
        r"(?:__launch_bounds__\s*\(\s*(?P<threads>\d+)"
        r"(?:\s*,\s*(?P<min_blocks>\d+))?\s*\)\s*)?"
        r"(?P<name>[A-Za-z_]\w*)\s*\((?P<parameters>[^)]*)\)\s*\{"
    ),
)
_THREAD_LT_IF = re.compile(
    r"if\s*\(\s*\(*\s*(?:\(\s*int\s*\)\s*)?threadIdx\.x\s*\)*"
    r"\s*<\s*(?P<split>\d+)\s*\)\s*\{"
)
_SETMAXNREG = ArtifactPatternProvider(
    "TL.PHY.HOPPER.REGISTER_POLICY.V1",
    "physical_unknown_partial",
    ("warpgroup_reg.alloc:{registers}", "warpgroup_reg.dealloc:{registers}"),
    ("physical.register_policy", "physical.thread_group"),
    re.compile(r"warpgroup_reg_(?P<action>alloc|dealloc)\s*<\s*(?P<registers>\d+)\s*>"),
)
_WGMMA = ArtifactPatternProvider(
    "TL.PHY.HOPPER.WGMMA.V1",
    "physical_unknown_partial",
    (
        "wgmma.ss:{a}:{b}:{acc}:{m}:{n}:{k}",
        "wgmma.rs:{a}:{b}:{acc}:{m}:{n}:{k}",
    ),
    ("physical.instruction_group",),
    re.compile(
        r"tl::wgmma_(?P<mode>ss|rs)\s*<\s*"
        r"tl::DataType::k(?P<a>\w+)\s*,\s*"
        r"tl::DataType::k(?P<b>\w+)\s*,\s*"
        r"tl::DataType::k(?P<acc>\w+)\s*,\s*"
        r"(?P<m>\d+)\s*,\s*(?P<n>\d+)\s*,\s*(?P<k>\d+)\s*,"
    ),
)
_ALL_REDUCE = ArtifactPatternProvider(
    "TL.PHY.HOPPER.ALLREDUCE.V1",
    "physical_unknown_partial",
    ("allreduce:{operator}:{width}:{offset}:{participants}",),
    ("physical.instruction_group", "physical.reduction"),
    re.compile(
        r"tl::AllReduce<tl::(?P<operator>\w+)Op\s*,\s*(?P<width>\d+)\s*,"
        r"\s*(?P<vector>\d+)\s*,\s*(?P<offset>\d+)\s*,"
        r"\s*tl::NamedBarrier<(?P<participants>\d+)>>::run"
    ),
)
_VECTOR_ACCESS = re.compile(
    r"\*\s*\(\s*(?P<type>u?int[234]|float[234]|half[248])\s*\*\s*\)"
)
_SCALAR_INDEX_ACCESS = re.compile(r"\b(?P<base>[A-Za-z_]\w*)\s*\[")
_SCALAR_CAST_ACCESS = re.compile(
    r"\(\(\s*(?:const\s+)?(?P<type>bool|char|uchar|short|int|uint|int64_t|"
    r"uint64_t|half_t|float|double)\s*\*\s*\)[^;\n]*?\)\s*\["
)
_SCALAR_NAMED_CAST_ACCESS = re.compile(
    r"\b(?:reinterpret|static|const|dynamic)_cast\s*<[^;{}>]*\*[^;{}>]*>"
    r"\s*\([^;\n]*?\)\s*\["
)
_CP_ASYNC = re.compile(
    r"(?:\btl::cp_async_gs(?:_conditional)?\s*[<(]|\bcp\.async(?!\.bulk\.tensor))"
)
_TMA_LOAD = ArtifactPatternProvider(
    "TL.PHY.HOPPER.TMA.V1",
    "physical_unknown_partial",
    ("tma.load", "tma.store"),
    ("physical.instruction_group", "physical.transport"),
    re.compile(r"\btl::tma_load\s*\("),
)
_TMA_STORE = ArtifactPatternProvider(
    "TL.PHY.HOPPER.TMA.V1",
    "physical_unknown_partial",
    ("tma.load", "tma.store"),
    ("physical.instruction_group", "physical.transport"),
    re.compile(r"\btl::tma_store\s*\("),
)
_TL_CALL = re.compile(r"\btl::(?P<name>[A-Za-z_]\w*)\s*(?:<[^;{}]*?>)?\s*\(")
_GENERIC_CALL = re.compile(
    r"\b(?P<name>[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*"
    r"(?:<[^;{}]*?>)?\s*\("
)
_ARITHMETIC_ASSIGNMENT = re.compile(
    r"(?m)^[^#\n]*=(?!=)[^;\n]*(?:<<|>>|[+*/%&|^]|(?<!-)-(?!>))[^;\n]*;"
)
_DATAFLOW_ASSIGNMENT = re.compile(
    r"(?m)^[^#\n;{}]*\b[A-Za-z_]\w*(?:\s*\[[^;\n]*\])?"
    r"\s*(?:=(?!=)|(?:<<|>>|[+\-*/%&|^])=)[^;\n]*;"
)
_INCREMENT_DECREMENT = re.compile(
    r"(?m)(?:\+\+|--)\s*[A-Za-z_]\w*|[A-Za-z_]\w*\s*(?:\+\+|--)"
)
_STACK_ASSIGNMENT = re.compile(
    r"\({2,3}TVMFFIAny\s*\*\)\s*stack_ffi_any\)"
    r"\[(?P<index>\d+)\]\.v_int64\)\s*=\s*"
    r"\(\(int64_t\)\s*(?P<value>\d+)\s*\)\s*;"
)
_STACK_ANY_ASSIGNMENT = re.compile(
    r"\({2,3}TVMFFIAny\s*\*\)\s*stack_ffi_any\)"
    r"\[(?P<index>\d+)\]\.v_int64\)\s*=\s*[^;]*;"
)
_STACK_DECLARATION = re.compile(r"\bTVMFFIAny\s+stack_ffi_any\s*\[")
_FFI_CALL = re.compile(r"\bTVMFFIFunctionCall\s*\(")

_CONTROL_PATTERNS = (
    ("commit", "warpgroup.commit", re.compile(r"\btl::warpgroup_commit_batch\s*\(")),
    ("wait", "warpgroup.wait", re.compile(r"\btl::warpgroup_wait\s*<")),
    ("wait", "mbarrier.wait", re.compile(r"\bmbarrier\[[^\]]+\]\.wait\s*\(")),
    ("barrier", "mbarrier.arrive", re.compile(r"\.arrive(?:_and_expect_tx)?\s*\(")),
    ("fence", "fence", re.compile(r"\btl::[A-Za-z_]*fence[A-Za-z_]*\s*\(")),
    ("sync", "syncthreads", re.compile(r"\b__syncthreads\s*\(")),
    ("sync", "partial_sync", re.compile(r"\btl::__sync_thread_partial\s*\(")),
    ("barrier", "named_barrier", re.compile(r"\btl::__named_barrier_arrive\s*\(")),
    ("commit", "cp_async.commit", re.compile(r"\btl::cp_async_commit\s*\(")),
    ("wait", "cp_async.wait", re.compile(r"\btl::cp_async_wait\s*<")),
    ("loop", "generated_for", re.compile(r"\bfor\s*\(")),
    ("loop", "generated_while", re.compile(r"\bwhile\s*\(")),
    ("branch", "generated_if", re.compile(r"\bif\s*\(")),
    ("branch", "generated_switch", re.compile(r"\bswitch\s*\(")),
    ("branch", "generated_return", re.compile(r"\breturn\b")),
    ("branch", "generated_goto", re.compile(r"\bgoto\s+[A-Za-z_]\w*")),
    ("branch", "generated_break", re.compile(r"\bbreak\s*;")),
    ("branch", "generated_continue", re.compile(r"\bcontinue\s*;")),
)


def _id(kind: str, *parts: object) -> str:
    return f"physical.{kind}:{content_digest(parts)[:16]}"


def _source(
    kind: str,
    extractor_id: str,
    version: str,
    source_ref: str,
    **details: Any,
) -> FactSource:
    return FactSource(
        kind=kind,
        extractor_id=extractor_id,
        checkpoint=kind,
        confidence="high" if kind != "runtime_query" else "exact",
        details=details,
        source_ref=source_ref,
        extractor_version=version,
    )


def _diagnostic(code: str, message: str, **details: Any) -> Diagnostic:
    return Diagnostic(
        code,
        "warning",
        message,
        details=details,
        category="unsupported",
        stage="physical_overlay",
        boundary="adapter.physical_overlay.tilelang_cuda",
    )


def _balanced_block(source: str, opening_brace: int) -> tuple[str, int]:
    depth = 0
    for position in range(opening_brace, len(source)):
        char = source[position]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return source[opening_brace + 1 : position], position + 1
    raise ValueError("unterminated CUDA compound statement")


@dataclass(frozen=True)
class _SourceSpan:
    start_offset: int
    end_offset: int

    def start(self) -> int:
        return self.start_offset

    def end(self) -> int:
        return self.end_offset


def _mask_spans(source: str, matches: tuple[Any, ...]) -> str:
    """Hide already-owned syntax while retaining positions and line structure."""

    characters = list(source)
    for match in matches:
        for position in range(match.start(), match.end()):
            if characters[position] not in {"\n", "\r"}:
                characters[position] = " "
    return "".join(characters)


def _skip_trivia(source: str, position: int, limit: int | None = None) -> int:
    boundary = len(source) if limit is None else limit
    while position < boundary:
        if source[position].isspace():
            position += 1
            continue
        if source.startswith("//", position):
            newline = source.find("\n", position + 2, boundary)
            position = boundary if newline < 0 else newline + 1
            continue
        if source.startswith("/*", position):
            closing = source.find("*/", position + 2, boundary)
            position = boundary if closing < 0 else closing + 2
            continue
        break
    return position


def _word_at(source: str, position: int, word: str) -> bool:
    if not source.startswith(word, position):
        return False
    end = position + len(word)
    before_ok = position == 0 or not (
        source[position - 1].isalnum() or source[position - 1] == "_"
    )
    after_ok = end == len(source) or not (source[end].isalnum() or source[end] == "_")
    return before_ok and after_ok


def _raw_string_end(source: str, position: int) -> int | None:
    """Return the end of a C++ raw string beginning at ``position``."""

    prefix = next(
        (
            item
            for item in ('u8R"', 'uR"', 'UR"', 'LR"', 'R"')
            if source.startswith(item, position)
        ),
        None,
    )
    if prefix is None:
        return None
    delimiter_start = position + len(prefix)
    opening = source.find("(", delimiter_start, delimiter_start + 17)
    if opening < 0:
        return None
    delimiter = source[delimiter_start:opening]
    if any(char.isspace() or char in {"(", ")", "\\"} for char in delimiter):
        return None
    closing_token = ")" + delimiter + '"'
    closing = source.find(closing_token, opening + 1)
    return None if closing < 0 else closing + len(closing_token)


def _scan_inline_asm(source: str) -> tuple[_SourceSpan, ...]:
    """Return complete GCC-style inline-asm statements.

    A regex ending at the first PTX semicolon is not sufficient: one asm statement
    may contain multiple quoted PTX instructions and operand/clobber sections.  The
    scanner therefore tracks strings, escapes, comments, and balanced parentheses.
    """

    spans: list[_SourceSpan] = []
    position = 0
    state = "code"
    while position < len(source):
        char = source[position]
        following = source[position + 1] if position + 1 < len(source) else ""
        if state == "line_comment":
            if char == "\n":
                state = "code"
            position += 1
            continue
        if state == "block_comment":
            if char == "*" and following == "/":
                state = "code"
                position += 2
            else:
                position += 1
            continue
        if state in {"string", "character"}:
            quote = '"' if state == "string" else "'"
            if char == "\\":
                position += 2
            elif char == quote:
                state = "code"
                position += 1
            else:
                position += 1
            continue
        if char == "/" and following == "/":
            state = "line_comment"
            position += 2
            continue
        if char == "/" and following == "*":
            state = "block_comment"
            position += 2
            continue
        if char == '"':
            state = "string"
            position += 1
            continue
        if char == "'":
            state = "character"
            position += 1
            continue
        raw_end = _raw_string_end(source, position)
        if raw_end is not None:
            position = raw_end
            continue
        keyword = next(
            (item for item in ("__asm__", "asm") if _word_at(source, position, item)),
            None,
        )
        if keyword is None:
            position += 1
            continue
        cursor = _skip_trivia(source, position + len(keyword))
        for qualifier in ("__volatile__", "volatile"):
            if _word_at(source, cursor, qualifier):
                cursor = _skip_trivia(source, cursor + len(qualifier))
                break
        if cursor >= len(source) or source[cursor] != "(":
            position += len(keyword)
            continue
        depth = 0
        inner_state = "code"
        end = cursor
        while end < len(source):
            current = source[end]
            next_char = source[end + 1] if end + 1 < len(source) else ""
            if inner_state in {"string", "character"}:
                quote = '"' if inner_state == "string" else "'"
                if current == "\\":
                    end += 2
                elif current == quote:
                    inner_state = "code"
                    end += 1
                else:
                    end += 1
                continue
            raw_end = _raw_string_end(source, end)
            if raw_end is not None:
                end = raw_end
                continue
            if inner_state == "line_comment":
                if current == "\n":
                    inner_state = "code"
                end += 1
                continue
            if inner_state == "block_comment":
                if current == "*" and next_char == "/":
                    inner_state = "code"
                    end += 2
                else:
                    end += 1
                continue
            if current == '"':
                inner_state = "string"
            elif current == "'":
                inner_state = "character"
            elif current == "/" and next_char == "/":
                inner_state = "line_comment"
                end += 2
                continue
            elif current == "/" and next_char == "*":
                inner_state = "block_comment"
                end += 2
                continue
            elif current == "(":
                depth += 1
            elif current == ")":
                depth -= 1
                if depth == 0:
                    end += 1
                    end = _skip_trivia(source, end)
                    if end < len(source) and source[end] == ";":
                        end += 1
                    spans.append(_SourceSpan(position, end))
                    position = end
                    break
            end += 1
        else:
            raise ValueError("unterminated CUDA inline assembly statement")
    return tuple(spans)


def _inline_asm_template(statement: str) -> str:
    opening, separators, closing = _asm_section_boundaries(statement)
    if opening < 0 or closing < 0:
        return ""
    boundary = separators[0] if separators else closing
    decoded: list[str] = []
    position = opening + 1
    while position < boundary:
        position = _skip_trivia(statement, position, boundary)
        raw_end = _raw_string_end(statement, position)
        if raw_end is not None and raw_end <= boundary:
            prefix_end = statement.find('"', position) + 1
            content_start = statement.find("(", prefix_end) + 1
            delimiter = statement[prefix_end : content_start - 1]
            content_end = raw_end - len(delimiter) - 2
            decoded.append(statement[content_start:content_end])
            position = raw_end
            continue
        quote = position
        for prefix in ("u8", "u", "U", "L"):
            if statement.startswith(prefix + '"', position):
                quote = position + len(prefix)
                break
        if quote >= boundary or statement[quote] != '"':
            position += 1
            continue
        literal_end = quote + 1
        while literal_end < boundary:
            if statement[literal_end] == "\\":
                literal_end += 2
            elif statement[literal_end] == '"':
                literal_end += 1
                break
            else:
                literal_end += 1
        literal = statement[quote:literal_end]
        try:
            value = ast.literal_eval(literal)
        except (SyntaxError, ValueError):
            return ""
        if type(value) is not str:
            return ""
        decoded.append(value)
        position = literal_end
    return "".join(decoded)


def _inline_asm_cp_async_count(statement: str) -> int | None:
    instructions = tuple(
        item.strip()
        for item in _inline_asm_template(statement).split(";")
        if item.strip()
    )
    if not instructions or not all(
        re.match(
            r"^(?:\{\s*)?(?:@[!%A-Za-z0-9_.]+\s+)?cp\.async(?!\.bulk\.tensor)", item
        )
        is not None
        for item in instructions
    ):
        return None
    return len(instructions)


def _mask_lexical_noncode(source: str, *, preserve_extern_c: bool = False) -> str:
    """Mask comments and ordinary string/character literals, preserving offsets."""

    characters = list(source)
    position = 0
    while position < len(source):
        raw_end = _raw_string_end(source, position)
        if raw_end is not None:
            end = raw_end
        elif source.startswith("//", position):
            end = source.find("\n", position + 2)
            end = len(source) if end < 0 else end
        elif source.startswith("/*", position):
            closing = source.find("*/", position + 2)
            end = len(source) if closing < 0 else closing + 2
        elif (
            preserve_extern_c
            and source.startswith('"C"', position)
            and source[max(0, position - 16) : position].rstrip().endswith("extern")
        ):
            position += 3
            continue
        elif source[position] in {'"', "'"}:
            quote = source[position]
            end = position + 1
            while end < len(source):
                if source[end] == "\\":
                    end += 2
                elif source[end] == quote:
                    end += 1
                    break
                else:
                    end += 1
        else:
            position += 1
            continue
        for index in range(position, min(end, len(source))):
            if characters[index] not in {"\n", "\r"}:
                characters[index] = " "
        position = end
    return "".join(characters)


def _asm_section_boundaries(statement: str) -> tuple[int, tuple[int, ...], int]:
    opening = statement.find("(")
    if opening < 0:
        return -1, (), -1
    separators: list[int] = []
    depth = 0
    state = "code"
    position = opening
    closing = -1
    while position < len(statement):
        char = statement[position]
        following = statement[position + 1] if position + 1 < len(statement) else ""
        if state in {"string", "character"}:
            quote = '"' if state == "string" else "'"
            if char == "\\":
                position += 2
                continue
            if char == quote:
                state = "code"
        elif state == "line_comment":
            if char == "\n":
                state = "code"
        elif state == "block_comment":
            if char == "*" and following == "/":
                state = "code"
                position += 2
                continue
        elif (raw_end := _raw_string_end(statement, position)) is not None:
            position = raw_end
            continue
        elif char == '"':
            state = "string"
        elif char == "'":
            state = "character"
        elif char == "/" and following == "/":
            state = "line_comment"
            position += 2
            continue
        elif char == "/" and following == "*":
            state = "block_comment"
            position += 2
            continue
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                closing = position
                break
        elif char == ":" and depth == 1:
            separators.append(position)
        position += 1
    return opening, tuple(separators), closing


def _asm_operand_expression_spans(
    source: str, asm_span: _SourceSpan
) -> tuple[_SourceSpan, ...]:
    statement = source[asm_span.start() : asm_span.end()]
    _opening, separators, closing = _asm_section_boundaries(statement)
    if len(separators) < 2 or closing < 0:
        return ()
    section_bounds = (
        (separators[0] + 1, separators[1]),
        (separators[1] + 1, separators[2] if len(separators) >= 3 else closing),
    )
    spans: list[_SourceSpan] = []
    for section_start, section_end in section_bounds:
        position = section_start
        while position < section_end:
            if statement[position] != '"':
                position += 1
                continue
            literal_end = position + 1
            while literal_end < section_end:
                if statement[literal_end] == "\\":
                    literal_end += 2
                elif statement[literal_end] == '"':
                    literal_end += 1
                    break
                else:
                    literal_end += 1
            expression_open = _skip_trivia(statement, literal_end, section_end)
            if expression_open >= section_end or statement[expression_open] != "(":
                position = literal_end
                continue
            depth = 0
            expression_end = expression_open
            state = "code"
            while expression_end < section_end:
                char = statement[expression_end]
                following = (
                    statement[expression_end + 1]
                    if expression_end + 1 < section_end
                    else ""
                )
                if state in {"string", "character"}:
                    quote = '"' if state == "string" else "'"
                    if char == "\\":
                        expression_end += 2
                        continue
                    if char == quote:
                        state = "code"
                elif state == "line_comment":
                    if char == "\n":
                        state = "code"
                elif state == "block_comment":
                    if char == "*" and following == "/":
                        state = "code"
                        expression_end += 2
                        continue
                elif (
                    raw_end := _raw_string_end(statement, expression_end)
                ) is not None:
                    expression_end = raw_end
                    continue
                elif char == '"':
                    state = "string"
                elif char == "'":
                    state = "character"
                elif char == "/" and following == "/":
                    state = "line_comment"
                    expression_end += 2
                    continue
                elif char == "/" and following == "*":
                    state = "block_comment"
                    expression_end += 2
                    continue
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        spans.append(
                            _SourceSpan(
                                asm_span.start() + expression_open + 1,
                                asm_span.start() + expression_end,
                            )
                        )
                        expression_end += 1
                        break
                expression_end += 1
            position = expression_end
    return tuple(spans)


@dataclass(frozen=True)
class _OccurrenceLedger:
    executable_body: str
    inline_asm_spans: tuple[_SourceSpan, ...]
    cp_async_inline_asm_occurrences: int
    unknown_inline_asm_spans: tuple[_SourceSpan, ...]
    recognized_call_spans: tuple[Any, ...]


def _occurrence_ledger(body: str) -> _OccurrenceLedger:
    inline_asm_spans = _scan_inline_asm(body)
    lexical_body = _mask_lexical_noncode(body)
    executable_body = _mask_spans(lexical_body, inline_asm_spans)
    operand_spans = tuple(
        operand
        for asm_span in inline_asm_spans
        for operand in _asm_operand_expression_spans(body, asm_span)
    )
    executable_characters = list(executable_body)
    for span in operand_spans:
        executable_characters[span.start() : span.end()] = lexical_body[
            span.start() : span.end()
        ]
    executable_body = "".join(executable_characters)
    cp_async_counts = tuple(
        _inline_asm_cp_async_count(body[span.start() : span.end()])
        for span in inline_asm_spans
    )
    cp_async_inline_asm_occurrences = sum(item or 0 for item in cp_async_counts)
    unknown_inline_asm_spans = tuple(
        span
        for span, count in zip(inline_asm_spans, cp_async_counts, strict=True)
        if count is None
    )
    recognized_call_spans: list[Any] = []
    for pattern in (_WGMMA, _ALL_REDUCE, _CP_ASYNC, _SETMAXNREG):
        recognized_call_spans.extend(pattern.finditer(executable_body))
    for pattern in (_TMA_LOAD, _TMA_STORE):
        recognized_call_spans.extend(pattern.finditer(executable_body))
    for name in ("cosf", "sinf", "expf", "tanhf", "erff", "rsqrtf"):
        recognized_call_spans.extend(
            re.finditer(rf"\b{re.escape(name)}\s*\(", executable_body)
        )
    for _kind, _fingerprint, pattern in _CONTROL_PATTERNS:
        recognized_call_spans.extend(pattern.finditer(executable_body))
    ordered_call_spans = sorted(
        recognized_call_spans, key=lambda item: (item.start(), item.end())
    )
    for previous, current in pairwise(ordered_call_spans):
        if current.start() < previous.end():
            raise ValueError(
                "generated CUDA occurrence ledger assigned overlapping recognized "
                f"call spans {previous.span()} and {current.span()}"
            )
    return _OccurrenceLedger(
        executable_body,
        inline_asm_spans,
        cp_async_inline_asm_occurrences,
        unknown_inline_asm_spans,
        tuple(ordered_call_spans),
    )


@dataclass(frozen=True)
class _Kernel:
    name: str
    parameters: str
    body: str
    threads: int | None
    min_blocks: int | None


def _kernels(source: str) -> tuple[_Kernel, ...]:
    result: list[_Kernel] = []
    lexical_source = _mask_lexical_noncode(source, preserve_extern_c=True)
    for match in _KERNEL_DEFINITION.finditer(lexical_source):
        _lexical_body, end = _balanced_block(lexical_source, match.end() - 1)
        body = source[match.end() : end - 1]
        result.append(
            _Kernel(
                match.group("name"),
                match.group("parameters"),
                body,
                None if match.group("threads") is None else int(match.group("threads")),
                (
                    None
                    if match.group("min_blocks") is None
                    else int(match.group("min_blocks"))
                ),
            )
        )
    return tuple(result)


def _selected_kernel(inputs: PhysicalArtifactInputs) -> _Kernel:
    source = inputs.compilation_artifact.generated_device_source or ""
    kernels = _kernels(source)
    if inputs.kernel_name is not None:
        matches = tuple(item for item in kernels if item.name == inputs.kernel_name)
    else:
        matches = kernels
    if len(matches) != 1:
        raise PhysicalArtifactIdentityError(
            "generated CUDA must expose exactly one selected kernel definition; "
            f"found {[item.name for item in matches]}"
        )
    return matches[0]


def _kernel_id(inputs: PhysicalArtifactInputs, kernel: _Kernel | None = None) -> str:
    if kernel is None:
        kernel = _selected_kernel(inputs)
    if kernel.name != inputs.kernel_name:
        raise ValueError("selected CUDA kernel does not match explicit kernel identity")
    return compiled_kernel_id(inputs)


def _parameter_count(parameters: str) -> int:
    stripped = parameters.strip()
    return 0 if not stripped or stripped == "void" else stripped.count(",") + 1


def _enclosing_function_body_start(source: str, position: int) -> int | None:
    """Find the owning function body for an offset in masked C/C++ source."""

    brace_stack: list[int] = []
    for offset, char in enumerate(source[:position]):
        if char == "{":
            brace_stack.append(offset)
        elif char == "}" and brace_stack:
            brace_stack.pop()
    control_names = {"if", "for", "while", "switch", "catch"}
    for opening in reversed(brace_stack):
        cursor = opening - 1
        while cursor >= 0 and source[cursor].isspace():
            cursor -= 1
        if cursor < 0 or source[cursor] != ")":
            continue
        depth = 0
        parameter_open = None
        while cursor >= 0:
            if source[cursor] == ")":
                depth += 1
            elif source[cursor] == "(":
                depth -= 1
                if depth == 0:
                    parameter_open = cursor
                    break
            cursor -= 1
        if parameter_open is None:
            continue
        name_match = re.search(r"([A-Za-z_]\w*)\s*$", source[:parameter_open])
        if name_match is None or name_match.group(1) in control_names:
            continue
        return opening + 1
    return None


def _launch_stack_window(source: str, call_start: int) -> str | None:
    function_start = _enclosing_function_body_start(source, call_start)
    if function_start is None:
        return None
    function_prefix = source[function_start:call_start]
    characters = list(function_prefix)
    depth = 0
    for position, char in enumerate(function_prefix):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return None
        elif depth and char not in {"\n", "\r"}:
            characters[position] = " "
    # The generated launch call must itself be a direct statement of the owning
    # wrapper.  Nested launch/control scopes require a real C++ AST to resolve.
    if depth != 0:
        return None
    window = "".join(characters)
    boundaries = [0]
    boundaries.extend(
        match.end()
        for match in _STACK_DECLARATION.finditer(window)
        if _is_statement_root(window, match.start())
    )
    boundaries.extend(match.end() for match in _FFI_CALL.finditer(window))
    return window[max(boundaries) :]


def _is_statement_root(source: str, position: int) -> bool:
    boundary = max(
        source.rfind(";", 0, position),
        source.rfind("{", 0, position),
        source.rfind("}", 0, position),
    )
    return not source[boundary + 1 : position].strip()


def _matching_parenthesis_end(source: str, opening: int) -> int | None:
    depth = 0
    for position in range(opening, len(source)):
        if source[position] == "(":
            depth += 1
        elif source[position] == ")":
            depth -= 1
            if depth == 0:
                return position + 1
            if depth < 0:
                return None
    return None


def _is_unconditional_ffi_invocation(
    source: str, call_start: int, call_opening: int
) -> bool:
    """Accept direct calls and TVM's unconditional error-check guard only."""

    if _is_statement_root(source, call_start):
        return True
    boundary = max(
        source.rfind(";", 0, call_start),
        source.rfind("{", 0, call_start),
        source.rfind("}", 0, call_start),
    )
    prefix = source[boundary + 1 : call_start]
    if re.fullmatch(r"\s*if\s*\(\s*", prefix) is None:
        return False
    call_end = _matching_parenthesis_end(source, call_opening)
    if call_end is None:
        return False
    body_open = source.find("{", call_end)
    if body_open < 0:
        return False
    return re.fullmatch(r"\s*!=\s*0\s*\)\s*", source[call_end:body_open]) is not None


def _host_launch(
    source: str,
    kernel: _Kernel,
    *,
    expected_grid: tuple[object, object, object] | None = None,
    expected_dynamic_smem: int | None = None,
) -> tuple[
    tuple[int, int, int] | None,
    tuple[int, int, int] | None,
    int | None,
]:
    call = re.compile(
        rf"TVMFFIFunctionCall\({re.escape(kernel.name)}_packed\s*,"
        r"\s*\(TVMFFIAny\*\)\s*stack_ffi_any\s*,\s*(?P<count>\d+)\s*,"
    )
    lexical_source = _mask_lexical_noncode(source)
    matches = tuple(call.finditer(lexical_source))
    if len(matches) != 1:
        return None, None, None
    match = matches[0]
    call_opening = lexical_source.find("(", match.start(), match.end())
    if call_opening < 0 or not _is_unconditional_ffi_invocation(
        lexical_source, match.start(), call_opening
    ):
        return None, None, None
    count = int(match.group("count"))
    parameter_count = _parameter_count(kernel.parameters)
    window = _launch_stack_window(lexical_source, match.start())
    if window is None:
        return None, None, None
    extra_count = count - parameter_count
    if extra_count not in {4, 5, 6, 7}:
        return None, None, None
    required = tuple(range(parameter_count, parameter_count + extra_count))
    assignments: dict[int, list[re.Match[str]]] = defaultdict(list)
    for assignment in _STACK_ANY_ASSIGNMENT.finditer(window):
        if not _is_statement_root(window, assignment.start()):
            continue
        assignments[int(assignment.group("index"))].append(assignment)
    values: dict[int, int] = {}
    for index in required:
        owned = assignments[index]
        if len(owned) != 1:
            return None, None, None
        constant = _STACK_ASSIGNMENT.fullmatch(owned[0].group(0))
        if constant is None:
            return None, None, None
        values[index] = int(constant.group("value"))
    candidates = []
    for grid_rank in (1, 2, 3):
        for has_dynamic_smem in (False, True):
            if grid_rank + 3 + int(has_dynamic_smem) != extra_count:
                continue
            grid_values = tuple(
                values[parameter_count + index] for index in range(grid_rank)
            )
            grid = (*grid_values, *((1,) * (3 - grid_rank)))
            block_start = parameter_count + grid_rank
            block = tuple(values[block_start + index] for index in range(3))
            dynamic_smem = (
                values[block_start + 3] if has_dynamic_smem else 0
            )
            candidates.append((grid, block, dynamic_smem, has_dynamic_smem))

    concrete_expected_grid = (
        expected_grid
        if expected_grid is not None
        and all(type(item) is int and item > 0 for item in expected_grid)
        else None
    )
    matching_dynamic = (
        [item for item in candidates if item[2] == expected_dynamic_smem]
        if type(expected_dynamic_smem) is int and expected_dynamic_smem >= 0
        else []
    )
    if len(matching_dynamic) == 1:
        candidates = matching_dynamic
    elif concrete_expected_grid is not None:
        candidates = [
            item for item in candidates if item[0] == concrete_expected_grid
        ]
    elif len(candidates) > 1:
        # Preserve the historical ABI interpretation when the semantic launch
        # cannot disambiguate a higher-rank zero-SMEM launch from a lower-rank
        # launch carrying an explicit dynamic-SMEM argument.
        dynamic_candidates = [item for item in candidates if item[3]]
        candidates = dynamic_candidates if len(dynamic_candidates) == 1 else []
    if len(candidates) != 1:
        return None, None, None
    grid, block, dynamic_smem, _has_dynamic_smem = candidates[0]
    return grid, block, dynamic_smem


def _top_level_matches(
    pattern: re.Pattern[str] | ArtifactPatternProvider, source: str
) -> tuple[Any, ...]:
    """Return matches that are not nested in another compound statement."""

    matches = tuple(pattern.finditer(source))
    result: list[Any] = []
    depth = 0
    position = 0
    for match in matches:
        while position < match.start():
            if source[position] == "{":
                depth += 1
            elif source[position] == "}":
                depth -= 1
            position += 1
        statement_boundary = max(
            source.rfind(";", 0, match.start()),
            source.rfind("{", 0, match.start()),
            source.rfind("}", 0, match.start()),
        )
        statement_prefix = source[statement_boundary + 1 : match.start()]
        if depth == 0 and statement_prefix.strip() in {"", "tl::"}:
            result.append(match)
    return tuple(result)


def _partition_leaves(
    block: str, low: int, high: int
) -> tuple[tuple[int, int, str, int], ...]:
    partition_matches = _top_level_matches(_THREAD_LT_IF, block)
    if len(partition_matches) == 1:
        match = partition_matches[0]
        split = int(match.group("split"))
        if low < split < high:
            first, after_first = _balanced_block(block, match.end() - 1)
            else_match = re.match(r"\s*else\s*\{", block[after_first:])
            if else_match is not None:
                second_open = after_first + else_match.end() - 1
                second, _after_second = _balanced_block(block, second_open)
                return (
                    *_partition_leaves(first, low, split),
                    *_partition_leaves(second, split, high),
                )
    directives = _top_level_matches(_SETMAXNREG, block)
    if len(directives) == 1:
        directive = directives[0]
        return (
            (
                low,
                high,
                directive.group("action"),
                int(directive.group("registers")),
            ),
        )
    return ()


def _thread_groups(
    kernel: _Kernel,
    kernel_id: str,
    source: FactSource,
    ledger: _OccurrenceLedger,
) -> tuple[
    tuple[PhysicalThreadGroup, ...],
    tuple[PhysicalRegisterPolicyEvidence, ...],
    tuple[Diagnostic, ...],
]:
    if kernel.threads is None:
        return (
            (),
            (),
            (
                _diagnostic(
                    "VNEXT_CUDA_LAUNCH_BOUNDS_MISSING",
                    "generated CUDA did not expose a physical block size",
                ),
            ),
        )
    cta_id = _id("thread_group", kernel_id, "cta", 0, kernel.threads)
    groups: list[PhysicalThreadGroup] = [
        PhysicalThreadGroup(
            cta_id,
            kernel_id,
            "cta",
            ((0, kernel.threads - 1),),
            source,
        )
    ]
    policies: list[PhysicalRegisterPolicyEvidence] = []
    diagnostics: list[Diagnostic] = []
    leaves = _partition_leaves(ledger.executable_body, 0, kernel.threads)
    directives = tuple(_SETMAXNREG.finditer(ledger.executable_body))
    if directives and len(leaves) != len(directives):
        diagnostics.append(
            _diagnostic(
                "VNEXT_CUDA_THREAD_PARTITION_PARTIAL",
                "setmaxnreg directives could not all be assigned to disjoint thread ranges",
                directive_count=len(directives),
                recovered_leaf_count=len(leaves),
            )
        )
    for low, high, action, registers in leaves:
        role = "producer_warpgroup" if action == "dealloc" else "consumer_warpgroup"
        group_id = _id("thread_group", kernel_id, role, low, high)
        groups.append(
            PhysicalThreadGroup(
                group_id,
                kernel_id,
                role,
                ((low, high - 1),),
                source,
            )
        )
        policies.append(
            PhysicalRegisterPolicyEvidence(
                _id("register_policy", group_id, registers),
                group_id,
                registers,
                "setmaxnreg",
                source,
            )
        )
    return tuple(groups), tuple(policies), tuple(diagnostics)


_DECLARATION_ATTRIBUTE = re.compile(r"\b(?:alignas|__align__)\s*\([^()]*\)")


def _declaration_specifier_tokens_are_valid(text: str) -> bool:
    """Recognize generated-CUDA declaration prefixes in linear time.

    This is intentionally a small lexical recognizer, not a C++ parser.  The
    previous nested regular expression had exponential failure behavior on a
    long non-declaration statement.  Unknown syntax remains conservatively
    classified as non-declaration.
    """

    position = 0
    saw_token = False
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            return saw_token
        if text[position] in "*&":
            saw_token = True
            position += 1
            continue
        if not (text[position].isalpha() or text[position] == "_"):
            return False
        saw_token = True
        position += 1
        while position < len(text) and (
            text[position].isalnum() or text[position] == "_"
        ):
            position += 1
        while text.startswith("::", position):
            position += 2
            if position == len(text) or not (
                text[position].isalpha() or text[position] == "_"
            ):
                return False
            position += 1
            while position < len(text) and (
                text[position].isalnum() or text[position] == "_"
            ):
                position += 1
        template_start = position
        while template_start < len(text) and text[template_start].isspace():
            template_start += 1
        if template_start < len(text) and text[template_start] == "<":
            depth = 0
            position = template_start
            while position < len(text):
                char = text[position]
                if char in ";{}=":
                    return False
                if char == "<":
                    depth += 1
                elif char == ">":
                    depth -= 1
                    if depth == 0:
                        position += 1
                        break
                position += 1
            if depth != 0:
                return False
    return saw_token


def _looks_like_declaration_specifiers(prefix: str) -> bool:
    cleaned = _DECLARATION_ATTRIBUTE.sub(" ", prefix).strip()
    if not cleaned or any(char in cleaned for char in '=[]+/%|^!?"'):
        return False
    if "->" in cleaned or "." in cleaned:
        return False
    first = re.match(r"[A-Za-z_]\w*", cleaned)
    if first is None or first.group(0) in {
        "if",
        "for",
        "while",
        "switch",
        "return",
        "case",
        "goto",
    }:
        return False
    return _declaration_specifier_tokens_are_valid(cleaned)


def _top_level_comma_offsets(statement: str) -> tuple[int, ...]:
    offsets: list[int] = []
    round_depth = square_depth = brace_depth = angle_depth = 0
    for offset, char in enumerate(statement):
        if char == "(":
            round_depth += 1
        elif char == ")":
            round_depth = max(0, round_depth - 1)
        elif char == "[":
            square_depth += 1
        elif char == "]":
            square_depth = max(0, square_depth - 1)
        elif char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth = max(0, brace_depth - 1)
        elif char == "<":
            angle_depth += 1
        elif char == ">" and angle_depth:
            angle_depth -= 1
        elif char == "," and not any(
            (round_depth, square_depth, brace_depth, angle_depth)
        ):
            offsets.append(offset)
    return tuple(offsets)


def _array_declaration_match_starts(body: str) -> frozenset[int]:
    """Return array declarators, excluding array-index expressions.

    Generated CUDA uses a regular declaration subset, but declarations may contain
    attributes, restrict qualifiers, and comma-separated declarators.  Classifying
    the complete semicolon statement keeps those declarators together and prevents
    a qualifier whitelist from silently becoming the ownership rule.
    """

    declarations: set[int] = set()
    statement_start = 0
    for terminator in re.finditer(r"[;{}]", body):
        statement_end = terminator.start()
        statement = body[statement_start:statement_end]
        matches = tuple(_SCALAR_INDEX_ACCESS.finditer(statement))
        if matches:
            first = matches[0]
            if _looks_like_declaration_specifiers(statement[: first.start()]):
                boundaries = (-1, *_top_level_comma_offsets(statement), len(statement))
                for left, right in pairwise(boundaries):
                    segment_start = left + 1
                    segment = statement[segment_start:right]
                    segment_matches = tuple(_SCALAR_INDEX_ACCESS.finditer(segment))
                    if not segment_matches:
                        continue
                    declarator = segment_matches[0]
                    equals = segment.find("=")
                    if equals >= 0 and equals < declarator.start():
                        continue
                    if left >= 0:
                        declarator_prefix = segment[: declarator.start()].strip()
                        if (
                            declarator_prefix
                            and re.fullmatch(
                                r"(?:(?:const|volatile|restrict|__restrict__)\s+|[*&]\s*)*",
                                declarator_prefix,
                            )
                            is None
                        ):
                            continue
                    declarations.add(
                        statement_start + segment_start + declarator.start()
                    )
        statement_start = terminator.end()
    return frozenset(declarations)


def _instruction_groups(
    kernel_id: str,
    source: FactSource,
    ledger: _OccurrenceLedger,
) -> tuple[PhysicalInstructionGroup, ...]:
    body = ledger.executable_body
    fingerprints: dict[tuple[str, str], list[str]] = defaultdict(list)
    for match in _WGMMA.finditer(body):
        fingerprint = (
            f"wgmma.{match.group('mode')}."
            f"{match.group('a').lower()}.{match.group('b').lower()}."
            f"{match.group('acc').lower()}."
            f"m{match.group('m')}n{match.group('n')}k{match.group('k')}"
        )
        fingerprints[("tensor_core", fingerprint)].append(fingerprint)
    for name, pattern in (
        ("tma.load", _TMA_LOAD),
        ("tma.store", _TMA_STORE),
    ):
        count = len(tuple(pattern.finditer(body)))
        if count:
            fingerprints[("tma", name)].extend((name,) * count)
    for match in _ALL_REDUCE.finditer(body):
        fingerprint = (
            f"allreduce.{match.group('operator').lower()}."
            f"width{match.group('width')}.offset{match.group('offset')}."
            f"participants{match.group('participants')}"
        )
        fingerprints[("cuda_core", fingerprint)].append(fingerprint)
    vector_matches = tuple(_VECTOR_ACCESS.finditer(body))
    vector_types = tuple(sorted({item.group("type") for item in vector_matches}))
    if vector_types:
        fingerprint = "vector_ldst:" + ",".join(vector_types)
        fingerprints[("load_store", fingerprint)].extend(
            (fingerprint,) * len(vector_matches)
        )
    scalar_index_matches = tuple(
        match
        for match in _SCALAR_INDEX_ACCESS.finditer(body)
        if match.start() not in _array_declaration_match_starts(body)
    )
    scalar_occurrences = (
        len(scalar_index_matches)
        + len(tuple(_SCALAR_CAST_ACCESS.finditer(body)))
        + len(tuple(_SCALAR_NAMED_CAST_ACCESS.finditer(body)))
    )
    if scalar_occurrences:
        fingerprint = "scalar_ldst"
        fingerprints[("load_store", fingerprint)].extend(
            (fingerprint,) * scalar_occurrences
        )
    cp_async_occurrences = (
        len(tuple(_CP_ASYNC.finditer(body))) + ledger.cp_async_inline_asm_occurrences
    )
    if cp_async_occurrences:
        fingerprint = "cp_async.global_to_shared"
        fingerprints[("load_store", fingerprint)].extend(
            (fingerprint,) * cp_async_occurrences
        )
    sfu_matches = {
        name: tuple(re.finditer(rf"\b{re.escape(name)}\s*\(", body))
        for name in ("cosf", "sinf", "expf", "tanhf", "erff", "rsqrtf")
    }
    sfu_names = tuple(name for name, matches in sfu_matches.items() if matches)
    if sfu_names:
        fingerprint = "sfu:" + ",".join(sfu_names)
        fingerprints[("sfu", fingerprint)].extend(
            (fingerprint,) * sum(len(sfu_matches[name]) for name in sfu_names)
        )
    return tuple(
        PhysicalInstructionGroup(
            _id("instruction_group", kernel_id, kind, fingerprint),
            kernel_id,
            kind,
            (fingerprint,),
            FactSource(
                kind=source.kind,
                extractor_id=source.extractor_id,
                checkpoint=source.checkpoint,
                confidence=source.confidence,
                details={
                    **dict(source.details),
                    "source_occurrences": len(occurrences),
                    "coverage_signature": f"instruction:{kind}:{fingerprint}",
                },
                source_ref=source.source_ref,
                extractor_version=source.extractor_version,
            ),
        )
        for (kind, fingerprint), occurrences in fingerprints.items()
    )


def _unknown_groups(
    kernel_id: str,
    source: FactSource,
    ledger: _OccurrenceLedger,
) -> tuple[PhysicalUnknownGroup, ...]:
    generic_body = _mask_spans(ledger.executable_body, ledger.recognized_call_spans)
    unknown_tl_matches = tuple(_TL_CALL.finditer(generic_body))
    unknown_tl_calls = {f"tl::{match.group('name')}" for match in unknown_tl_matches}
    generic_exclusions = {
        "if",
        "for",
        "while",
        "switch",
        "sizeof",
        "alignof",
        "reinterpret_cast",
        "static_cast",
        "const_cast",
        "dynamic_cast",
        "__syncthreads",
        "__align__",
        "cosf",
        "sinf",
        "expf",
        "tanhf",
        "erff",
        "rsqrtf",
        "bool",
        "char",
        "uchar",
        "short",
        "int",
        "uint",
        "int64_t",
        "uint64_t",
        "half_t",
        "float",
        "double",
        "dim3",
    }
    unknown_generic_matches = tuple(
        match
        for match in _GENERIC_CALL.finditer(generic_body)
        if not match.group("name").startswith("tl::")
        and match.group("name") not in generic_exclusions
        and match.group("name") not in {"__asm__", "asm", "__volatile__"}
    )
    unknown_generic_calls = {match.group("name") for match in unknown_generic_matches}
    unknown_calls = tuple(sorted(unknown_tl_calls | unknown_generic_calls))
    groups: list[PhysicalUnknownGroup] = []
    if unknown_calls:
        groups.append(
            PhysicalUnknownGroup(
                _id("unknown_group", kernel_id, "unclassified_calls", unknown_calls),
                kernel_id,
                "instruction_or_control",
                "generated device calls were observed but no versioned physical "
                "fingerprint owns them",
                FactSource(
                    kind=source.kind,
                    extractor_id=source.extractor_id,
                    checkpoint=source.checkpoint,
                    confidence=source.confidence,
                    details={
                        **dict(source.details),
                        "unclassified_call_names": unknown_calls,
                        "source_occurrences": (
                            len(unknown_tl_matches) + len(unknown_generic_matches)
                        ),
                        "coverage_signature": "unknown:unclassified_calls",
                    },
                    source_ref=source.source_ref,
                    extractor_version=source.extractor_version,
                ),
            )
        )
    unknown_asm_count = len(ledger.unknown_inline_asm_spans)
    if unknown_asm_count:
        groups.append(
            PhysicalUnknownGroup(
                _id("unknown_group", kernel_id, "unclassified_inline_asm"),
                kernel_id,
                "instruction_or_control",
                "inline assembly was observed but no versioned physical fingerprint "
                "owns it",
                FactSource(
                    kind=source.kind,
                    extractor_id=source.extractor_id,
                    checkpoint=source.checkpoint,
                    confidence=source.confidence,
                    details={
                        **dict(source.details),
                        "source_occurrences": unknown_asm_count,
                        "coverage_signature": "unknown:unclassified_inline_asm",
                    },
                    source_ref=source.source_ref,
                    extractor_version=source.extractor_version,
                ),
            )
        )
    dataflow_spans = {
        (match.start(), match.end())
        for pattern in (
            _ARITHMETIC_ASSIGNMENT,
            _DATAFLOW_ASSIGNMENT,
            _INCREMENT_DECREMENT,
        )
        for match in pattern.finditer(ledger.executable_body)
    }
    arithmetic_count = len(dataflow_spans)
    if arithmetic_count:
        groups.append(
            PhysicalUnknownGroup(
                _id("unknown_group", kernel_id, "unclassified_arithmetic"),
                kernel_id,
                "cuda_core",
                "generated arithmetic/dataflow statements were observed but are not "
                "yet classified into a versioned CUDA-core fingerprint",
                FactSource(
                    kind=source.kind,
                    extractor_id=source.extractor_id,
                    checkpoint=source.checkpoint,
                    confidence=source.confidence,
                    details={
                        **dict(source.details),
                        "source_occurrences": arithmetic_count,
                        "coverage_signature": "unknown:unclassified_arithmetic",
                    },
                    source_ref=source.source_ref,
                    extractor_version=source.extractor_version,
                ),
            )
        )
    return tuple(groups)


def _control_groups(
    kernel_id: str,
    source: FactSource,
    ledger: _OccurrenceLedger,
) -> tuple[PhysicalControlGroup, ...]:
    groups: list[PhysicalControlGroup] = []
    for kind, fingerprint, pattern in _CONTROL_PATTERNS:
        count = len(tuple(pattern.finditer(ledger.executable_body)))
        if not count:
            continue
        groups.append(
            PhysicalControlGroup(
                _id("control_group", kernel_id, kind, fingerprint),
                kernel_id,
                kind,
                (),
                FactSource(
                    kind=source.kind,
                    extractor_id=source.extractor_id,
                    checkpoint=source.checkpoint,
                    confidence=source.confidence,
                    details={
                        **dict(source.details),
                        "source_occurrences": count,
                        "coverage_signature": f"control:{kind}:{fingerprint}",
                    },
                    source_ref=source.source_ref,
                    extractor_version=source.extractor_version,
                ),
            )
        )
    return tuple(groups)


def _buffer_scope(bundle: AnalysisPlanBundle, access_id: str) -> str | None:
    accesses = {item.id: item for item in bundle.semantic.accesses}
    buffers = {item.id: item for item in bundle.semantic.buffers}
    access = accesses.get(access_id)
    if access is None:
        return None
    buffer = buffers.get(access.buffer_id)
    return None if buffer is None else buffer.scope


def _action_for_operation(bundle: AnalysisPlanBundle, operation_id: str) -> str | None:
    matches = tuple(
        action.id
        for action in bundle.candidate_actions
        if operation_id in action.operation_ids
    )
    return matches[0] if len(matches) == 1 else None


def _region_within(
    bundle: AnalysisPlanBundle, region_id: str, ancestor_id: str
) -> bool:
    regions = {item.id: item for item in bundle.semantic.regions}
    current: str | None = region_id
    seen: set[str] = set()
    while current is not None and current not in seen:
        if current == ancestor_id:
            return True
        seen.add(current)
        region = regions.get(current)
        current = None if region is None else region.parent_id
    return False


def _actor_assignments(
    bundle: AnalysisPlanBundle,
    thread_groups: tuple[PhysicalThreadGroup, ...],
) -> tuple[
    tuple[SemanticPhysicalBinding, ...],
    tuple[tuple[str, str], ...],
    dict[str, str],
]:
    intents = tuple(
        evidence
        for evidence in bundle.derived_evidence
        if isinstance(evidence.payload, ActorIntentEvidence)
    )
    groups_by_role = {
        "producer": tuple(
            item for item in thread_groups if item.kind == "producer_warpgroup"
        ),
        "consumer": tuple(
            item for item in thread_groups if item.kind == "consumer_warpgroup"
        ),
    }
    bindings: list[SemanticPhysicalBinding] = []
    actor_groups: dict[str, str] = {}
    for role in ("producer", "consumer"):
        role_intents = tuple(item for item in intents if item.payload.role == role)
        role_groups = groups_by_role[role]
        if len(role_intents) != len(role_groups):
            continue
        for evidence, group in zip(role_intents, role_groups, strict=False):
            binding_id = _id("binding", "actor", evidence.payload.region_id, group.id)
            bindings.append(
                SemanticPhysicalBinding(
                    binding_id,
                    "actor",
                    "candidate",
                    (evidence.payload.region_id,),
                    (group.id,),
                    group.source,
                    0.8,
                    (evidence.id, group.id),
                )
            )
            actor_groups[evidence.payload.region_id] = group.id
    # Role/cardinality/order only establish a candidate actor association.  They
    # are not compiler proof that every enclosed semantic action executes on that
    # thread group, so Phase 2 must not promote them into compiled assignments.
    return tuple(bindings), (), actor_groups


def _normalized_dtype(dtype: str) -> str:
    return {
        "half": "float16",
        "half_t": "float16",
        "float": "float32",
        "double": "float64",
        "nv_bfloat16": "bfloat16",
        "bfloat16_t": "bfloat16",
    }.get(dtype.lower(), dtype.lower())


def _contraction_dtypes(
    bundle: AnalysisPlanBundle, operation: Any
) -> tuple[str, str, str] | None:
    accesses = {item.id: item for item in bundle.semantic.accesses}
    buffers = {item.id: item for item in bundle.semantic.buffers}
    read_dtypes: list[str] = []
    write_dtypes: list[str] = []
    for access_id in operation.access_ids:
        access = accesses.get(access_id)
        if access is None or access.buffer_id not in buffers:
            continue
        dtype = _normalized_dtype(buffers[access.buffer_id].dtype)
        if access.access_kind in {"read", "read_write"}:
            read_dtypes.append(dtype)
        if access.access_kind in {"write", "read_write"}:
            write_dtypes.append(dtype)
    if len(read_dtypes) < 2 or not write_dtypes:
        return None
    return read_dtypes[0], read_dtypes[1], write_dtypes[-1]


def _wgmma_descriptor(
    group: PhysicalInstructionGroup,
) -> tuple[str, tuple[str, str, str], tuple[int, int, int]] | None:
    match = re.fullmatch(
        r"wgmma\.(?P<mode>ss|rs)\.(?P<a>[^.]+)\.(?P<b>[^.]+)\."
        r"(?P<acc>[^.]+)\.m(?P<m>\d+)n(?P<n>\d+)k(?P<k>\d+)",
        group.instruction_fingerprints[0],
    )
    if match is None:
        return None
    return (
        match.group("mode"),
        (
            _normalized_dtype(match.group("a")),
            _normalized_dtype(match.group("b")),
            _normalized_dtype(match.group("acc")),
        ),
        (int(match.group("m")), int(match.group("n")), int(match.group("k"))),
    )


def _source_occurrences(group: PhysicalInstructionGroup) -> int | None:
    value = group.source.details.get("source_occurrences")
    return value if type(value) is int and value > 0 else None


def _occurrence_coverage(
    checkpoint: PhysicalCheckpoint,
    ledger: _OccurrenceLedger,
    groups: tuple[
        PhysicalInstructionGroup | PhysicalControlGroup | PhysicalUnknownGroup, ...
    ],
) -> PhysicalOccurrenceCoverage:
    counts: list[tuple[str, int]] = []
    signature_counts: dict[str, int] = defaultdict(int)
    for group in groups:
        count = group.source.details.get("source_occurrences")
        signature = physical_group_coverage_signature(group)
        if (
            type(count) is not int
            or count <= 0
            or type(signature) is not str
            or not signature
        ):
            raise ValueError(
                "generated executable group requires a typed occurrence signature"
            )
        counts.append((group.id, count))
        signature_counts[signature] += count
    observed = sum(count for _group_id, count in counts)
    return PhysicalOccurrenceCoverage(
        _id("occurrence_coverage", checkpoint.id, text_digest(ledger.executable_body)),
        checkpoint.id,
        text_digest(ledger.executable_body),
        observed,
        tuple(sorted(signature_counts.items())),
        tuple(sorted(counts)),
        checkpoint.source,
    )


def generated_cuda_occurrence_expectation(
    inputs: PhysicalArtifactInputs,
) -> tuple[str, int, tuple[tuple[str, int], ...]]:
    """Run the adapter-owned raw-source census independently of a graph extractor."""

    artifact = inputs.compilation_artifact
    source_text = artifact.generated_device_source or ""
    if artifact.target_kind != "cuda" or artifact.source_hash != text_digest(
        source_text
    ):
        raise ValueError("generated CUDA census requires an exact source artifact")
    kernel = _selected_kernel(inputs)
    kernel_id = _kernel_id(inputs, kernel)
    source = _source(
        "generated_cuda",
        "adapter.generated_cuda.occurrence_census",
        "1",
        f"generated_cuda:{artifact.source_hash}",
        artifact_digest=artifact.source_hash,
        kernel_name=kernel.name,
    )
    ledger = _occurrence_ledger(kernel.body)
    groups = (
        *_instruction_groups(kernel_id, source, ledger),
        *_control_groups(kernel_id, source, ledger),
        *_unknown_groups(kernel_id, source, ledger),
    )
    counts: dict[str, int] = defaultdict(int)
    for group in groups:
        signature = physical_group_coverage_signature(group)
        count = group.source.details.get("source_occurrences")
        if type(signature) is not str or type(count) is not int or count <= 0:
            raise ValueError("generated CUDA census produced an invalid signature")
        counts[signature] += count
    return (
        text_digest(ledger.executable_body),
        sum(counts.values()),
        tuple(sorted(counts.items())),
    )


def _policy_matches_wgmma(
    policy: MmaLoweringPolicyEvidence,
    semantic_dtypes: tuple[str, str, str],
    operation_shape: tuple[int, int, int] | None,
    descriptor: tuple[str, tuple[str, str, str], tuple[int, int, int]],
) -> bool:
    _mode, physical_dtypes, instruction_shape = descriptor
    if policy.instruction_identity not in {"cuda.wgmma", "wgmma"}:
        return False
    if (
        semantic_dtypes != physical_dtypes
        or operation_shape is None
        or policy.thread_count != 128
    ):
        return False
    warp_m, warp_n, warp_k = policy.warp_tile
    instruction_m, instruction_n, instruction_k = instruction_shape
    operation_m, operation_n, operation_k = operation_shape
    if not all(
        extent >= instruction and extent % instruction == 0
        for extent, instruction in zip(operation_shape, instruction_shape, strict=True)
    ):
        return False
    if not (
        warp_k >= instruction_k
        and warp_k % instruction_k == 0
        and operation_k % warp_k == 0
        and operation_m % warp_m == 0
        and operation_n % warp_n == 0
    ):
        return False
    return any(
        (effective_m := warp_m * m_partitions) == operation_m
        and (effective_n := warp_n * n_partitions) == operation_n
        and effective_m >= instruction_m
        and effective_m % instruction_m == 0
        and effective_n >= instruction_n
        and effective_n % instruction_n == 0
        for m_partitions, n_partitions in ((1, 4), (2, 2), (4, 1))
    )


def _operation_contraction_shape(operation: Any) -> tuple[int, int, int] | None:
    payload = getattr(operation, "primitive_payload", None)
    if payload is None:
        return None
    values = {
        argument.name: argument.literal
        for argument in payload.arguments
        if argument.name in {"m", "n", "k"}
        and type(argument.literal) is int
        and argument.literal > 0
    }
    if set(values) != {"m", "n", "k"}:
        return None
    return values["m"], values["n"], values["k"]


def _physical_actor_group(
    bundle: AnalysisPlanBundle,
    operation: Any,
    thread_groups: tuple[PhysicalThreadGroup, ...],
    actor_groups: dict[str, str],
) -> PhysicalThreadGroup | None:
    matches = tuple(
        group_id
        for actor_region, group_id in actor_groups.items()
        if _region_within(bundle, operation.region_id, actor_region)
    )
    if len(set(matches)) != 1:
        return None
    group_id = matches[0]
    return next((item for item in thread_groups if item.id == group_id), None)


def _actor_refined_policy_matches_wgmma(
    policy: MmaLoweringPolicyEvidence,
    semantic_dtypes: tuple[str, str, str],
    operation_shape: tuple[int, int, int] | None,
    actor_group: PhysicalThreadGroup | None,
    cta_group: PhysicalThreadGroup | None,
    descriptor: tuple[str, tuple[str, str, str], tuple[int, int, int]],
) -> bool:
    if (
        actor_group is None
        or actor_group.kind != "consumer_warpgroup"
        or cta_group is None
        or cta_group.kind != "cta"
    ):
        return False
    participant_count = sum(high - low + 1 for low, high in actor_group.thread_ranges)
    cta_participant_count = sum(high - low + 1 for low, high in cta_group.thread_ranges)
    if (
        participant_count != 128
        or policy.thread_count == participant_count
        or policy.thread_count != cta_participant_count
    ):
        return False
    if policy.instruction_identity not in {"cuda.wgmma", "wgmma"}:
        return False
    _mode, physical_dtypes, instruction_shape = descriptor
    if semantic_dtypes != physical_dtypes or operation_shape is None:
        return False
    return all(
        extent >= instruction and extent % instruction == 0
        for extent, instruction in zip(operation_shape, instruction_shape, strict=True)
    )


def _contraction_bindings(
    bundle: AnalysisPlanBundle,
    instruction_groups: tuple[PhysicalInstructionGroup, ...],
    thread_groups: tuple[PhysicalThreadGroup, ...] = (),
    actor_groups: dict[str, str] | None = None,
) -> tuple[tuple[SemanticPhysicalBinding, ...], tuple[str, ...]]:
    actor_groups = {} if actor_groups is None else actor_groups
    cta_groups = tuple(item for item in thread_groups if item.kind == "cta")
    cta_group = cta_groups[0] if len(cta_groups) == 1 else None
    groups_by_mode: dict[
        str,
        list[
            tuple[
                PhysicalInstructionGroup,
                tuple[str, tuple[str, str, str], tuple[int, int, int]],
            ]
        ],
    ] = defaultdict(list)
    for group in instruction_groups:
        descriptor = _wgmma_descriptor(group)
        if descriptor is not None:
            groups_by_mode[descriptor[0]].append((group, descriptor))
    policies_by_operation: dict[str, list[Any]] = defaultdict(list)
    for evidence in bundle.derived_evidence:
        if isinstance(evidence.payload, MmaLoweringPolicyEvidence):
            policies_by_operation[evidence.payload.operation_id].append(evidence)
    pending: list[
        tuple[Any, str, Any, PhysicalThreadGroup | None, PhysicalInstructionGroup]
    ] = []
    unresolved: list[str] = []
    for operation in bundle.semantic.operations:
        if operation.kind != "contraction" or len(operation.access_ids) < 2:
            continue
        lhs_scope = _buffer_scope(bundle, operation.access_ids[0])
        rhs_scope = _buffer_scope(bundle, operation.access_ids[1])
        mode = (
            "ss"
            if lhs_scope in {"shared", "dynamic_shared"}
            and rhs_scope in {"shared", "dynamic_shared"}
            else "rs"
            if lhs_scope in {"fragment", "register", "local"}
            and rhs_scope in {"shared", "dynamic_shared"}
            else None
        )
        policies = tuple(policies_by_operation.get(operation.id, ()))
        semantic_dtypes = _contraction_dtypes(bundle, operation)
        operation_shape = _operation_contraction_shape(operation)
        actor_group = (
            _physical_actor_group(bundle, operation, thread_groups, actor_groups)
            if actor_groups
            else None
        )
        action_id = _action_for_operation(bundle, operation.id)
        matches = (
            ()
            if mode is None or len(policies) != 1 or semantic_dtypes is None
            else tuple(
                group
                for group, descriptor in groups_by_mode[mode]
                if _policy_matches_wgmma(
                    policies[0].payload,
                    semantic_dtypes,
                    operation_shape,
                    descriptor,
                )
                or _actor_refined_policy_matches_wgmma(
                    policies[0].payload,
                    semantic_dtypes,
                    operation_shape,
                    actor_group,
                    cta_group,
                    descriptor,
                )
            )
        )
        if (
            action_id is None
            or len(matches) != 1
            or _source_occurrences(matches[0]) != 1
        ):
            unresolved.append(operation.id)
            continue
        pending.append((operation, action_id, policies[0], actor_group, matches[0]))
    claims: dict[str, int] = defaultdict(int)
    for _operation, _action_id, _policy, _actor_group, group in pending:
        claims[group.id] += 1
    bindings: list[SemanticPhysicalBinding] = []
    for operation, action_id, policy, actor_group, group in pending:
        if claims[group.id] != 1:
            unresolved.append(operation.id)
            continue
        bindings.append(
            SemanticPhysicalBinding(
                _id("binding", "contraction", operation.id, group.id),
                "action",
                "candidate",
                (action_id,),
                (group.id,),
                group.source,
                0.9,
                (
                    operation.id,
                    policy.id,
                    *((actor_group.id,) if actor_group is not None else ()),
                    group.id,
                ),
            )
        )
    return tuple(bindings), tuple(unresolved)


def _copy_direction(bundle: AnalysisPlanBundle, operation: Any) -> str:
    accesses = {item.id: item for item in bundle.semantic.accesses}
    reads = tuple(
        item
        for item in operation.access_ids
        if item in accesses and accesses[item].access_kind in {"read", "read_write"}
    )
    writes = tuple(
        item
        for item in operation.access_ids
        if item in accesses and accesses[item].access_kind in {"write", "read_write"}
    )
    if not reads or not writes:
        return "unknown"
    source_scope = _buffer_scope(bundle, reads[0])
    target_scope = _buffer_scope(bundle, writes[-1])
    shared = {"shared", "dynamic_shared"}
    register = {"fragment", "register", "local"}
    if source_scope == "global" and target_scope in shared:
        return "global_to_shared"
    if source_scope in shared and target_scope == "global":
        return "shared_to_global"
    if source_scope in shared and target_scope in register:
        return "shared_to_register"
    if source_scope in register and target_scope in shared:
        return "register_to_shared"
    if source_scope == "global" and target_scope in register:
        return "global_to_register"
    if source_scope in register and target_scope == "global":
        return "register_to_global"
    if source_scope in shared and target_scope in shared:
        return "shared_to_shared"
    return "unknown"


def _transport_evidence(
    bundle: AnalysisPlanBundle,
    instruction_groups: tuple[PhysicalInstructionGroup, ...],
) -> tuple[
    tuple[PhysicalTransportEvidence, ...],
    tuple[SemanticPhysicalBinding, ...],
    tuple[str, ...],
]:
    tma_load = tuple(
        item
        for item in instruction_groups
        if item.instruction_fingerprints == ("tma.load",)
    )
    tma_store = tuple(
        item
        for item in instruction_groups
        if item.instruction_fingerprints == ("tma.store",)
    )
    vector = tuple(
        item
        for item in instruction_groups
        if item.instruction_fingerprints[0].startswith("vector_ldst:")
    )
    scalar = tuple(
        item
        for item in instruction_groups
        if item.instruction_fingerprints == ("scalar_ldst",)
    )
    cp_async = tuple(
        item
        for item in instruction_groups
        if item.instruction_fingerprints == ("cp_async.global_to_shared",)
    )
    pending: list[tuple[Any, str, PhysicalInstructionGroup, str, str]] = []
    unresolved: list[str] = []
    for operation in bundle.semantic.operations:
        if operation.kind != "copy":
            continue
        direction = _copy_direction(bundle, operation)
        groups: tuple[PhysicalInstructionGroup, ...] = ()
        transport = "unknown"
        if direction == "global_to_shared" and len(tma_load) == 1:
            groups, transport = tma_load, "tma"
        elif direction == "shared_to_global" and len(tma_store) == 1:
            groups, transport = tma_store, "tma"
        elif direction == "global_to_shared" and len(cp_async) == 1:
            groups, transport = cp_async, "cp_async"
        elif direction != "unknown" and len(vector) == 1:
            groups, transport = vector, "vector_ldst"
        elif direction != "unknown" and len(scalar) == 1:
            groups, transport = scalar, "scalar_ldst"
        action_id = _action_for_operation(bundle, operation.id)
        if len(groups) != 1 or action_id is None or _source_occurrences(groups[0]) != 1:
            unresolved.append(operation.id)
            continue
        pending.append((operation, direction, groups[0], transport, action_id))
    claims: dict[str, int] = defaultdict(int)
    for _operation, _direction, group, _transport, _action_id in pending:
        claims[group.id] += 1
    transports: list[PhysicalTransportEvidence] = []
    bindings: list[SemanticPhysicalBinding] = []
    for operation, direction, group, transport, action_id in pending:
        if claims[group.id] != 1:
            unresolved.append(operation.id)
            continue
        transport_id = _id("transport", operation.id, group.id)
        transports.append(
            PhysicalTransportEvidence(
                transport_id,
                (operation.id, *operation.access_ids),
                (group.id,),
                transport,
                direction,
                group.instruction_fingerprints[0],
                group.source,
            )
        )
        bindings.append(
            SemanticPhysicalBinding(
                _id("binding", "copy", operation.id, group.id),
                "action",
                "candidate",
                (action_id,),
                (group.id,),
                group.source,
                0.8,
                (operation.id, transport_id, group.id),
            )
        )
    return tuple(transports), tuple(bindings), tuple(unresolved)


def _argument_literal(operation: Any, role: str) -> Any:
    payload = operation.primitive_payload
    if payload is None:
        return None
    matches = tuple(item.literal for item in payload.arguments if item.role == role)
    return matches[0] if len(matches) == 1 else None


def _reduction_evidence(
    bundle: AnalysisPlanBundle,
    instruction_groups: tuple[PhysicalInstructionGroup, ...],
    thread_groups: tuple[PhysicalThreadGroup, ...],
    actor_groups: dict[str, str],
) -> tuple[
    tuple[PhysicalReductionEvidence, ...],
    tuple[SemanticPhysicalBinding, ...],
    tuple[str, ...],
]:
    reduction_groups = tuple(
        item
        for item in instruction_groups
        if item.instruction_fingerprints[0].startswith("allreduce.")
    )
    thread_by_range = {
        (item.thread_ranges[0][0], item.thread_ranges[0][1] + 1): item
        for item in thread_groups
        if len(item.thread_ranges) == 1
    }
    pending: list[
        tuple[Any, PhysicalInstructionGroup, PhysicalThreadGroup, str | None]
    ] = []
    unresolved: list[str] = []
    for operation in bundle.semantic.operations:
        if operation.kind != "reduction":
            continue
        reducer = str(_argument_literal(operation, "reduction_kind") or "").lower()
        candidates = tuple(
            group
            for group in reduction_groups
            if group.instruction_fingerprints[0].startswith(f"allreduce.{reducer}.")
        )
        if not candidates:
            unresolved.append(operation.id)
            continue
        # Multiple generated copies remain candidates.  Prefer the group whose
        # thread range owns the semantic actor only when that ownership is provable;
        # otherwise preserve all candidates as an unknown topology diagnostic.
        group = candidates[0] if len(candidates) == 1 else None
        if group is None:
            matching_actor_groups = tuple(
                group_id
                for actor_region, group_id in actor_groups.items()
                if _region_within(bundle, operation.region_id, actor_region)
            )
            if len(set(matching_actor_groups)) == 1:
                actor_group = next(
                    item
                    for item in thread_groups
                    if item.id == matching_actor_groups[0]
                )
                actor_start = actor_group.thread_ranges[0][0]
                narrowed = tuple(
                    item
                    for item in candidates
                    if f".offset{actor_start}." in item.instruction_fingerprints[0]
                )
                group = narrowed[0] if len(narrowed) == 1 else None
        if group is None:
            unresolved.append(operation.id)
            continue
        fingerprint = group.instruction_fingerprints[0]
        match = re.search(
            r"offset(?P<offset>\d+)\.participants(?P<count>\d+)", fingerprint
        )
        participant = None
        if match is not None:
            key = (
                int(match.group("offset")),
                int(match.group("offset")) + int(match.group("count")),
            )
            participant = thread_by_range.get(key)
        if participant is None and len(thread_groups) == 1 and match is not None:
            only_group = thread_groups[0]
            expected_range = (
                int(match.group("offset")),
                int(match.group("offset")) + int(match.group("count")) - 1,
            )
            if only_group.thread_ranges == (expected_range,):
                participant = only_group
        if participant is None or _source_occurrences(group) != 1:
            unresolved.append(operation.id)
            continue
        pending.append(
            (operation, group, participant, _action_for_operation(bundle, operation.id))
        )
    claims: dict[str, int] = defaultdict(int)
    for _operation, group, _participant, _action_id in pending:
        claims[group.id] += 1
    evidence: list[PhysicalReductionEvidence] = []
    bindings: list[SemanticPhysicalBinding] = []
    for operation, group, participant, action_id in pending:
        if claims[group.id] != 1:
            unresolved.append(operation.id)
            continue
        reduction_id = _id("reduction", operation.id, group.id)
        evidence.append(
            PhysicalReductionEvidence(
                reduction_id,
                operation.id,
                (group.id,),
                "cta_allreduce",
                (participant.id,),
                group.source,
            )
        )
        if action_id is not None:
            bindings.append(
                SemanticPhysicalBinding(
                    _id("binding", "reduction", operation.id, group.id),
                    "action",
                    "candidate",
                    (action_id,),
                    (group.id,),
                    group.source,
                    0.9,
                    (operation.id, reduction_id, group.id),
                )
            )
    return tuple(evidence), tuple(bindings), tuple(unresolved)


def _launch_evidence_source(
    inputs: PhysicalArtifactInputs,
    generated_source: FactSource,
    *,
    host_grid: tuple[int, int, int] | None,
    host_block: tuple[int, int, int] | None,
    launch_bounds_block: tuple[int, int, int] | None,
    host_dynamic_smem: int | None,
) -> FactSource:
    explicit_launch_sources = (
        inputs.physical_grid_source,
        inputs.physical_block_source,
        inputs.cluster_source,
        inputs.dynamic_smem_source,
    )
    if not any(source is not None for source in explicit_launch_sources):
        return generated_source
    field_sources: dict[str, dict[str, str]] = {}

    def record(field: str, source: FactSource, *, explicit: bool = False) -> None:
        if explicit:
            source = _explicit_field_source(
                {field: source},
                extractor_id=ExplicitPhysicalExtractor.extractor_id,
            )
        field_sources[field] = {
            "kind": source.kind,
            "source_ref": source.source_ref or "",
            "extractor_id": source.extractor_id,
            "extractor_version": source.extractor_version or "",
        }

    if inputs.physical_grid is not None:
        assert inputs.physical_grid_source is not None
        record("grid", inputs.physical_grid_source, explicit=True)
    elif host_grid is not None:
        record("grid", generated_source)
    if inputs.physical_block is not None:
        assert inputs.physical_block_source is not None
        record("block", inputs.physical_block_source, explicit=True)
    elif host_block is not None or launch_bounds_block is not None:
        record("block", generated_source)
    if inputs.cluster is not None:
        assert inputs.cluster_source is not None
        record("cluster", inputs.cluster_source, explicit=True)
    if inputs.dynamic_smem_bytes is not None:
        assert inputs.dynamic_smem_source is not None
        record("dynamic_smem_bytes", inputs.dynamic_smem_source, explicit=True)
    elif host_dynamic_smem is not None:
        record("dynamic_smem_bytes", generated_source)
    source_ref = f"composed_physical:{content_digest(field_sources)}"
    return FactSource(
        kind="composed_physical",
        extractor_id="adapter.physical_launch.composer",
        checkpoint="composed_physical",
        confidence="high",
        details={"field_sources": field_sources},
        source_ref=source_ref,
        extractor_version="1",
    )


def _explicit_field_source(
    field_sources: dict[str, FactSource], *, extractor_id: str
) -> FactSource:
    details = {
        field: {
            "kind": source.kind,
            "source_ref": source.source_ref or "",
            "extractor_id": source.extractor_id,
            "extractor_version": source.extractor_version or "",
        }
        for field, source in sorted(field_sources.items())
    }
    return FactSource(
        kind="composed_physical",
        extractor_id=extractor_id,
        checkpoint="explicit_physical",
        confidence="exact",
        details={"field_sources": details},
        source_ref=f"composed_physical:{content_digest(details)}",
        extractor_version="1",
    )


class ExplicitPhysicalExtractor:
    """Own adapter/user supplied physical facts independently of compiler backends."""

    checkpoint_kind = "explicit_physical"
    extractor_id = "adapter.explicit_physical"
    extractor_version = "1"
    priority = 100

    def supports(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> bool:
        del bundle
        return any(
            value is not None
            for value in (
                inputs.physical_grid,
                inputs.physical_block,
                inputs.cluster,
                inputs.static_smem_bytes,
                inputs.dynamic_smem_bytes,
            )
        )

    def extract(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> PhysicalExtractionFragment:
        raw_field_sources = {
            field: source
            for field, value, source in (
                ("grid", inputs.physical_grid, inputs.physical_grid_source),
                ("block", inputs.physical_block, inputs.physical_block_source),
                ("cluster", inputs.cluster, inputs.cluster_source),
                (
                    "static_smem_bytes",
                    inputs.static_smem_bytes,
                    inputs.static_smem_source,
                ),
                (
                    "dynamic_smem_bytes",
                    inputs.dynamic_smem_bytes,
                    inputs.dynamic_smem_source,
                ),
            )
            if value is not None and source is not None
        }
        field_sources = {
            field: _explicit_field_source(
                {field: source}, extractor_id=self.extractor_id
            )
            for field, source in raw_field_sources.items()
        }
        checkpoints = tuple(
            PhysicalCheckpoint(
                _id("checkpoint", inputs.kernel_name, "explicit_physical", field),
                source,
                (),
                (bundle.semantic.root_region_id,),
            )
            for field, source in sorted(field_sources.items())
        )
        artifact = inputs.compilation_artifact
        generated_owner = (
            artifact.target_kind == "cuda"
            and artifact.generated_device_source is not None
            and bool(_kernels(artifact.generated_device_source))
        )
        binary_owner = artifact.binary_hash is not None
        diagnostics: list[Diagnostic] = []
        launches: tuple[PhysicalLaunchEvidence, ...] = ()
        if not generated_owner and (
            inputs.physical_grid is not None
            or inputs.physical_block is not None
            or inputs.cluster is not None
        ):
            if inputs.physical_grid is not None and inputs.physical_block is not None:
                launch_sources = {
                    field: field_sources[field]
                    for field in ("grid", "block", "cluster", "dynamic_smem_bytes")
                    if field in field_sources
                }
                kernel_id = compiled_kernel_id(inputs)
                launches = (
                    PhysicalLaunchEvidence(
                        _id(
                            "launch",
                            kernel_id,
                            inputs.physical_grid,
                            inputs.physical_block,
                        ),
                        kernel_id,
                        inputs.physical_grid,
                        inputs.physical_block,
                        inputs.cluster,
                        inputs.dynamic_smem_bytes,
                        _explicit_field_source(
                            launch_sources,
                            extractor_id="adapter.explicit_physical.launch",
                        ),
                    ),
                )
            else:
                diagnostics.append(
                    _diagnostic(
                        "VNEXT_EXPLICIT_LAUNCH_PARTIAL",
                        "explicit launch fields require both grid and block",
                        present_fields=tuple(
                            field
                            for field, value in (
                                ("grid", inputs.physical_grid),
                                ("block", inputs.physical_block),
                                ("cluster", inputs.cluster),
                            )
                            if value is not None
                        ),
                    )
                )
        allocations: list[PhysicalMemoryAllocationEvidence] = []
        if not binary_owner:
            for label, field, size in (
                ("static", "static_smem_bytes", inputs.static_smem_bytes),
                ("dynamic", "dynamic_smem_bytes", inputs.dynamic_smem_bytes),
            ):
                source = field_sources.get(field)
                if size is None or size == 0 or source is None:
                    continue
                allocations.append(
                    PhysicalMemoryAllocationEvidence(
                        _id("allocation", inputs.kernel_name, label, size),
                        None,
                        "shared",
                        size,
                        (),
                        replace(
                            source,
                            details={
                                **dict(source.details),
                                "allocation_kind": label,
                            },
                        ),
                    )
                )
        return PhysicalExtractionFragment(
            self.checkpoint_kind,
            checkpoints=checkpoints,
            launches=launches,
            memory_allocations=tuple(allocations),
            coverage_state="partial",
            diagnostics=tuple(diagnostics),
        )


class GeneratedCudaExtractor:
    checkpoint_kind = "generated_cuda"
    extractor_id = "tilelang.generated_cuda.structural"
    extractor_version = "5"
    priority = 100

    def supports(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> bool:
        del bundle
        source = inputs.compilation_artifact.generated_device_source
        if inputs.compilation_artifact.target_kind != "cuda" or not source:
            return False
        return bool(_kernels(source))

    def extract(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> PhysicalExtractionFragment:
        artifact = inputs.compilation_artifact
        source_text = artifact.generated_device_source or ""
        if artifact.source_hash != text_digest(source_text):
            raise ValueError("generated CUDA source hash mismatch")
        kernel = _selected_kernel(inputs)
        kernel_id = _kernel_id(inputs, kernel)
        source_ref = f"generated_cuda:{artifact.source_hash}"
        source = _source(
            "generated_cuda",
            self.extractor_id,
            self.extractor_version,
            source_ref,
            artifact_digest=artifact.source_hash,
            kernel_name=kernel.name,
        )
        diagnostics: list[Diagnostic] = []
        host_grid, host_block, host_dynamic_smem = _host_launch(
            source_text,
            kernel,
            expected_grid=bundle.semantic.launch.grid,
            expected_dynamic_smem=(
                inputs.dynamic_smem_bytes
                if inputs.dynamic_smem_bytes is not None
                else (artifact.function_attributes or {}).get("dynamic_smem_bytes")
            ),
        )
        grid = inputs.physical_grid or host_grid
        block = inputs.physical_block or host_block
        if block is None and kernel.threads is not None:
            block = (kernel.threads, 1, 1)
        if inputs.physical_grid is not None and host_grid not in {
            None,
            inputs.physical_grid,
        }:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_PHYSICAL_GRID_CONFLICT",
                    "explicit and host-lowered physical grids conflict",
                    explicit=inputs.physical_grid,
                    host=host_grid,
                )
            )
        if inputs.physical_block is not None and host_block not in {
            None,
            inputs.physical_block,
        }:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_PHYSICAL_BLOCK_CONFLICT",
                    "explicit and host-lowered physical blocks conflict",
                    explicit=inputs.physical_block,
                    host=host_block,
                )
            )
        if inputs.dynamic_smem_bytes is not None and host_dynamic_smem not in {
            None,
            inputs.dynamic_smem_bytes,
        }:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_DYNAMIC_SMEM_CONFLICT",
                    "explicit and host-lowered dynamic shared-memory sizes conflict",
                    explicit=inputs.dynamic_smem_bytes,
                    host=host_dynamic_smem,
                )
            )
        if (
            kernel.threads is not None
            and block is not None
            and block[0] != kernel.threads
        ):
            diagnostics.append(
                _diagnostic(
                    "VNEXT_LAUNCH_BOUNDS_BLOCK_CONFLICT",
                    "launch bounds and host physical block disagree",
                    launch_bounds=kernel.threads,
                    physical_block=block,
                )
            )
        if kernel.min_blocks is not None:
            diagnostics.append(
                Diagnostic(
                    "VNEXT_LAUNCH_BOUNDS_MIN_BLOCKS_IS_HINT",
                    "info",
                    "the second launch-bounds argument is not occupancy evidence",
                    details={"min_blocks": kernel.min_blocks},
                    stage="physical_overlay",
                    boundary="adapter.physical_overlay.tilelang_cuda",
                )
            )
        if grid is None or block is None:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_PHYSICAL_LAUNCH_PARTIAL",
                    "generated artifacts did not provide a complete grid/block launch",
                )
            )
        checkpoint = PhysicalCheckpoint(
            _id("checkpoint", kernel_id, "generated_cuda"),
            source,
            (bundle.semantic.root_region_id,),
            (),
        )
        launch = (
            ()
            if grid is None or block is None
            else (
                PhysicalLaunchEvidence(
                    _id("launch", kernel_id, grid, block),
                    kernel_id,
                    grid,
                    block,
                    inputs.cluster,
                    inputs.dynamic_smem_bytes
                    if inputs.dynamic_smem_bytes is not None
                    else host_dynamic_smem,
                    _launch_evidence_source(
                        inputs,
                        source,
                        host_grid=host_grid,
                        host_block=host_block,
                        launch_bounds_block=(kernel.threads, 1, 1)
                        if kernel.threads is not None
                        else None,
                        host_dynamic_smem=host_dynamic_smem,
                    ),
                ),
            )
        )
        ledger = _occurrence_ledger(kernel.body)
        thread_groups, policies, thread_diagnostics = _thread_groups(
            kernel, kernel_id, source, ledger
        )
        diagnostics.extend(thread_diagnostics)
        instruction_groups = _instruction_groups(kernel_id, source, ledger)
        control_groups = _control_groups(kernel_id, source, ledger)
        unknown_groups = _unknown_groups(kernel_id, source, ledger)
        occurrence_coverage = _occurrence_coverage(
            checkpoint,
            ledger,
            (*instruction_groups, *control_groups, *unknown_groups),
        )
        actor_bindings, assignments, actor_groups = _actor_assignments(
            bundle, thread_groups
        )
        contraction_bindings, unresolved_contractions = _contraction_bindings(
            bundle, instruction_groups, thread_groups, actor_groups
        )
        transports, transport_bindings, unresolved_copies = _transport_evidence(
            bundle, instruction_groups
        )
        reductions, reduction_bindings, unresolved_reductions = _reduction_evidence(
            bundle, instruction_groups, thread_groups, actor_groups
        )
        for code, message, fact_ids in (
            (
                "VNEXT_PHYSICAL_CONTRACTION_BINDING_PARTIAL",
                "some semantic contractions lack a unique physical WGMMA candidate",
                unresolved_contractions,
            ),
            (
                "VNEXT_PHYSICAL_TRANSPORT_BINDING_PARTIAL",
                "some semantic copies lack a unique physical transport candidate",
                unresolved_copies,
            ),
            (
                "VNEXT_PHYSICAL_REDUCTION_BINDING_PARTIAL",
                "some semantic reductions lack a unique physical topology candidate",
                unresolved_reductions,
            ),
        ):
            if fact_ids:
                diagnostics.append(_diagnostic(code, message, fact_ids=fact_ids))
        binding_candidates = (
            *actor_bindings,
            *contraction_bindings,
            *transport_bindings,
            *reduction_bindings,
        )
        bound_action_ids = {
            semantic_id
            for binding in binding_candidates
            if binding.scope == "action"
            for semantic_id in binding.semantic_fact_ids
        }
        unbound_action_ids = tuple(
            action.id
            for action in bundle.candidate_actions
            if action.id not in bound_action_ids
        )
        if unbound_action_ids:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_PHYSICAL_ACTION_BINDING_PARTIAL",
                    "some semantic actions have no physical binding candidate",
                    action_count=len(unbound_action_ids),
                    action_ids=unbound_action_ids,
                )
            )
        schedulable_ids = tuple(
            item.id for item in (*instruction_groups, *control_groups, *unknown_groups)
        )
        constraints = None
        if len(schedulable_ids) >= 2:
            constraints = CompiledScheduleConstraints(
                _id("compiled_constraints", kernel_id, schedulable_ids, assignments),
                "best_effort",
                best_effort_input_ids=schedulable_ids,
                action_thread_group_assignments=assignments,
                sources=(source,),
            )
        coverage = (
            "complete"
            if launch
            and thread_groups
            and instruction_groups
            and not unknown_groups
            and not diagnostics
            and not unresolved_contractions
            and not unresolved_copies
            and not unresolved_reductions
            and not unbound_action_ids
            else "partial"
        )
        return PhysicalExtractionFragment(
            self.checkpoint_kind,
            checkpoints=(checkpoint,),
            occurrence_coverages=(occurrence_coverage,),
            launches=launch,
            instruction_groups=instruction_groups,
            control_groups=control_groups,
            thread_groups=thread_groups,
            transports=transports,
            reductions=reductions,
            register_policies=policies,
            binding_candidates=binding_candidates,
            unknown_groups=unknown_groups,
            compiled_constraints=constraints,
            coverage_state=coverage,
            diagnostics=tuple(diagnostics),
        )


class BinaryMetadataExtractor:
    checkpoint_kind = "binary_metadata"
    extractor_id = "tilelang.compiler_metadata"
    extractor_version = "1"
    priority = 100

    def supports(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> bool:
        del bundle
        artifact = inputs.compilation_artifact
        return (
            artifact.binary_hash is not None or artifact.function_attributes is not None
        )

    def extract(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> PhysicalExtractionFragment:
        artifact = inputs.compilation_artifact
        kernel_id = compiled_kernel_id(inputs)
        identity = (
            artifact.binary_hash or artifact.cache_key_digest or artifact.source_hash
        )
        if identity is None:
            raise ValueError("compiler metadata requires artifact identity")
        source_ref = f"binary_metadata:{identity}"
        source = _source(
            "binary_metadata",
            self.extractor_id,
            self.extractor_version,
            source_ref,
            binary_format=artifact.binary_format,
            binary_provenance=artifact.binary_provenance,
        )
        attributes = dict(artifact.function_attributes or {})
        diagnostics: list[Diagnostic] = []
        if inputs.static_smem_bytes is not None and attributes.get(
            "static_smem_bytes"
        ) not in {None, inputs.static_smem_bytes}:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_STATIC_SMEM_CONFLICT",
                    "explicit and compiler-metadata static shared-memory sizes conflict",
                    explicit=inputs.static_smem_bytes,
                    metadata=attributes.get("static_smem_bytes"),
                )
            )
        if inputs.dynamic_smem_bytes is not None and attributes.get(
            "dynamic_smem_bytes"
        ) not in {None, inputs.dynamic_smem_bytes}:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_DYNAMIC_SMEM_METADATA_CONFLICT",
                    "explicit and compiler-metadata dynamic shared-memory sizes conflict",
                    explicit=inputs.dynamic_smem_bytes,
                    metadata=attributes.get("dynamic_smem_bytes"),
                )
            )
        allocation_values = (
            (
                "static",
                "static_smem_bytes",
                inputs.static_smem_bytes
                if inputs.static_smem_bytes is not None
                else attributes.get("static_smem_bytes"),
                _explicit_field_source(
                    {"static_smem_bytes": inputs.static_smem_source},
                    extractor_id=ExplicitPhysicalExtractor.extractor_id,
                )
                if inputs.static_smem_bytes is not None
                and inputs.static_smem_source is not None
                else source,
            ),
            (
                "dynamic",
                "dynamic_smem_bytes",
                inputs.dynamic_smem_bytes
                if inputs.dynamic_smem_bytes is not None
                else attributes.get("dynamic_smem_bytes"),
                _explicit_field_source(
                    {"dynamic_smem_bytes": inputs.dynamic_smem_source},
                    extractor_id=ExplicitPhysicalExtractor.extractor_id,
                )
                if inputs.dynamic_smem_bytes is not None
                and inputs.dynamic_smem_source is not None
                else source,
            ),
        )
        allocations = tuple(
            PhysicalMemoryAllocationEvidence(
                _id("allocation", kernel_id, label, size),
                None,
                "shared",
                size,
                (),
                replace(
                    allocation_source,
                    details={
                        **dict(allocation_source.details),
                        "allocation_kind": label,
                    },
                ),
            )
            for label, _field, size, allocation_source in allocation_values
            if size is not None
        )
        n_regs = attributes.get("n_regs")
        if n_regs is not None:
            diagnostics.append(
                _diagnostic(
                    "VNEXT_BINARY_REGISTER_POLICY_UNBOUND",
                    "compiler register allocation was preserved but cannot be bound "
                    "to a checkpoint-independent thread group",
                    n_regs=n_regs,
                )
            )
        checkpoint = PhysicalCheckpoint(
            _id("checkpoint", kernel_id, "binary_metadata"),
            source,
            (bundle.semantic.root_region_id,),
            (),
        )
        return PhysicalExtractionFragment(
            self.checkpoint_kind,
            checkpoints=(checkpoint,),
            memory_allocations=allocations,
            coverage_state="partial" if diagnostics else "complete",
            diagnostics=tuple(diagnostics),
        )


class RuntimeOccupancyExtractor:
    checkpoint_kind = "runtime_query"
    extractor_id = "cuda.compiled_function_occupancy"
    extractor_version = "1"
    priority = 100

    def supports(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> bool:
        del bundle
        return (
            inputs.compilation_artifact.target_kind == "cuda"
            and inputs.runtime_occupancy is not None
        )

    def extract(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> PhysicalExtractionFragment:
        query = inputs.runtime_occupancy
        if query is None:
            raise ValueError("runtime occupancy extractor requires a query")
        kernel_id = compiled_kernel_id(inputs)
        source = _source(
            "runtime_query",
            self.extractor_id,
            query.extractor_version,
            query.source_ref,
            device_identity=query.device_identity,
            compiled_kernel_name=query.compiled_kernel_name,
            compiled_artifact_digest=query.compiled_artifact_digest,
        )
        checkpoint = PhysicalCheckpoint(
            _id("checkpoint", kernel_id, "runtime_query"),
            source,
            (bundle.semantic.root_region_id,),
            (),
        )
        occupancy = PhysicalOccupancyEvidence(
            _id("occupancy", kernel_id, query.resident_ctas_per_sm),
            kernel_id,
            query.resident_ctas_per_sm,
            query.limiting_resources,
            source,
        )
        return PhysicalExtractionFragment(
            self.checkpoint_kind,
            checkpoints=(checkpoint,),
            occupancy=(occupancy,),
            # The runtime query completely covers occupancy, but not the
            # physical program by itself.
            coverage_state="partial",
        )


class LoweredTirCheckpointExtractor:
    checkpoint_kind = "lowered_tir"
    extractor_id = "tilelang.lowered_tir.checkpoint"
    extractor_version = "1"
    priority = 100

    def supports(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> bool:
        del bundle
        return (
            inputs.lowered_tir is not None and inputs.lowered_tir_source_ref is not None
        )

    def extract(
        self, inputs: PhysicalArtifactInputs, bundle: AnalysisPlanBundle
    ) -> PhysicalExtractionFragment:
        if inputs.lowered_tir is None or inputs.lowered_tir_source_ref is None:
            raise ValueError("lowered TIR checkpoint is absent")
        source = _source(
            "lowering_checkpoint",
            self.extractor_id,
            self.extractor_version,
            inputs.lowered_tir_source_ref,
            artifact_digest=text_digest(inputs.lowered_tir),
        )
        checkpoint = PhysicalCheckpoint(
            _id("checkpoint", "lowered_tir", text_digest(inputs.lowered_tir)),
            source,
            (),
            (bundle.semantic.root_region_id,),
        )
        return PhysicalExtractionFragment(
            self.checkpoint_kind,
            checkpoints=(checkpoint,),
            coverage_state="partial",
            diagnostics=(
                _diagnostic(
                    "VNEXT_LOWERED_TIR_STRUCTURE_UNSUPPORTED",
                    "lowered TIR was preserved but no versioned structure extractor matched it",
                ),
            ),
        )


__all__ = [
    "BinaryMetadataExtractor",
    "ExplicitPhysicalExtractor",
    "GeneratedCudaExtractor",
    "LoweredTirCheckpointExtractor",
    "RuntimeOccupancyExtractor",
    "generated_cuda_occurrence_expectation",
]
