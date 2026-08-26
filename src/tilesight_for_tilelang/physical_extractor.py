"""Extract implementation facts from lowered CUDA without profiling it.

The parser is deliberately narrow: it recognizes compiler-emitted structural
markers whose meaning is stable enough to audit (launch bounds and Hopper
setmaxnreg warp-group branches).  Unknown source remains explicit diagnostics;
it is never silently converted into a guessed execution plan.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .contracts import content_digest, text_digest
from .models import (
    Diagnostic,
    FactSource,
    OccupancyEstimate,
    PhysicalLaunchFacts,
    PhysicalInstructionGroupPlan,
    PhysicalThreadGroupPlan,
)


_LAUNCH_BOUNDS = re.compile(
    r"__launch_bounds__\s*\(\s*(?P<threads>\d+)"
    r"(?:\s*,\s*(?P<min_blocks>\d+))?\s*\)"
)
_SPLIT_IF = re.compile(
    r"if\s*\(\s*\(*\s*(?:\(\s*int\s*\)\s*)?threadIdx\.x\s*\)*"
    r"\s*<\s*(?P<split>\d+)\s*\)\s*\{"
)
_SETMAXNREG = re.compile(
    r"warpgroup_reg_(?P<action>alloc|dealloc)\s*<\s*(?P<registers>\d+)\s*>"
)
_WGMMA = re.compile(
    r"tl::wgmma_(?P<mode>ss|rs)\s*<\s*"
    r"tl::DataType::k(?P<a>\w+)\s*,\s*"
    r"tl::DataType::k(?P<b>\w+)\s*,\s*"
    r"tl::DataType::k(?P<acc>\w+)\s*,\s*"
    r"(?P<m>\d+)\s*,\s*(?P<n>\d+)\s*,\s*(?P<k>\d+)\s*,"
)
_WGMMA_WAIT = re.compile(r"tl::warpgroup_wait\s*<\s*(?P<group>\d+)\s*>")


@dataclass(frozen=True)
class PhysicalArchLimits:
    """Limits used by the static occupancy fallback.

    These are architecture inputs, not facts inferred from CUDA source.
    Register/shared-memory allocation granularities may make the fallback less
    precise than a compiled-function occupancy query.
    """

    max_threads_per_sm: int
    max_ctas_per_sm: int
    registers_per_sm: int
    shared_memory_bytes_per_sm: int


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


def _one_setmaxnreg(block: str) -> tuple[str, int] | None:
    matches = list(_SETMAXNREG.finditer(block))
    if len(matches) != 1:
        return None
    match = matches[0]
    return match.group("action"), int(match.group("registers"))


def _line_number(source: str, position: int) -> int:
    return source.count("\n", 0, position) + 1


def _stable_physical_id(kind: str, value: tuple[object, ...]) -> str:
    return f"{kind}:{content_digest(value)[:16]}"


def extract_cuda_physical_facts(
    source: str,
    *,
    physical_grid: tuple[int | str, ...] | None = None,
    dynamic_smem_bytes: int | None = None,
    static_smem_bytes: int | None = None,
) -> PhysicalLaunchFacts:
    """Extract launch and non-uniform Hopper register allocation facts."""

    diagnostics: list[Diagnostic] = []
    source_digest = text_digest(source)
    fact_source = FactSource(
        kind="generated_cuda",
        extractor_id="tilelang_cuda_physical",
        checkpoint="generated_cuda",
        confidence="high",
        details={"artifact_digest": source_digest},
        source_ref=f"generated_cuda:{source_digest}",
        extractor_version="1",
    )
    launch_matches = list(_LAUNCH_BOUNDS.finditer(source))
    physical_block: tuple[int, int, int] | None = None
    launch_threads: int | None = None
    if launch_matches:
        launch_threads = int(launch_matches[-1].group("threads"))
        physical_block = (launch_threads, 1, 1)
        min_blocks = launch_matches[-1].group("min_blocks")
        if min_blocks is not None:
            diagnostics.append(
                Diagnostic(
                    "launch_bounds_min_blocks_not_occupancy",
                    "info",
                    "__launch_bounds__ second argument is a minimum-blocks compiler hint, not measured residency",
                    details={"min_blocks": int(min_blocks)},
                )
            )
    else:
        diagnostics.append(
            Diagnostic(
                "cuda_launch_bounds_missing",
                "warning",
                "generated CUDA did not expose __launch_bounds__",
            )
        )

    groups: list[PhysicalThreadGroupPlan] = []
    split_match = _SPLIT_IF.search(source)
    if split_match is not None and launch_threads is not None:
        split = int(split_match.group("split"))
        try:
            first, after_first = _balanced_block(source, split_match.end() - 1)
            else_match = re.match(r"\s*else\s*\{", source[after_first:])
            second = None
            after_second = after_first
            if else_match is not None:
                second_open = after_first + else_match.end() - 1
                second, after_second = _balanced_block(source, second_open)
            first_reg = _one_setmaxnreg(first)
            second_reg = _one_setmaxnreg(second or "")
            if first_reg is not None and second_reg is not None and 0 < split < launch_threads:
                first_action, first_count = first_reg
                second_action, second_count = second_reg
                groups.extend(
                    (
                        PhysicalThreadGroupPlan(
                            "producer" if first_action == "dealloc" else "consumer",
                            split,
                            split // 32,
                            first_count,
                            "setmaxnreg",
                            FactSource(
                                kind="generated_cuda",
                                extractor_id="tilelang_cuda_physical.thread_group",
                                checkpoint="generated_cuda",
                                confidence="high",
                                details={
                                    "artifact_digest": source_digest,
                                    "line_start": _line_number(source, split_match.start()),
                                    "line_end": _line_number(source, after_first),
                                    "thread_range": (0, split),
                                },
                                source_ref=f"generated_cuda:{source_digest}",
                                extractor_version="1",
                            ),
                            _stable_physical_id(
                                "thread_group",
                                ("producer" if first_action == "dealloc" else "consumer", 0, split, first_count),
                            ),
                        ),
                        PhysicalThreadGroupPlan(
                            "consumer" if second_action == "alloc" else "producer",
                            launch_threads - split,
                            (launch_threads - split) // 32,
                            second_count,
                            "setmaxnreg",
                            FactSource(
                                kind="generated_cuda",
                                extractor_id="tilelang_cuda_physical.thread_group",
                                checkpoint="generated_cuda",
                                confidence="high",
                                details={
                                    "artifact_digest": source_digest,
                                    "line_start": _line_number(source, after_first),
                                    "line_end": _line_number(source, after_second),
                                    "thread_range": (split, launch_threads),
                                },
                                source_ref=f"generated_cuda:{source_digest}",
                                extractor_version="1",
                            ),
                            _stable_physical_id(
                                "thread_group",
                                ("consumer" if second_action == "alloc" else "producer", split, launch_threads, second_count),
                            ),
                        ),
                    )
                )
            else:
                diagnostics.append(
                    Diagnostic(
                        "cuda_setmaxnreg_split_partial",
                        "warning",
                        "thread split was found, but both branch-local register directives were not uniquely recoverable",
                    )
                )
        except ValueError as error:
            diagnostics.append(
                Diagnostic("cuda_branch_parse_failed", "warning", str(error))
            )
    elif _SETMAXNREG.search(source):
        diagnostics.append(
            Diagnostic(
                "cuda_setmaxnreg_role_unknown",
                "warning",
                "register directives were found without a recognized thread-role split",
            )
        )

    wgmma_matches = list(_WGMMA.finditer(source))
    wait_groups = {int(item.group("group")) for item in _WGMMA_WAIT.finditer(source)}
    instruction_groups: list[PhysicalInstructionGroupPlan] = []
    fingerprints: dict[tuple[object, ...], list[int]] = {}
    for match in wgmma_matches:
        fingerprint = (
            match.group("mode"),
            int(match.group("m")),
            int(match.group("n")),
            int(match.group("k")),
            match.group("a"),
            match.group("b"),
            match.group("acc"),
        )
        fingerprints.setdefault(fingerprint, []).append(match.start())
    unique_wait = next(iter(wait_groups)) if len(wait_groups) == 1 else None
    for fingerprint, positions in fingerprints.items():
        mode, m, n, k, a_dtype, b_dtype, acc_dtype = fingerprint
        instruction_groups.append(
            PhysicalInstructionGroupPlan(
                operation="wgmma",
                operand_mode=("shared_shared" if mode == "ss" else "register_shared"),
                instruction_shape=(int(m), int(n), int(k)),
                input_dtypes=(str(a_dtype).lower(), str(b_dtype).lower()),
                accumulator_dtype=str(acc_dtype).lower(),
                wait_group=unique_wait,
                source_occurrences=len(positions),
                source=FactSource(
                    kind="generated_cuda",
                    extractor_id="tilelang_cuda_physical.wgmma_fingerprint",
                    checkpoint="generated_cuda",
                    confidence="high",
                    details={
                        "artifact_digest": source_digest,
                        "line_start": _line_number(source, min(positions)),
                        "line_end": _line_number(source, max(positions)),
                    },
                    source_ref=f"generated_cuda:{source_digest}",
                    extractor_version="1",
                ),
                stable_id=_stable_physical_id("instruction_group", fingerprint),
            )
        )
    if wgmma_matches and len(wait_groups) != 1:
        diagnostics.append(
            Diagnostic(
                "cuda_wgmma_wait_ambiguous",
                "warning",
                "WGMMA was found but a unique generated wait-group was not recoverable",
                details={"wait_groups": sorted(wait_groups)},
            )
        )

    return PhysicalLaunchFacts(
        physical_grid=physical_grid,
        physical_block=physical_block,
        thread_groups=tuple(groups),
        instruction_groups=tuple(instruction_groups),
        static_smem_bytes=static_smem_bytes,
        dynamic_smem_bytes=dynamic_smem_bytes,
        sources=(fact_source,),
        diagnostics=tuple(diagnostics),
        extensions={
            "tilesight_for_tilelang.extraction_coverage": {
                "launch_bounds": physical_block is not None,
                "thread_groups": bool(groups),
                "instruction_fingerprints": bool(instruction_groups),
            }
        },
    )


def estimate_residency_from_physical_facts(
    facts: PhysicalLaunchFacts,
    limits: PhysicalArchLimits,
) -> OccupancyEstimate:
    """Resolve a conservative CTA/SM limit from explicit physical facts."""

    if facts.physical_block is None:
        raise ValueError("physical block is required for occupancy resolution")
    threads = facts.physical_block[0] * facts.physical_block[1] * facts.physical_block[2]
    if threads <= 0:
        raise ValueError("physical block must have a positive thread count")
    resource_limits = {
        "architecture": limits.max_ctas_per_sm,
        "threads": limits.max_threads_per_sm // threads,
    }
    if facts.thread_groups and all(
        item.registers_per_thread is not None for item in facts.thread_groups
    ):
        registers_per_cta = sum(
            item.threads * int(item.registers_per_thread or 0)
            for item in facts.thread_groups
        )
        if registers_per_cta > 0:
            resource_limits["registers"] = limits.registers_per_sm // registers_per_cta
    smem_per_cta = (facts.static_smem_bytes or 0) + (facts.dynamic_smem_bytes or 0)
    if smem_per_cta > 0:
        resource_limits["shared_memory"] = (
            limits.shared_memory_bytes_per_sm // smem_per_cta
        )
    resident = min(resource_limits.values())
    if resident <= 0:
        raise ValueError(f"physical resource usage cannot reside: {resource_limits}")
    limiting = tuple(
        name for name, value in resource_limits.items() if value == resident
    )
    return OccupancyEstimate(
        resident_ctas_per_sm=resident,
        limiting_resources=limiting,
        resource_limits=resource_limits,
        source=FactSource(
            kind="model_estimate",
            extractor_id="physical_resource_resolver",
            checkpoint="generated_cuda",
            confidence="medium",
            details={
                "register_allocation_granularity_modeled": False,
                "preferred_source": "compiled_function_occupancy_query",
            },
            extractor_version="1",
        ),
    )
