"""Theoretical residency (resident CTAs per SM) from compile facts.

This is the CUDA occupancy rule, i.e. what Nsight Compute reports as theoretical
occupancy: the minimum over the thread, CTA, shared-memory and register limits.
Every input is a fact of the compiled kernel or of the hardware specification:

* threads and dynamic shared memory come from the device module of the lowering;
* registers per thread and static shared memory come from ``ptxas`` (``nvcc
  --resource-usage``, no GPU needed);
* per-SM shared-memory and register capacities come from the TileSight
  architecture; thread and CTA limits per SM come from the CUDA C++ Programming
  Guide, "Technical Specifications per Compute Capability".

Without ``nvcc`` the register limit is unknown and the residency is reported as
an upper bound. Register spills are reported, never modeled.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .capture import Capture
from .errors import Refusal

# CUDA C++ Programming Guide, Table "Technical Specifications per Compute Capability".
_LIMITS = {
    "sm_80": {"max_threads_per_sm": 2048, "max_ctas_per_sm": 32, "reserved_smem_per_cta": 1024, "register_unit": 256},
    "sm_86": {"max_threads_per_sm": 1536, "max_ctas_per_sm": 16, "reserved_smem_per_cta": 1024, "register_unit": 256},
    "sm_89": {"max_threads_per_sm": 1536, "max_ctas_per_sm": 24, "reserved_smem_per_cta": 1024, "register_unit": 256},
    "sm_90": {"max_threads_per_sm": 2048, "max_ctas_per_sm": 32, "reserved_smem_per_cta": 1024, "register_unit": 256},
}
_SOURCE = "CUDA C++ Programming Guide, Technical Specifications per Compute Capability"

_PTXAS = {
    "registers": re.compile(r"Used (\d+) registers"),
    "spill_stores": re.compile(r"(\d+) bytes spill stores"),
    "spill_loads": re.compile(r"(\d+) bytes spill loads"),
    "static_smem": re.compile(r"(\d+) bytes smem"),
}


@dataclass(frozen=True)
class Residency:
    resident_ctas_per_sm: int
    limits: Tuple[Tuple[str, int], ...]
    limiting: Tuple[str, ...]
    registers_per_thread: Optional[int]
    spill_bytes: Optional[int]
    shared_bytes_per_cta: Optional[int]
    upper_bound: bool
    provenance: Tuple[Tuple[str, str], ...] = field(default=())
    notes: Tuple[str, ...] = field(default=())


def _base_arch(arch: str) -> str:
    return arch.rstrip("af")


def ptxas_usage(kernel_source: str, target_arch: str, symbol: str, timeout: int = 900) -> Optional[Dict[str, int]]:
    """Registers, spills and static shared memory of ``symbol``; None when nvcc is unavailable."""

    nvcc = shutil.which("nvcc")
    if nvcc is None or not kernel_source:
        return None
    from tilelang import env
    arch = target_arch if target_arch.endswith(("a", "f")) or not target_arch.startswith("sm_9") else target_arch + "a"
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, "kernel.cu")
        with open(source, "w") as handle:
            handle.write(kernel_source)
        cmd = [nvcc, "-std=c++20", "-I" + env.TILELANG_TEMPLATE_PATH, "-I" + env.CUTLASS_INCLUDE_DIR,
               "-arch=" + arch, "--resource-usage", "-w", "-cubin", "-o", os.path.join(tmp, "k.cubin"), source]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise Refusal("PTXAS_FAILED", "nvcc --resource-usage failed: %s" % (result.stderr.strip().splitlines() or ["?"])[-1][:300])
    usage: Dict[str, Dict[str, int]] = {}
    current = None
    for line in (result.stderr + result.stdout).splitlines():
        match = re.search(r"Compiling entry function '([^']+)'", line) or re.search(r"Function properties for (\S+)", line)
        if match:
            current = match.group(1)
            usage.setdefault(current, {})
            continue
        if current is None:
            continue
        for key, pattern in _PTXAS.items():
            found = pattern.search(line)
            if found:
                usage[current][key] = int(found.group(1))
    for name, values in usage.items():
        if symbol in name and "registers" in values:
            return values
    candidates = [v for v in usage.values() if "registers" in v]
    return candidates[0] if len(candidates) == 1 else None


def resolve(capture: Capture, arch: Any, kernel_source: str) -> Residency:
    base = _base_arch(capture.target_arch)
    limits_table = _LIMITS.get(base)
    if limits_table is None:
        raise Refusal("ARCH_LIMITS_UNKNOWN", "no residency limits for %s" % capture.target_arch)
    device = capture.device
    threads = device.thread_count
    warps = math.ceil(threads / 32)
    limits: List[Tuple[str, int]] = [
        ("threads", limits_table["max_threads_per_sm"] // (warps * 32)),
        ("ctas", limits_table["max_ctas_per_sm"]),
    ]
    provenance = [("threads", _SOURCE), ("ctas", _SOURCE)]
    notes: List[str] = []
    usage = ptxas_usage(kernel_source, capture.target_arch, device.symbol)
    static_smem = usage.get("static_smem", 0) if usage else 0
    shared = (device.dynamic_shared_bytes or 0) + static_smem
    capacity = int(getattr(arch, "configurable_smem_capacity", 0) or 0)
    if shared and capacity:
        limits.append(("shared_memory", capacity // (shared + limits_table["reserved_smem_per_cta"])))
        provenance.append(("shared_memory", "device module dynamic shared + ptxas static; TileSight configurable_smem_capacity"))
    registers = usage.get("registers") if usage else None
    if registers:
        per_warp = math.ceil(registers * 32 / limits_table["register_unit"]) * limits_table["register_unit"]
        register_file = int(getattr(arch, "register_capacity_per_sm", 0) or 0) // 4
        limits.append(("registers", register_file // (per_warp * warps)))
        provenance.append(("registers", "ptxas registers per thread; TileSight register_capacity_per_sm"))
    else:
        notes.append("register limit unknown (no nvcc): resident CTAs per SM is an upper bound")
    spill = None
    if usage:
        spill = usage.get("spill_stores", 0) + usage.get("spill_loads", 0)
        if spill:
            notes.append("ptxas reports %d bytes of register spill traffic per thread; spills are not modeled, "
                         "so the estimate is a lower bound" % spill)
    value = min(v for _k, v in limits)
    if value < 1:
        raise Refusal("LAUNCH_EXCEEDS_SM", "one CTA does not fit an SM: %s" % dict(limits))
    return Residency(value, tuple(limits), tuple(k for k, v in limits if v == value), registers, spill,
                     shared or None, registers is None, tuple(provenance), tuple(notes))
