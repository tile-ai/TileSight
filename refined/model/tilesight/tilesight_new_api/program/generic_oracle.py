"""Generic cost binding: ``GenericOracle.resolve(op, arch, context, cache, wave)``.

Service times are bound per resource and may overlap; completion is
``max(offset + service) + latency_extra``.  Extra latency defaults to zero
and is looked up from ``Context.latency_table`` when present.  Device-wide
bandwidths (DDR/L2/L1.5) are shared by the wave context under
``resident_sharing='equal_share'``; per-SM engines (tensor/CUDA/SFU/SMEM/
register/TMEM) are divided only by residency.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from .traffic import ON_CHIP_LEVELS, Traffic
from ..errors import ModelingError
from ..ir import Phase, ResourceTiming, Timing
from ..ops.throughput import UnsupportedThroughputError, bind_work_throughputs
from .contract import (
    LOAD_METHOD, Compute, Load, OpSite, Store, Sync, move_executed_bytes, move_payload_bytes,
    touches_global,
)
from .options import Context, Options


CUDA_FLOPS_PER_INSTRUCTION = 2.0

# Execution pipes, the shared issue slot and the LSU port
ALU_OP_CLASSES = frozenset(("max", "min", "convert", "cmp", "select", "and", "or", "xor", "shift", "abs"))
OP_LANES = {"convert": 0.5}      # lane operations per element: F2FP converts two elements per lane operation
# arch parameters whose CUDA work runs on the measured FMA / ALU pipes (fma_lanes_per_cycle, alu_lanes_per_cycle)
CUDA_PIPE_PARAMS = frozenset(("fp32_cuda_core_flops", "fp16_cuda_core_flops"))
_PROTOCOL_METHOD = {"tma_mbarrier": "tma", "cp_async_bar": "ldgsts", "buffer_lds": "ldg"}
_LSU_BYTES_PER_LANE = 16.0       # one LDS / STS / LDSM / LDG / STG / LDGSTS warp instruction moves 16 B per lane


@dataclass(frozen=True)
class LaunchFacts:
    """What per-op costs need from the op's launch: threads, buffer storages and the declared load protocol."""

    threads: int = 0
    storages: Tuple[Tuple[str, str], ...] = ()
    load_protocol: Optional[str] = None

    @classmethod
    def of(cls, launch: Any) -> "LaunchFacts":
        metadata = dict(getattr(launch, "metadata", ()) or ())
        # every allocation of the launch: Launch.buffers and the buffers declared on its pipelines
        buffers = launch.allocations()[0].values() if hasattr(launch, "allocations") else getattr(launch, "buffers", ())
        return cls(int(getattr(launch, "threads", 0) or 0),
                   tuple(sorted((b.name, b.storage) for b in buffers)),
                   metadata.get("load_protocol"))


def dram_miss_fraction(traffic: Traffic) -> float:
    """DRAM miss fraction of a load's requests that reach L2 (the latency model's miss / hit mix).

    A load served entirely on chip (L1.5) sends no request to L2 and has no DRAM miss (hit latency); DRAM bytes
    without L2 requests mean no cache model was applied (all from DRAM).
    """

    requests = traffic.l2_read_request_bytes or 0.0
    ddr = traffic.ddr_read_bytes or 0.0
    return (ddr / requests) if requests > 0.0 else (1.0 if ddr > 0.0 else 0.0)


def _warp_grid(m: int, n: int, warps: int, min_m: int, min_n: int) -> Tuple[int, int]:
    """Warp grid (Wm, Wn), Wm x Wn = warps, with the least LDSM / ds_read traffic m*Wn + n*Wm among the grids whose
    warp tile holds at least one MMA (min_m x min_n); the least-traffic grid when none does."""

    best = None
    for wm in range(1, warps + 1):
        if warps % wm:
            continue
        wn = warps // wm
        key = (not (m / wm >= min_m and n / wn >= min_n), m * wn + n * wm, wm)
        if best is None or key < best[0]:
            best = (key, wm, wn)
    return best[1], best[2]


# 4-byte register operands (reads, writes) per element of a CUDA-core / SFU op class, for the traffic statistics
# only; other CUDA classes read 2 and write 1, SFU classes 1 and 1
REGISTER_OPERANDS = {"fma": (3.0, 1.0), "mul_add": (3.0, 1.0), "select": (3.0, 1.0), "abs": (1.0, 1.0),
                     "convert": (1.0, 0.5)}   # F2FP: two fp32 in, one packed register out per two elements


@dataclass(frozen=True)
class MmaCost:
    """One execution of a GEMM op on its arch's MMA path (design sections 4, 5.2 and 9)."""

    issue: float = 0.0              # warp instructions
    lsu_bytes: float = 0.0          # SMEM operand reads on the LSU port
    traffic: Optional[Traffic] = None   # register / SMEM / TMEM operand traffic; None: not derivable


def mma_cost(op: Compute, view: "ArchView", facts: Optional[LaunchFacts], unit_sms: int) -> MmaCost:
    spec = op.spec
    path = view.mma_operand_path
    if path is None or not all(hasattr(spec, name) for name in ("m", "n", "k", "a_storage_dtype")):
        return MmaCost()
    m, n, k, batch = spec.m, spec.n, spec.k, getattr(spec, "batch", 1) or 1
    ea, eb = spec.a_storage_dtype.storage_bytes, spec.b_storage_dtype.storage_bytes
    eacc = spec.accumulation_dtype.storage_bytes
    kstep = max(1, 32 // max(1, spec.compute_dtype.storage_bytes))   # K of one MMA: 32 bytes of the input type
    a_off_smem = False
    if facts is not None:
        storages = dict(facts.storages)
        on_chip = sum(1 for name in op.reads if storages.get(name) in ("register", "tmem"))
        a_off_smem = on_chip - (0 if op.writes else 1) > 0   # a carried accumulator is one of the reads
    ceil = lambda a, b: -(-a // b)
    scale = lambda *values: tuple(batch * float(v) for v in values)
    if path in ("wgmma", "tcgen05"):
        mi = 64 if path == "wgmma" else min(m, view.tcgen05_max_m * max(1, unit_sms))
        instructions = ceil(m, mi) * ceil(k, kstep) * ceil(n, 256)
        issue = (4 if path == "wgmma" else 1) * instructions
        if facts is None:   # operand storages unknown
            return MmaCost(*scale(issue, 0.0))
        a_bytes = ea * m * k * ceil(n, 256)
        smem = (0.0 if a_off_smem else a_bytes) + eb * ceil(m, mi) * k * n
        acc = eacc * m * n * ceil(k, kstep)          # every MMA reads C and writes D
        a_on_chip = a_bytes if a_off_smem else 0.0
        if path == "wgmma":   # accumulator (and an RS A) in registers
            reads, writes, tmem_reads, tmem_writes = acc + a_on_chip, acc, 0.0, 0.0
        else:                 # accumulator (and a TS A) in TMEM
            reads, writes, tmem_reads, tmem_writes = 0.0, 0.0, acc + a_on_chip, acc
        reads, writes, smem, tmem_reads, tmem_writes = scale(reads, writes, smem, tmem_reads, tmem_writes)
        return MmaCost(float(batch * issue), smem, Traffic(
            register_read_bytes=reads, register_write_bytes=writes, smem_read_bytes=smem,
            tmem_read_bytes=tmem_reads, tmem_write_bytes=tmem_writes))
    if path in ("mma_sync", "mfma"):
        if path == "mma_sync":   # m16n8k: A, B, C from registers, D to registers
            shape, kk = (16, 8), kstep
            issue = m * n * k / float(16 * 8 * kk)
        else:                    # 32 x 32 x (16 bytes) MFMA from VGPRs / AccVGPRs
            shape, kk = (32, 32), max(1, 16 // max(1, spec.compute_dtype.storage_bytes))
            issue = 0.0
        if facts is None or facts.threads <= 0:
            return MmaCost(*scale(issue, 0.0))
        warps = max(1, facts.threads // view.warp_size)
        wm, wn = _warp_grid(m, n, warps, *((16, 8) if path == "mma_sync" else (32, 32)))
        smem = (0.0 if a_off_smem else ea * k * m * wn) + eb * k * n * wm   # LDSM / ds_read
        if path == "mma_sync":
            issue += smem / (_LSU_BYTES_PER_LANE * view.warp_size)
        instructions = m * n * k / float(shape[0] * shape[1] * kk)
        reads = instructions * (shape[0] * kk * ea + shape[1] * kk * eb + shape[0] * shape[1] * eacc)
        writes = instructions * shape[0] * shape[1] * eacc + smem          # D, and the LDSM / ds_read results
        reads, writes, smem = scale(reads, writes, smem)
        return MmaCost(float(batch * issue), smem, Traffic(
            register_read_bytes=reads, register_write_bytes=writes, smem_read_bytes=smem))
    return MmaCost()


def compute_operand_traffic(bindings: Any, mma: Optional[MmaCost]) -> Optional[Traffic]:
    """Register / SMEM / TMEM operand traffic of one compute-op execution (design section 9); None when a part of
    it is not derivable (a GEMM whose arch declares no MMA path, or its operand storages are unknown)."""

    reads = writes = 0.0
    for item in bindings:
        engine = item.work.engine.name
        if engine == "tensor":
            if mma is None or mma.traffic is None:
                return None
            continue
        if engine not in ("cuda", "sfu"):
            return None
        elements = item.work.count * ((item.work.issue_equivalent_flops_per_op or 1.0) if engine == "cuda" else 1.0)
        r, w = REGISTER_OPERANDS.get(item.work.op_class, (2.0, 1.0) if engine == "cuda" else (1.0, 1.0))
        reads += 4.0 * r * elements
        writes += 4.0 * w * elements
    total = Traffic(register_read_bytes=reads, register_write_bytes=writes)
    return total if mma is None or mma.traffic is None else total.add(mma.traffic)


def move_lsu(op: Any, executed: float, view: "ArchView",
             facts: Optional[LaunchFacts]) -> Tuple[float, float, float, str]:
    """(SMEM-side LSU bytes, global-side LSU bytes, LSU warp instructions, method) of one move (design 5.1)."""

    src, dst = op.source, op.destination
    method = dict(op.metadata or ()).get(LOAD_METHOD)
    per_instruction = _LSU_BYTES_PER_LANE * view.warp_size
    b = float(executed)
    if "tmem" in (src, dst):
        return 0.0, 0.0, 0.0, "tmem"
    if src == "global" and dst == "smem":
        if method is None and facts is not None:
            method = _PROTOCOL_METHOD.get(facts.load_protocol)
        if method is None:
            method = view.default_load_method   # the arch's default load protocol
        if method is None:
            method = "tma" if view.supports_tma else "ldgsts" if view.supports_cp_async else "ldg"
        if method == "tma":
            return 0.0, 0.0, 0.0, method
        if method == "ldgsts":
            return 0.5 * b, 0.0, b / per_instruction, method
        lsu, lsu_global = view.ldg_to_smem_factors
        return lsu * b, lsu_global * b, 2.0 * b / per_instruction, "ldg"
    if src == "global" and dst == "register":
        # LDG: NVIDIA fills L1 (the SMEM data array) and reads it into registers
        lsu, lsu_global = view.ldg_to_register_factors
        return lsu * b, lsu_global * b, b / per_instruction, "ldg"
    if src == "register" and dst == "global":
        return 0.0, b, b / per_instruction, "stg"
    if {src, dst} == {"smem", "register"}:
        return b, 0.0, b / per_instruction, "lds_sts"
    if src == "smem" and dst == "global":
        if op.engine == "tma" and view.supports_tma:
            return 0.0, 0.0, 0.0, "tma"
        return b, b, 2.0 * b / per_instruction, "lds_stg"
    return 0.0, 0.0, 0.0, "none"


class UnsupportedCostError(ModelingError):
    """Raised when no honest cost can be bound for an op."""


@dataclass(frozen=True)
class WaveView:
    """Spatial context used to share device-wide resources."""

    wave_kind: str
    sm_count: int
    active_sms: int
    residency: int
    work_units: int
    unit_sms: int = 1      # SMs one work unit occupies (a cluster work unit spans its CTAs' SMs)

    def __post_init__(self) -> None:
        if self.wave_kind not in ("full", "tail", "not_applicable"):
            raise ModelingError("WaveView.wave_kind=%r is invalid" % self.wave_kind)
        for name in ("sm_count", "active_sms", "residency", "work_units", "unit_sms"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ModelingError("WaveView.%s must be a positive integer" % name)
        if self.active_sms > self.sm_count:
            raise ModelingError("WaveView.active_sms exceeds sm_count")

    def canonical(self) -> Dict[str, Any]:
        return {
            "wave_kind": self.wave_kind, "sm_count": self.sm_count,
            "active_sms": self.active_sms, "residency": self.residency,
            "work_units": self.work_units,
            **({"unit_sms": self.unit_sms} if self.unit_sms != 1 else {}),   # absent for one-SM units: digests unchanged
        }


@dataclass(frozen=True)
class BindingContext:
    """Everything that makes two op executions cost-equivalent."""

    launch: str
    group_id: str
    trip_counts: Tuple[Tuple[str, int], ...]
    effective_fractions: Tuple[Tuple[str, float], ...]
    wave: WaveView
    cache_scenario: str
    arch_id: str
    options_digest: str
    context_digest: str

    @property
    def binding_context_id(self) -> str:
        payload = json.dumps(
            {
                "launch": self.launch, "group": self.group_id,
                "trip_counts": list(self.trip_counts),
                "effective_fractions": list(self.effective_fractions),
                "wave": self.wave.canonical(), "cache_scenario": self.cache_scenario,
                "arch": self.arch_id, "options": self.options_digest,
                "context": self.context_digest,
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class BoundCost:
    """The bound cost of one execution of one op."""

    op_id: str
    timing: Timing
    service_s: Tuple[Tuple[str, float], ...]
    completion_latency_s: float
    latency_extra_s: float
    traffic_per_execution: Traffic
    traffic_source: str
    provenance: Tuple[Tuple[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ArchView:
    """Validated architecture numbers with clock-domain overrides applied."""

    arch_id: str
    sm_count: int
    sm_clock_hz: Optional[float]
    ddr_bandwidth: Optional[float]
    l2_bandwidth: Optional[float]
    l1_5_bandwidth: Optional[float]
    l1_5_group_size: int
    smem_bandwidth: Optional[float]
    register_bandwidth: Optional[float]
    tmem_bandwidth: Optional[float]
    compute_scale: float
    overrides: Tuple[str, ...]
    clocks_hz: Tuple[Tuple[str, float], ...]
    arch_digest: str = ""
    sm_clock_tags_hz: Tuple[Tuple[str, float], ...] = ()   # arch parameter -> SM clock it was measured at
    sm_override_hz: Optional[float] = None                  # Context SM-clock override, None without one
    # execution pipes, issue slot and LSU port per SM at the view's SM clock;
    # None: the architecture does not declare it and it is not modelled
    issue_per_sm: Optional[float] = None        # warp instructions / s (x issue_max_util)
    lsu_per_sm: Optional[float] = None          # SMEM-side LSU bytes / s
    lsu_global_per_sm: Optional[float] = None   # global <-> register bytes / s
    fma_per_sm: Optional[float] = None          # CUDA-core FMA pipe lane operations / s
    alu_per_sm: Optional[float] = None          # CUDA-core ALU pipe lane operations / s
    mma_operand_path: Optional[str] = None      # wgmma / tcgen05 / mma_sync / mfma
    tcgen05_max_m: int = 128                    # rows of one tcgen05.mma per (logical) SM
    supports_tma: bool = False
    supports_cp_async: bool = False
    warp_size: int = 32
    ldg_to_smem_factors: Tuple[float, float] = (3.0, 0.0)   # (lsu, lsu_global) per byte of an LDG-staged SMEM fill
    ldg_to_register_factors: Tuple[float, float] = (2.0, 0.0)   # (lsu, lsu_global) per byte of a global -> register load
    default_load_method: Optional[str] = None   # method of the arch's default load protocol (latency_spec), if any

    def scale_for_param(self, param: Optional[str]) -> float:
        """Throughput scale of one arch parameter (e.g. ``fp16_cuda_core_flops``) under an SM-clock override:
        override / the parameter's clock tag, else override / max_freq (``compute_scale``); 1 without an override."""

        if self.sm_override_hz is None:
            return 1.0
        tag = dict(self.sm_clock_tags_hz).get(param) if param else None
        return self.sm_override_hz / tag if tag else self.compute_scale

    @property
    def engine_scales(self) -> Tuple[Tuple[str, float], ...]:
        """Scale of the primary parameter of each compute engine (read-only summary for checks and reports)."""

        if self.sm_override_hz is None:
            return ()
        return tuple((engine, self.scale_for_param(param)) for engine, param in
                     (("tensor", "fp16_tensor_flops"), ("cuda", "fp32_cuda_core_flops"), ("sfu", "sfu_flops")))

    @staticmethod
    def digest_of(arch: Any) -> str:
        """SHA-256 over the architecture's scalar attributes (numbers, strings, bools)."""

        items = {}
        for name, value in sorted(vars(arch).items()) if hasattr(arch, "__dict__") else ():
            if name.startswith("_"):
                continue
            if isinstance(value, (int, float, str, bool)) or value is None:
                items[name] = value
            elif isinstance(value, (tuple, list)) and all(isinstance(v, (int, float, str, bool)) for v in value):
                items[name] = list(value)
            elif isinstance(value, dict) and value and all(isinstance(k, str) and isinstance(v, (int, float, str, bool))
                                                          for k, v in value.items()):
                items[name] = dict(sorted(value.items()))   # flat parameter tables, e.g. sm_clock_tags_hz
        payload = json.dumps({"type": type(arch).__name__, "attrs": items}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_arch(cls, arch: Any, context: Context) -> "ArchView":
        sm_count = getattr(arch, "sm_count", None)
        if not isinstance(sm_count, int) or isinstance(sm_count, bool) or sm_count <= 0:
            raise UnsupportedCostError("architecture must provide a positive integer sm_count")

        def positive(name: str) -> Optional[float]:
            value = getattr(arch, name, None)
            if isinstance(value, (int, float)) and math.isfinite(float(value)) and value > 0:
                return float(value)
            return None

        base_sm_clock = positive("max_freq") or positive("freq")
        overrides = []
        compute_scale = 1.0
        sm_clock = base_sm_clock
        override = context.clock("sm")
        # SM-clock parameters scale with the SM clock from the clock they were measured at:
        # arch.sm_clock_tags_hz[param] when the architecture records it, else arch.max_freq.
        tags = {k: float(v) for k, v in (getattr(arch, "sm_clock_tags_hz", None) or {}).items()
                if isinstance(v, (int, float)) and v > 0}

        def sm_scale(param: str) -> float:
            if override is None:
                return 1.0
            tag = tags.get(param)
            return override / tag if tag else compute_scale

        if override is not None:
            if base_sm_clock is None:
                raise UnsupportedCostError(
                    "clock override for 'sm' needs arch.max_freq to scale from"
                )
            compute_scale = override / base_sm_clock
            sm_clock = override
            overrides.append("clock:sm=%g (base %g, compute scale %.4f)"
                             % (override, base_sm_clock, compute_scale))
            if tags:
                overrides.append("clock:sm scales from arch.sm_clock_tags_hz %s"
                                 % ", ".join("%s@%g" % item for item in sorted(tags.items())))

        def scaled_bw(name: str, domain: str) -> Optional[float]:
            value = positive(name)
            override = context.clock(domain)
            if override is None:
                # Some architectures share a clock domain (MI210: L2 follows SCLK).
                # An explicit override of the resource's own domain takes precedence.
                parent = getattr(arch, "%s_clock_domain" % domain, domain)
                if parent != domain:
                    override = context.clock(parent)
            if override is None or value is None:
                return value
            base = positive("%s_freq" % domain)
            if base is None:
                raise UnsupportedCostError(
                    "clock override for %r needs arch.%s_freq to scale %s" % (domain, domain, name)
                )
            overrides.append("clock:%s=%g scales %s by %.4f" % (domain, override, name, override / base))
            return value * override / base

        def per_cycle(name: str) -> Optional[float]:
            value = getattr(arch, name, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return float(value) if math.isfinite(float(value)) and value > 0 else None

        def per_sm_rate(name: str, tag_param: str, scale: float = 1.0) -> Optional[float]:
            # per-clock value x the SM clock: the override, else the clock tag of a related parameter, else max_freq
            value = per_cycle(name)
            clock = override if override is not None else (tags.get(tag_param) or base_sm_clock)
            return None if value is None or not clock else value * clock * scale

        issue_slots = per_cycle("issue_warp_instr_per_cycle")
        pipes = dict(
            issue_per_sm=per_sm_rate("issue_warp_instr_per_cycle", "fp32_cuda_core_flops",
                                     per_cycle("issue_max_util") or 1.0) if issue_slots else None,
            lsu_per_sm=per_sm_rate("lsu_bytes_per_cycle", "smem_bandwidth"),
            lsu_global_per_sm=per_sm_rate("lsu_global_bytes_per_cycle", "smem_bandwidth"),
            fma_per_sm=per_sm_rate("fma_lanes_per_cycle", "fp32_cuda_core_flops"),
            alu_per_sm=per_sm_rate("alu_lanes_per_cycle", "fp32_cuda_core_flops"),
            mma_operand_path=getattr(arch, "mma_operand_path", None),
            tcgen05_max_m=int(getattr(arch, "tcgen05_max_m", 128) or 128),
            supports_tma=bool(getattr(arch, "supports_tma", False)),
            supports_cp_async=bool(getattr(arch, "supports_cp_async", False)),
            warp_size=int(getattr(arch, "warp_size", 32) or 32),
            ldg_to_smem_factors=(float(getattr(arch, "ldg_to_smem_lsu", 3.0)),
                                 float(getattr(arch, "ldg_to_smem_lsu_global", 0.0))),
            ldg_to_register_factors=(float(getattr(arch, "ldg_to_register_lsu", 2.0)),
                                     float(getattr(arch, "ldg_to_register_lsu_global", 0.0))),
            default_load_method=_PROTOCOL_METHOD.get(
                (getattr(arch, "latency_spec", None) or {}).get("default_protocol")),
        )

        clocks = {}
        if sm_clock is not None:
            clocks["sm"] = sm_clock
        for domain in ("l2", "ddr"):
            value = context.clock(domain) or positive("%s_freq" % domain)
            if value is not None:
                clocks[domain] = value
        return cls(
            arch_id="%s:%s" % (type(arch).__name__, getattr(arch, "core", "") or ""),
            sm_count=sm_count,
            sm_clock_hz=sm_clock,
            ddr_bandwidth=scaled_bw("ddr_bandwidth", "ddr"),
            l2_bandwidth=scaled_bw("l2_bandwidth", "l2"),
            l1_5_bandwidth=positive("l1_5_bandwidth"),
            l1_5_group_size=int(getattr(arch, "l1_5_group_size", 0) or 0),
            smem_bandwidth=(positive("smem_bandwidth") or 0.0) * sm_scale("smem_bandwidth") or None,
            register_bandwidth=(positive("register_bandwidth") or 0.0) * sm_scale("register_bandwidth") or None,
            tmem_bandwidth=(positive("tmem_bandwidth") or 0.0) * sm_scale("tmem_bandwidth") or None,
            compute_scale=compute_scale,
            overrides=tuple(overrides),
            clocks_hz=tuple(sorted(clocks.items())),
            arch_digest=cls.digest_of(arch),
            sm_clock_tags_hz=tuple(sorted(tags.items())),
            sm_override_hz=override,
            **pipes,
        )


def _size_class(nbytes: float) -> str:
    if nbytes <= 4096:
        return "le4k"
    if nbytes <= 65536:
        return "le64k"
    return "gt64k"


class GenericOracle:
    """Architecture-neutral cost binder for the four primitives."""

    def __init__(self, arch: Any, options: Options, context: Context) -> None:
        self.arch = arch
        self.options = options
        self.context = context
        self.view = ArchView.from_arch(arch, context)

    # -- public --------------------------------------------------------------

    def bind(
        self,
        sites: Mapping[str, OpSite],
        binding: BindingContext,
        cache_view: Any,
        launch: Any = None,
    ) -> "BoundOracle":
        return BoundOracle(self, sites, binding, cache_view, None if launch is None else LaunchFacts.of(launch))

    def resolve(
        self,
        site: OpSite,
        binding: BindingContext,
        cache_view: Any,
        facts: Optional[LaunchFacts] = None,
    ) -> BoundCost:
        op = site.op
        if op.timing is not None:
            timing = op.timing
            return BoundCost(
                op_id=op.op_id,
                timing=timing,
                service_s=tuple((r.resource, r.service_time) for r in timing.resources),
                completion_latency_s=timing.latency,
                latency_extra_s=0.0,
                traffic_per_execution=self._explicit_or_zero_traffic(site, cache_view)[0],
                traffic_source="explicit_timing_override",
                provenance=(("cost_source", "explicit_timing_override"),),
            )
        if isinstance(op, Compute):
            return self._bind_compute(site, binding, facts)
        if isinstance(op, (Load, Store)):
            return self._bind_move(site, binding, cache_view, facts)
        if isinstance(op, Sync):
            extra, extra_source = self._latency_extra(op, {"kind": "sync"})
            return BoundCost(
                op_id=op.op_id,
                timing=Timing(extra),
                service_s=tuple(),
                completion_latency_s=extra,
                latency_extra_s=extra,
                traffic_per_execution=Traffic(),
                traffic_source="not_applicable",
                provenance=(("cost_source", "sync_zero_service"), ("latency_extra_source", extra_source)),
            )
        raise UnsupportedCostError("%s: unknown op kind" % site.path)

    # -- helpers -------------------------------------------------------------

    def _latency_extra(self, op: Any, key: Mapping[str, str], service_max_s: float = 0.0,
                       model_cycles: Optional[float] = None) -> Tuple[float, str]:
        """Extra latency beyond resource service, in seconds.

        A table row measured as ``completion_latency`` is converted with
        ``extra = max(measured - bound service, 0)`` and the conversion is
        recorded in the returned source label.  Precedence: ``op.latency_extra_s``,
        a matching ``Context.latency_table`` row, then ``Context.latency_model``
        (``model_cycles`` = the op's modelled completion latency in SM cycles,
        converted the same way), else zero.
        """

        if op.latency_extra_s is not None:
            return op.latency_extra_s, "op_explicit"
        full_key = dict(key)
        full_key.setdefault("arch", self.view.arch_id)
        value, entry = self.context.latency_table.lookup(full_key, dict(self.view.clocks_hz))
        if entry is None:
            # Also allow arch wildcard rows.
            full_key["arch"] = "*"
            value, entry = self.context.latency_table.lookup(full_key, dict(self.view.clocks_hz))
        if entry is None:
            model = self.context.latency_model
            if model is None or model_cycles is None:
                return 0.0, "default_zero"
            clock = dict(self.view.clocks_hz).get("sm")
            if not clock:
                raise UnsupportedCostError("latency_model needs the SM clock of %s" % self.view.arch_id)
            value = model_cycles / clock
            converted = max(value - service_max_s, 0.0)
            return converted, "latency_model:%s:completion_latency-service(%.3g-%.3g)" % (
                model.arch, value, service_max_s)
        label = "latency_table:%s" % (entry.source_file or "inline")
        if entry.measured_quantity == "completion_latency":
            converted = max(value - service_max_s, 0.0)
            return converted, "%s:completion_latency-service(%.3g-%.3g)" % (label, value, service_max_s)
        return value, label

    def _util(self, resource: str) -> float:
        return self.context.util(resource)

    def _bind_compute(self, site: OpSite, binding: BindingContext,
                      facts: Optional[LaunchFacts] = None) -> BoundCost:
        op = site.op  # type: Compute
        try:
            bindings = bind_work_throughputs(op.spec, self.arch, self.options.throughput_fallback)
        except UnsupportedThroughputError as error:
            raise UnsupportedCostError("%s: %s" % (site.path, error)) from error
        per_resource = {}  # type: Dict[str, float]
        sources = []
        demand = []
        issue_instructions, lsu_bytes, mma = 0.0, 0.0, None
        for item in bindings:
            resource = item.work.engine.name
            if op.engine is not None and resource != op.engine:
                raise UnsupportedCostError(
                    "%s: op engine %r disagrees with spec work engine %r"
                    % (site.path, op.engine, resource)
                )
            if not item.resolution.supported:
                raise UnsupportedCostError(
                    "%s: %s throughput unsupported (%s)"
                    % (site.path, resource, item.resolution.source)
                )
            # Whole-device capacity -> per-SM share -> residency share.
            # each throughput parameter scales from its own clock tag ("arch.<param>" is the resolved parameter)
            source = item.resolution.source
            param = source[len("arch."):] if source.startswith("arch.") else None
            capacity = item.resolution.capacity_per_s * self.view.scale_for_param(param)
            unit = dict(item.work.attrs).get("issue_unit")
            if resource == "cuda" and unit == "cuda_instruction":
                # Design 2.2.1: the demand is a count of CUDA instruction units
                # (add, mul and a fused FMA are one unit each).  The architecture
                # parameter is an FMA-peak FLOP/s figure (cores x 2 FLOPs per
                # cycle), so the same-granularity instruction rate is half of it.
                capacity = capacity / CUDA_FLOPS_PER_INSTRUCTION
                amount = item.work.count * (item.work.issue_equivalent_flops_per_op or 1.0)
                unit_note = "cuda_instruction/s = %s / %g (FMA-peak FLOP/s convention)" % (
                    item.resolution.source, CUDA_FLOPS_PER_INSTRUCTION)
                lanes = amount * OP_LANES.get(item.work.op_class, 1.0)
                issue_instructions += lanes / self.view.warp_size
                if (self.view.fma_per_sm is not None and self.view.alu_per_sm is not None
                        and param in CUDA_PIPE_PARAMS):
                    # per-pipe CUDA core: ALU-pipe classes at the ALU rate, the rest on the FMA pipe.  The pipe rates
                    # are fp32 / fp16 lane rates; other dtypes (fp64, int32) and a caller's explicit capacity keep
                    # their own rate on the blended cuda engine
                    resource = "alu" if item.work.op_class in ALU_OP_CLASSES else "fma"
                    amount = lanes
                    capacity = (self.view.alu_per_sm if resource == "alu" else self.view.fma_per_sm) * self.view.sm_count
                    unit_note = "%s pipe lane operations/s (arch.%s_lanes_per_cycle x SM clock)" % (resource, resource)
            else:
                amount = item.work.issue_equivalent_flops or item.work.count
                unit_note = "%s in %s" % (item.resolution.source, item.resolution.unit)
                if resource == "sfu":
                    issue_instructions += item.work.count / self.view.warp_size
                elif resource == "tensor" and mma is None:
                    mma = mma_cost(op, self.view, facts, binding.wave.unit_sms)   # one GEMM op: once
                    issue_instructions += mma.issue
                    lsu_bytes += mma.lsu_bytes
            per_sm = capacity / self.view.sm_count
            util = self._util("cuda" if resource in ("fma", "alu") else resource)   # the CUDA-core cap covers both pipes
            share = per_sm * binding.wave.unit_sms * util / binding.wave.residency
            per_resource[resource] = per_resource.get(resource, 0.0) + amount / share
            demand.append((item.work.op_class, resource, unit or item.resolution.unit, amount, item.work.semantic_flops))
            sources.append("%s:%s[fallback=%s]" % (resource, unit_note, item.resolution.fallback))
        operand_traffic = compute_operand_traffic(bindings, mma)   # statistics only, not charged
        # shared ports: the issue slot and the SMEM-side LSU pipe
        unit_share = binding.wave.unit_sms / binding.wave.residency
        if self.view.issue_per_sm is not None and issue_instructions > 0.0:
            per_resource["issue"] = issue_instructions / (self.view.issue_per_sm * unit_share * self._util("issue"))
            demand.append(("issue", "issue", "warp_instruction", issue_instructions, 0.0))
        if self.view.lsu_per_sm is not None and lsu_bytes > 0.0:
            per_resource["lsu"] = lsu_bytes / (self.view.lsu_per_sm * unit_share * self._util("lsu"))
            demand.append(("mma_operand_read", "lsu", "byte", lsu_bytes, 0.0))
        resources = tuple(
            ResourceTiming(name, value) for name, value in sorted(per_resource.items()) if value > 0.0
        )
        service_max = max((r.service_time for r in resources), default=0.0)
        model_cycles = None
        model = self.context.latency_model
        if model is not None:
            if "tensor" in per_resource:
                clock = dict(self.view.clocks_hz).get("sm") or 0.0
                factor = model.tensor_completion_factor(dict(op.metadata))
                model_cycles = service_max * factor * clock if factor > 1.0 else None
            else:
                model_cycles = sum(model.engine_dep_cycles(item.work.engine.name) for item in bindings)
        extra, extra_source = self._latency_extra(
            op,
            {
                "kind": "compute",
                "engine": op.engine or (bindings[0].work.engine.name if bindings else "*"),
                "op_class": bindings[0].work.op_class if bindings else "*",
                "dtype": bindings[0].work.dtype.name if bindings else "*",
            },
            service_max,
            model_cycles,
        )
        completion = service_max + extra
        timing = Timing(completion, resources)
        return BoundCost(
            op_id=op.op_id,
            timing=timing,
            service_s=tuple((r.resource, r.service_time) for r in resources),
            completion_latency_s=completion,
            latency_extra_s=extra,
            traffic_per_execution=Traffic.compute_internal() if operand_traffic is None else operand_traffic,
            traffic_source="compute_internal_unknown" if operand_traffic is None else "compute_operands",
            provenance=(
                ("cost_source", "generic_oracle_compute"),
                ("throughput_sources", tuple(sources)),
                ("issue_demand", tuple(demand)),  # (op_class, resource, unit, issue amount, semantic FLOPs)
                ("latency_extra_source", extra_source),
                ("resident_sharing", self.options.resident_sharing),
                ("residency_divisor", binding.wave.residency),
                ("max_util", tuple((r.resource, self._util(r.resource)) for r in resources)),
            ),
        )

    def _explicit_or_zero_traffic(self, site: OpSite, cache_view: Any) -> Tuple[Traffic, str]:
        entry = None if cache_view is None else cache_view.traffic_for(site.op.op_id)
        if entry is None:
            if isinstance(site.op, Compute):
                return Traffic.compute_internal(), "compute_internal_unknown"
            if isinstance(site.op, (Load, Store)):
                return Traffic.on_chip_move(site.op.source, site.op.destination, move_executed_bytes(site.op)), "on_chip_endpoints"
            return Traffic(), "none"
        return entry.per_execution, entry.source

    def _bind_move(self, site: OpSite, binding: BindingContext, cache_view: Any,
                   facts: Optional[LaunchFacts] = None) -> BoundCost:
        """Price one move from its read/write-split traffic (modeling is the only source)."""

        op = site.op
        payload = move_payload_bytes(op)
        executed = move_executed_bytes(op)
        per_resource = {}  # type: Dict[str, float]
        provenance = [("cost_source", "generic_oracle_move")]
        wave = binding.wave
        entry = None if cache_view is None else cache_view.traffic_for(op.op_id)
        if entry is None:
            if touches_global(op):
                raise UnsupportedCostError(
                    "%s: global access has no traffic; provide a TileAccess with "
                    "cache='fast'/'trace', a Context.traffic_assumptions entry, or "
                    "Options(missing_traffic_policy='assume_miss')" % site.path
                )
            traffic = Traffic.on_chip_move(op.source, op.destination, executed)
            traffic_source = "on_chip_endpoints"
        else:
            traffic = entry.per_execution
            traffic_source = entry.source
        # Device-wide passive levels: read + write requests share one declared peak.
        if touches_global(op):
            active = wave.active_sms
            required = ["ddr_read_bytes", "ddr_write_bytes", "l2_read_request_bytes", "l2_write_request_bytes"]
            if self.view.l1_5_bandwidth is not None:
                required += ["l1_5_read_request_bytes", "l1_5_write_request_bytes"]
            missing = traffic.unknown_among(required)
            if missing:
                raise UnsupportedCostError(
                    "%s: cannot price a global move with unknown traffic %s (%s)"
                    % (site.path, list(missing), "; ".join(
                        "%s: %s" % (name, traffic.unknown_reason(name)) for name in missing))
                )
            ddr_bytes = traffic.ddr_read_bytes + traffic.ddr_write_bytes
            l2_bytes = traffic.l2_read_request_bytes + traffic.l2_write_request_bytes
            l1_5_bytes = traffic.l1_5_read_request_bytes + traffic.l1_5_write_request_bytes
            if ddr_bytes > 0.0:
                if self.view.ddr_bandwidth is None:
                    raise UnsupportedCostError("%s: arch lacks ddr_bandwidth" % site.path)
                share = self.view.ddr_bandwidth * self._util("ddr") / active / wave.residency
                per_resource["ddr"] = ddr_bytes / share
            if l2_bytes > 0.0:
                if self.view.l2_bandwidth is None:
                    raise UnsupportedCostError("%s: arch lacks l2_bandwidth" % site.path)
                share = self.view.l2_bandwidth * self._util("l2") / active / wave.residency
                per_resource["l2"] = l2_bytes / share
            if l1_5_bytes > 0.0 and self.view.l1_5_bandwidth is not None:
                # L1.5 is a per-SM-group cache: the whole-chip figure is the sum over
                # groups, so an SM never gets more than peak / sm_count of it, however
                # few SMs are active (unlike the pooled DDR/L2 links).
                share = (self.view.l1_5_bandwidth / self.view.sm_count * wave.unit_sms * self._util("l1_5")
                         / wave.residency)
                per_resource["l1_5"] = l1_5_bytes / share
            provenance.append(("device_bandwidth_share",
                               "DDR/L2: device_peak x max_util / active_sms / residency; "
                               "L1.5: device_peak / sm_count x max_util / residency (per-group)"))
            provenance.append(("active_sms", active))
            provenance.append(("read_write_sharing", "read + write requests share one declared peak per level"))
        # On-chip endpoints: read + write bytes of each port from the same traffic.
        port_service = 0.0
        on_chip = []
        for storage in ON_CHIP_LEVELS:
            level_bytes = traffic.level_bytes(storage)
            if level_bytes is None:
                if storage in (op.source, op.destination):
                    raise UnsupportedCostError(
                        "%s: %s endpoint traffic is unknown; cannot price the move" % (site.path, storage)
                    )
                continue
            if level_bytes <= 0.0:
                continue
            on_chip.append(storage)
            bandwidth = {
                "smem": self.view.smem_bandwidth,
                "register": self.view.register_bandwidth,
                "tmem": self.view.tmem_bandwidth,
            }[storage]
            if bandwidth is None:
                raise UnsupportedCostError(
                    "%s: arch provides no %s bandwidth; cannot bind on-chip move service"
                    % (site.path, storage)
                )
            share = bandwidth / self.view.sm_count * wave.unit_sms * self._util(storage) / wave.residency
            service = level_bytes / share
            per_resource[storage] = per_resource.get(storage, 0.0) + service
            port_service = max(port_service, service)
        provenance.append(("on_chip_port_service", "per_sm_bandwidth x max_util / residency over read+write bytes"))
        if self.view.lsu_per_sm is not None or self.view.issue_per_sm is not None:
            # shared LSU ports and the issue slot by access method, an extra bound next to the exclusive smem port
            # above; each only where the arch declares it
            lsu, lsu_global, instructions, method = move_lsu(op, executed, self.view, facts)
            unit_share = wave.unit_sms / wave.residency
            if lsu > 0.0 and self.view.lsu_per_sm is not None:
                per_resource["lsu"] = lsu / (self.view.lsu_per_sm * unit_share * self._util("lsu"))
            if lsu_global > 0.0 and self.view.lsu_global_per_sm is not None:
                per_resource["lsu_global"] = lsu_global / (
                    self.view.lsu_global_per_sm * unit_share * self._util("lsu_global"))
            if instructions > 0.0 and self.view.issue_per_sm is not None:
                per_resource["issue"] = instructions / (self.view.issue_per_sm * unit_share * self._util("issue"))
            provenance.append(("lsu_access", (method, lsu, lsu_global, instructions)))
        engine_rate = self.context.engine_throughput(op.engine)
        if op.engine == "unbound":
            provenance.append(("engine_service", "omitted:engine_unbound"))
        elif engine_rate is not None:
            share = engine_rate * wave.unit_sms * self._util(op.engine) / wave.residency
            per_resource[op.engine] = executed / share
            provenance.append(("engine_service", "context.engine_throughput_bytes_per_s"))
        else:
            per_resource[op.engine] = per_resource.get(op.engine, 0.0) + port_service
            provenance.append((
                "engine_service",
                "proxy:%s_port_bandwidth (no engine throughput for %s)"
                % ("/".join(on_chip) or "none", op.engine),
            ))
        resources = tuple(
            ResourceTiming(name, value) for name, value in sorted(per_resource.items()) if value > 0.0
        )
        service_max = max((r.service_time for r in resources), default=0.0)
        model_cycles = None
        model = self.context.latency_model
        if model is not None and touches_global(op):
            if op.source == "global":
                miss = dram_miss_fraction(traffic)
                # each CTA of a cluster work unit moves its 1/unit_sms share of the tile in parallel
                model_cycles = model.load_cycles(executed / wave.unit_sms, miss)
                provenance.append(("latency_model_miss_fraction", min(max(miss, 0.0), 1.0)))
            elif op.destination == "global":
                model_cycles = model.store_cycles_for(executed / wave.unit_sms)
        extra, extra_source = self._latency_extra(
            op,
            {
                "kind": op.kind, "engine": op.engine, "source": op.source,
                "destination": op.destination, "size_class": _size_class(executed),
            },
            service_max,
            model_cycles,
        )
        completion = service_max + extra
        timing = Timing(completion, resources)
        provenance.extend((
            ("latency_extra_source", extra_source),
            ("payload_bytes", payload),
            ("executed_bytes", executed),
            ("resident_sharing", self.options.resident_sharing),
            ("max_util", tuple((r.resource, self._util(r.resource)) for r in resources)),
            ("traffic_per_execution", traffic.to_dict()),
        ))
        return BoundCost(
            op_id=op.op_id,
            timing=timing,
            service_s=tuple((r.resource, r.service_time) for r in resources),
            completion_latency_s=completion,
            latency_extra_s=extra,
            traffic_per_execution=traffic,
            traffic_source=traffic_source,
            provenance=tuple(provenance),
        )


class BoundOracle:
    """``CostOracle``-compatible resolver bound to one context and cache view."""

    def __init__(
        self,
        oracle: GenericOracle,
        sites: Mapping[str, OpSite],
        binding: BindingContext,
        cache_view: Any,
        facts: Optional[LaunchFacts] = None,
    ) -> None:
        self.oracle = oracle
        self.sites = dict(sites)
        self.binding = binding
        self.cache_view = cache_view
        self.facts = facts
        self.costs = {}  # type: Dict[str, BoundCost]

    def cost(self, op_id: str) -> BoundCost:
        found = self.costs.get(op_id)
        if found is None:
            site = self.sites.get(op_id)
            if site is None:
                raise UnsupportedCostError("oracle has no op for phase %r" % op_id)
            found = self.oracle.resolve(site, self.binding, self.cache_view, self.facts)
            self.costs[op_id] = found
        return found

    def resolve(self, phase: Phase) -> Timing:
        return self.cost(phase.name).timing


__all__ = [
    "ArchView", "BindingContext", "BoundCost", "BoundOracle", "GenericOracle",
    "UnsupportedCostError", "WaveView",
]
