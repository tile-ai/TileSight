"""Microbenchmark completion-latency model (opt-in, ``Context.latency_model``).

TileSight prices every op by resource *service* (bytes or work over a bandwidth
share).  By default an op completes when its slowest resource finishes, so the
completion latency of an asynchronous copy equals its bandwidth-share service
time and a two-stage ring always hides it.  On H200 an isolated TMA load of a
48 KiB stage takes ~845 cycles (L2 hit) to ~1500 cycles (DRAM) from issue to
mbarrier completion; with shallow rings part of that is exposed in the period.

``AsyncLatencyModel`` supplies the missing *completion* latency from
architecture microbenchmarks (never from the kernels being evaluated).  The
oracle adds ``extra = max(model completion - bound service, 0)`` to an op, the
same conversion as a ``LatencyEntry(measured_quantity="completion_latency")``.
Nothing else changes: services, cache traffic and the periodic constraint
system are untouched, and the extra latency reaches the result through the
existing paths (dependency weights, buffer-slot lifetimes -> credit II, carried
recurrences -> recurrence II, one-iteration span -> fill/drain).

Per-op rules (latencies in cycles of the SM clock):

* global -> on-chip load:
  ``L0_hit + m * (L0_miss - L0_hit) + bytes / R_load + handoffs * H``, where
  ``m`` is the op's DRAM miss fraction from TileSight's own cache model
  (``ddr_read_bytes / l2_read_request_bytes`` of the bound traffic) and ``H`` a
  cross-warp mbarrier hand-off (slot free -> producer, data ready -> consumer).
* on-chip -> global store: ``L0_store + bytes / R_store`` (issue to write
  completion; a CTA cannot retire before its bulk stores complete).
* tensor compute whose metadata says ``tensor_wait_depth == 0`` (the op waits for
  its own MMAs, e.g. TileLang ``wgmma ... wait<0>`` after every ``T.gemm``):
  completion = service x (1 + ``tensor_wait0_overhead``).  The microbenchmark
  shows a constant throughput deficit (0.905-0.909 of peak for 128x256x64,
  128x128x64 and 128x128x128 tiles), not a fixed drain.  ``wait_depth >= 1``
  (CUTLASS SM90 mainloops keep one batch in flight) or missing metadata: none.
* CUDA/SFU compute: one dependent issue per stated work item on its engine
  (``cuda_dep``/``sfu_dep``).  Warp shuffles of row reductions are not modelled.

The model is a calibration input: it is part of ``Context.canonical()`` (and so
of every digest) and each cost group records its contribution in provenance.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from typing import Any, Dict, Mapping, Optional, Tuple

from .contract import ContractError

TENSOR_WAIT_DEPTH = "tensor_wait_depth"
#: bytes per L2 line, the unit in which a tile load hits or misses (``load_completion="last_line"``)
LINE_BYTES = 128.0
LOAD_COMPLETIONS = ("mean", "last_line")


@dataclass(frozen=True)
class AsyncLatencyModel:
    """Completion latencies of one architecture, in SM cycles, with provenance."""

    arch: str
    load_hit_cycles: float
    load_miss_cycles: float
    load_bytes_per_cycle: float
    handoff_cycles: float = 0.0
    handoffs_per_load: int = 2
    store_cycles: float = 0.0
    store_bytes_per_cycle: float = 0.0     # 0: stores add only store_cycles
    tensor_wait0_overhead: float = 0.0     # fraction of tensor service added when wait_depth == 0
    cuda_dep_cycles: float = 0.0
    sfu_dep_cycles: float = 0.0
    source: str = ""
    #: how a tile load's completion latency combines its lines' hits and misses.
    #: "mean" (default, the rule of the paper): hit + miss_fraction * (miss - hit).
    #: "last_line": the load completes when its last 128-B line arrives, i.e. it pays the miss latency as soon as one
    #: of its nbytes / 128 lines misses: hit + P(any line misses) * (miss - hit), P = 1 - (1 - miss_fraction)^lines
    #: (lines independent).  No new constant: same hit / miss latencies; the line size is the hardware's.
    load_completion: str = "mean"

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("arch", "source", "load_completion"):
                if not isinstance(value, str) or (f.name == "arch" and not value):
                    raise ContractError("AsyncLatencyModel.%s=%r: must be a non-empty string" % (f.name, value))
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                raise ContractError("AsyncLatencyModel.%s=%r: must be a non-negative number" % (f.name, value))
        if self.load_bytes_per_cycle <= 0:
            raise ContractError("AsyncLatencyModel.load_bytes_per_cycle must be positive")
        if self.load_miss_cycles < self.load_hit_cycles:
            raise ContractError("AsyncLatencyModel: load_miss_cycles must be >= load_hit_cycles")
        if self.load_completion not in LOAD_COMPLETIONS:
            raise ContractError("AsyncLatencyModel.load_completion=%r: one of %s" % (self.load_completion, LOAD_COMPLETIONS))

    # -- per-op completion latency ------------------------------------------

    def load_cycles(self, nbytes: float, miss_fraction: float) -> float:
        m = min(max(miss_fraction, 0.0), 1.0)
        if self.load_completion == "last_line":
            m = 1.0 - (1.0 - m) ** max(1.0, nbytes / LINE_BYTES)
        return (self.load_hit_cycles + m * (self.load_miss_cycles - self.load_hit_cycles)
                + nbytes / self.load_bytes_per_cycle + self.handoffs_per_load * self.handoff_cycles)

    def store_cycles_for(self, nbytes: float) -> float:
        rate = self.store_bytes_per_cycle
        return self.store_cycles + (nbytes / rate if rate > 0 else 0.0)

    def tensor_completion_factor(self, metadata: Mapping[str, Any]) -> float:
        """Completion / service of a tensor op (1.0 when the model does not apply)."""

        depth = metadata.get(TENSOR_WAIT_DEPTH)
        if depth is None or depth:
            return 1.0
        return 1.0 + self.tensor_wait0_overhead

    def engine_dep_cycles(self, engine: str) -> float:
        return {"cuda": self.cuda_dep_cycles, "sfu": self.sfu_dep_cycles}.get(engine, 0.0)

    # -- identity -------------------------------------------------------------

    def canonical(self) -> Dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.load_completion == "mean":         # default: the digest of every existing profile is unchanged
            del out["load_completion"]
        return out

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.canonical(), sort_keys=True).encode()).hexdigest()


def tensor_issue(wait_depth: int = 0) -> Tuple[Tuple[str, Any], ...]:
    """Metadata pairs for ``KernelBuilder.gemm(issue=...)``.

    ``wait_depth``: MMA batches the issuing warpgroup leaves in flight after the op
    (0 = ``wgmma.wait_group 0`` / TileLang ``wait<0>``; CUTLASS SM90 mainloops use 1).
    """

    if not isinstance(wait_depth, int) or isinstance(wait_depth, bool) or wait_depth < 0:
        raise ContractError("tensor_issue: wait_depth must be a non-negative int")
    return ((TENSOR_WAIT_DEPTH, wait_depth),)


# ---------------------------------------------------------------------------
# Measured profiles
# ---------------------------------------------------------------------------
# The numbers live with the architectures (tilesight/arch/measured_latency.py; set_to_microbench() stores them
# as ``arch.latency_spec``); each has its microbenchmark source there and in
# microbenchmarks  The constants below are the same data as objects.

from tilesight.arch.measured_latency import LOAD_PROTOCOLS, SPECS as _MEASURED  # noqa: E402

LOAD_PROTOCOL = "load_protocol"   # launch metadata key: the program's global->on-chip load protocol


_REGISTRY = {}  # (gpu key, protocol) -> the one AsyncLatencyModel object of that measured profile


def _measured(key: str, protocol: str) -> "AsyncLatencyModel":
    if (key, protocol) not in _REGISTRY:
        _REGISTRY[(key, protocol)] = AsyncLatencyModel(**_MEASURED[key]["protocols"][protocol])
    return _REGISTRY[(key, protocol)]


#: H200 SXM, TMA + mbarrier (microbenchmark on h200)
H200_SXM_LATENCY = _measured("h200", "tma_mbarrier")
#: B200, TMA + mbarrier (microbenchmark on b200); tensor_wait0_overhead is a lossy fit
B200_LATENCY = _measured("b200", "tma_mbarrier")
#: B6000 (RTX PRO 6000 Blackwell Server), TMA + mbarrier and cp.async + __syncthreads
B6000_TMA_LATENCY = _measured("b6000", "tma_mbarrier")
B6000_CPASYNC_LATENCY = _measured("b6000", "cp_async_bar")
#: A100, cp.async + __syncthreads, measured on an A100-SXM4-40GB (reference for the 80GB card)
A100_CPASYNC_LATENCY = _measured("a100_40g", "cp_async_bar")
#: MI210, CK buffer_load -> LDS + s_barrier
MI210_CK_LATENCY = _measured("mi210", "buffer_lds")

#: default-protocol profile of every measured GPU
LATENCY_PROFILES = {key: _measured(key, spec["default_protocol"]) for key, spec in _MEASURED.items()}


def latency_profile(arch: Any, protocol: Optional[str] = None) -> Optional[AsyncLatencyModel]:
    """The measured profile of an architecture (object with ``latency_spec``, or its id string).

    ``protocol`` selects the load protocol (``LOAD_PROTOCOLS``); ``None`` uses the architecture's default.
    Returns ``None`` when the architecture has no measured spec; raises when the protocol was not measured.
    """

    spec = _MEASURED.get(arch) if isinstance(arch, str) else getattr(arch, "latency_spec", None)
    if not spec:
        return None
    protocol = protocol or spec["default_protocol"]
    if protocol not in spec["protocols"]:
        raise ContractError("no measured %r latency profile for %s (measured: %s)"
                            % (protocol, arch if isinstance(arch, str) else type(arch).__name__,
                               ", ".join(sorted(spec["protocols"]))))
    if isinstance(arch, str):
        return _measured(arch, protocol)
    return AsyncLatencyModel(**spec["protocols"][protocol])   # the arch object's own (possibly edited) values


def program_load_protocol(program: Any) -> Optional[str]:
    """The load protocol the program's launches declare (metadata ``load_protocol``), or ``None``."""

    found = set()
    for launch in program.launches:
        value = dict(launch.metadata).get(LOAD_PROTOCOL)
        if value is not None:
            found.add(value)
    if len(found) > 1:
        raise ContractError("launches declare different load protocols %s; resolve latency_model per launch"
                            % sorted(found))
    protocol = found.pop() if found else None
    if protocol is not None and protocol not in LOAD_PROTOCOLS:
        raise ContractError("load_protocol=%r: must be one of %s" % (protocol, ", ".join(LOAD_PROTOCOLS)))
    return protocol


__all__ = ["A100_CPASYNC_LATENCY", "AsyncLatencyModel", "B200_LATENCY", "B6000_CPASYNC_LATENCY", "B6000_TMA_LATENCY",
           "H200_SXM_LATENCY", "LATENCY_PROFILES", "LOAD_PROTOCOL", "LOAD_PROTOCOLS", "MI210_CK_LATENCY",
           "TENSOR_WAIT_DEPTH", "latency_profile", "program_load_protocol", "tensor_issue"]
