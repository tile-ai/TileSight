"""Opt-in stage-cost example for TopK, TopP, and fused TopKTopP."""

from dataclasses import dataclass
import math
from typing import Mapping

from tilesight.modeling import program as P

DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
OPERATORS = {"topk", "topp", "topk_topp"}


@dataclass(frozen=True)
class Workload:
    """Resolved configuration from a kernel adapter, with per-row quantities."""

    operator: str
    batch: int
    vocab: int
    dtype: str
    threads: int
    parts: int = 1
    residency: int = 1
    cluster_size: int = 1
    slots: int = 0
    passes: int = 0
    bins: int = 256
    streamed_elements: int = 0
    grid_barriers: int = 0

    def __post_init__(self):
        if self.operator not in OPERATORS or self.dtype not in DTYPE_BYTES:
            raise ValueError("Unsupported sampling operator or dtype")
        positive = (self.batch, self.vocab, self.threads, self.parts,
                    self.residency, self.cluster_size, self.bins)
        if any(type(n) is not int or n < 1 for n in positive):
            raise ValueError("Launch and shape extents must be positive integers")
        optional = (self.slots, self.passes, self.streamed_elements, self.grid_barriers)
        if any(type(n) is not int or n < 0 for n in optional):
            raise ValueError("Optional work extents must be nonnegative integers")
        if self.streamed_elements > self.vocab or self.parts % self.cluster_size:
            raise ValueError("Inconsistent row extent or cluster layout")

    @property
    def ctas(self):
        return self.batch * self.parts

    def geometry(self, sm_count):
        if type(sm_count) is not int or sm_count < self.cluster_size:
            raise ValueError("SM count is smaller than a cluster or invalid")
        units = self.ctas // self.cluster_size
        capacity = (sm_count // self.cluster_size) * self.residency
        return {
            "ctas": self.ctas,
            "work_units": units,
            "capacity": capacity,
            "waves": math.ceil(units / capacity),
            "tail_units": units % capacity,
        }


@dataclass(frozen=True)
class Scenario:
    """Per-row activity from source analysis or an explicitly labeled input prior."""

    radix_rounds: int = 0
    weighted_rounds: int = 0
    weighted_updates: int = 0
    weighted_hot: int = 0
    padded_visits: int = 0
    radix_hot: int = 0
    bypass_private_site_bytes: int = 0
    search_private_site_bytes: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in vars(self).values()):
            raise ValueError("Scenario activity must be nonnegative integer counts")


def branch_for(work, k):
    """Resolve a uniform k. None leaves the integer-search decision unknown."""
    if work.operator == "topp":
        return "weighted"
    if k is None:
        return "conditional"
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if k < work.vocab:
        return "regular"
    return "bypass" if work.operator == "topk" else "weighted_only"


def per_cta_io(work):
    """Average logical traffic, including explicit TopP streaming and scratch."""
    size = DTYPE_BYTES[work.dtype]
    parameter_bytes = 8 if work.operator == "topk_topp" else 4
    read = (work.vocab * size + parameter_bytes) / work.parts
    write = work.vocab * size / work.parts
    if work.operator == "topp":
        read += work.streamed_elements * size * (work.passes + 1) / work.parts
        if work.parts > 1:
            scratch = 4 * (1 + work.bins * work.passes)
            read += work.parts * scratch
            write += scratch
    return read, write


def io_program(work):
    """Use the native scheduler for interface traffic on ordinary CTA launches."""
    if work.cluster_size != 1:
        raise ValueError("Cluster I/O needs a rank-aware kernel adapter")
    read, write = per_cta_io(work)
    body = P.Sequence((
        P.Load("row_read", "global", "register", engine="ldst", bytes=read),
        P.Store("mask_write", "register", "global", engine="ldst", bytes=write),
    ))
    return P.Program((P.Launch(
        "mask", body, (P.WorkAxis("cta", work.ctas),), threads=work.threads,
        residency=work.residency,
    ),), name="sampling_interface")


def topp_features(work, scenario, waves):
    return (
        1,
        waves * work.passes,
        waves * scenario.weighted_updates / work.parts / 100_000,
        work.grid_barriers,
        work.passes * work.parts if work.parts > 1 else 0,
    )


def skip_features(work, scenario, waves):
    return (
        waves * work.vocab * scenario.weighted_rounds / 128_256,
        waves * scenario.weighted_updates / 32_768,
        waves * scenario.weighted_hot / 32_768,
    )


def topk_search_features(scenario):
    return (
        scenario.radix_rounds,
        scenario.padded_visits / 100_000,
        scenario.radix_hot / 1_000,
        scenario.search_private_site_bytes / 1_024,
    )


def dot(features, coefficients):
    if len(features) != len(coefficients) or any(
        not math.isfinite(x) or x < 0 for x in coefficients
    ):
        raise ValueError("Profile coefficients must be finite, nonnegative, and match the features")
    return sum(x * y for x, y in zip(features, coefficients))


def interpolate(vocab, rates):
    """Interpolate calibrated widths; reject extrapolation."""
    values = sorted((int(width), rate) for width, rate in rates.items())
    if len({width for width, _ in values}) != len(values) or any(
        width < 1 or not math.isfinite(rate) or rate < 0 for width, rate in values
    ):
        raise ValueError("Invalid width calibration table")
    if len(values) < 2 or not values[0][0] <= vocab <= values[-1][0]:
        raise ValueError("Vocabulary outside calibrated width range")
    for (a, left), (b, right) in zip(values, values[1:]):
        if vocab <= b:
            return left + (right - left) * (vocab - a) / (b - a)
    raise AssertionError("No interpolation interval")


def calibrated_extra_us(
    work: Workload, scenario: Scenario, profile: Mapping, architecture: str, k
):
    """Return a per-launch empirical residual, in microseconds.

    The analytical I/O/service estimate is supplied separately by the caller.
    The residual already includes the fitted wave effect.
    """
    if profile["schema_version"] != 1 or profile["architecture"] != architecture:
        raise ValueError("Calibration profile version or architecture mismatch")
    branch = branch_for(work, k)
    if branch == "conditional":
        raise ValueError("Bind k or evaluate both documented scenarios")
    if work.cluster_size != 1 or work.residency != profile["residency"]:
        raise ValueError("Launch cluster or residency outside this profile")
    waves = work.geometry(profile["sm_count"])["waves"]
    rates = profile["rates"]
    if work.operator == "topk" and work.batch == 1 and work.parts == 1:
        if not 32_768 <= work.vocab <= 128_256 or work.threads != 1024:
            raise ValueError("TopK shape outside the S5000 calibration envelope")
        values = rates["topk_b1"]
        base = dot((1, 2 * work.vocab * DTYPE_BYTES[work.dtype] / 262_144), values["base"])
        base += dot(
            (scenario.bypass_private_site_bytes,), (values["private_by_dtype"][work.dtype],)
        )
        return base if branch == "bypass" else base + dot(topk_search_features(scenario), values["search"])
    if work.operator == "topp" and work.dtype == "float32":
        if work.passes != 4 or work.bins != 256 or not 32_768 <= work.vocab <= 131_072:
            raise ValueError("TopP route outside the FP32 calibration envelope")
        return dot(topp_features(work, scenario, waves), rates["topp_fp32"])
    if work.operator == "topk_topp" and work.dtype == "float32" and work.parts == 1:
        if work.threads != 1024 or not 32_768 <= work.vocab <= 128_256:
            raise ValueError("Fused route outside the FP32 calibration envelope")
        if branch == "weighted_only":
            return dot(skip_features(work, scenario, waves), rates["fused_skip_fp32"])
        return waves * interpolate(work.vocab, rates["fused_regular_fp32_per_wave"])
    raise ValueError("No calibrated profile for this operator, dtype, and launch")
