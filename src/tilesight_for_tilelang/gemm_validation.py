"""CUPTI K-sweep parsing and affine mainloop validation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CuptiSweepPoint:
    k: int
    block_k: int
    average_s: float
    median_s: float
    minimum_s: float
    maximum_s: float
    standard_deviation_s: float
    instances: int
    source: str

    @property
    def iterations(self) -> int:
        if self.k <= 0 or self.block_k <= 0 or self.k % self.block_k:
            raise ValueError("K must be a positive multiple of block_k")
        return self.k // self.block_k


@dataclass(frozen=True)
class AffineTimingFit:
    intercept_s: float
    slope_s_per_iteration: float
    r_squared: float
    point_count: int

    def predict(self, iterations: int) -> float:
        return self.intercept_s + self.slope_s_per_iteration * iterations


def read_nsys_kernel_summary(
    path: str | Path,
    *,
    k: int,
    block_k: int,
    kernel_name: str = "kernel_kernel",
) -> CuptiSweepPoint:
    """Read one exact kernel row from ``nsys stats cuda_gpu_kern_sum`` CSV."""

    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        lines = stream.readlines()
    try:
        header_index = next(
            index for index, line in enumerate(lines) if line.startswith("Time (%)")
        )
    except StopIteration as error:
        raise ValueError(f"no Nsight Systems CSV header in {source}") from error
    rows = list(csv.DictReader(lines[header_index:]))
    matches = [item for item in rows if item.get("Name") == kernel_name]
    if len(matches) != 1:
        raise ValueError(
            f"expected one {kernel_name!r} row in {source}, found {len(matches)}"
        )
    row = matches[0]

    def ns(field: str) -> float:
        return float(row[field]) * 1.0e-9

    return CuptiSweepPoint(
        k=k,
        block_k=block_k,
        average_s=ns("Avg (ns)"),
        median_s=ns("Med (ns)"),
        minimum_s=ns("Min (ns)"),
        maximum_s=ns("Max (ns)"),
        standard_deviation_s=ns("StdDev (ns)"),
        instances=int(row["Instances"]),
        source=str(source),
    )


def fit_cupti_k_sweep(
    points: Iterable[CuptiSweepPoint],
    *,
    statistic: str = "average",
) -> AffineTimingFit:
    """Fit ``kernel_time = intercept + K_iterations * steady_II``."""

    values = tuple(points)
    if len(values) < 2:
        raise ValueError("an affine fit needs at least two sweep points")
    if statistic not in ("average", "median"):
        raise ValueError("statistic must be 'average' or 'median'")
    xs = [float(item.iterations) for item in values]
    ys = [
        item.average_s if statistic == "average" else item.median_s
        for item in values
    ]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_variance = sum((item - x_mean) ** 2 for item in xs)
    if x_variance <= 0.0:
        raise ValueError("sweep points must contain distinct K iteration counts")
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / x_variance
    intercept = y_mean - slope * x_mean
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    total = sum((y - y_mean) ** 2 for y in ys)
    r_squared = 1.0 if total == 0.0 and residual == 0.0 else 1.0 - residual / total
    if not all(math.isfinite(item) for item in (slope, intercept, r_squared)):
        raise ValueError("non-finite affine fit")
    return AffineTimingFit(intercept, slope, r_squared, len(values))
