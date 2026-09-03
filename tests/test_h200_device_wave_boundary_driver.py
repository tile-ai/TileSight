from __future__ import annotations

import pytest

from experiments.drivers.tilelang_device_wave_boundary_cupti import (
    H200_SMEM_BYTES_PER_SM,
    _shared_bytes_for_residency,
)
from tools.run_h200_device_wave_boundary_split import _kernel_symbol
from tools.tileops_cupti_validation import retain_proven_owned_compute_pids


@pytest.mark.parametrize("residency", [1, 2, 4, 8])
def test_shared_memory_request_mechanically_targets_residency(residency: int) -> None:
    shared = _shared_bytes_for_residency(residency)

    assert shared % 256 == 0
    assert H200_SMEM_BYTES_PER_SM // shared == residency


def test_generated_cuda_symbol_parser_deduplicates_declaration_and_body(tmp_path) -> None:
    source = tmp_path / "kernel.cu"
    source.write_text(
        'extern "C" __global__ void main_kernel(int* x);\n'
        'extern "C" __global__ void __launch_bounds__(128, 1) main_kernel(int* x) {}\n',
        encoding="utf-8",
    )

    assert _kernel_symbol(source) == "main_kernel"


def test_gpu_monitor_keeps_only_previously_proven_reparented_pid_owned() -> None:
    owned: set[int] = set()
    first = {"compute_pids": [101], "foreign_compute_pids": []}
    retain_proven_owned_compute_pids(first, owned)
    reparented = {"compute_pids": [101, 202], "foreign_compute_pids": [101, 202]}
    retain_proven_owned_compute_pids(reparented, owned)

    assert owned == {101}
    assert reparented["foreign_compute_pids"] == [202]
