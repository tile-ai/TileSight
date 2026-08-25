"""Historical audit of the public TileSight FA-prefill model against Table 4.

The paper reports batch=1, num_heads=64 and head_dim=128, but omits the
sequence length and the number of KV heads.  This script therefore sweeps
explicit candidate values; matching 5.73 ms is parameter recovery, not an
independent reproduction of the published experiment.

The script imports the implementation directly from a DeepStack checkout.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


PAPER_TILESIGHT_MS = 5.73
PAPER_NCU_MS = 5.58


@dataclass(frozen=True)
class AuditRow:
    seq: int
    num_kv_heads: int
    predicted_ms: float
    versus_paper_tilesight_pct: float
    versus_paper_ncu_pct: float
    l2_hit_pct: float
    l2_util_pct: float
    smem_util_pct: float
    tensor_util_pct: float
    two_gemm_tensor_util_pct: float
    sfu_util_pct: float
    stage_ms: list[float]


def _load_model(deepstack_root: Path):
    deepstack_src = deepstack_root / "src" / "deepstack"
    tilesight_src = deepstack_root / "src" / "tilesight"
    for source_root in (deepstack_src, tilesight_src):
        if not source_root.is_dir():
            raise FileNotFoundError(f"missing source directory: {source_root}")
        sys.path.insert(0, str(source_root))

    import torch
    from mosaic.arch.h100 import H100
    from mosaic.cost.op_perf_stats import OpPerfStats
    from mosaic.op_dtype.fa_prefill_wrapper import fa_prefill_wrapper
    from mosaic.parallelism.parallel import ParallelScheme
    from mosaic.utils import Modeling_Granularity, OpBytes, Tensor_Loc

    return {
        "torch": torch,
        "H100": H100,
        "OpPerfStats": OpPerfStats,
        "fa_prefill_wrapper": fa_prefill_wrapper,
        "ParallelScheme": ParallelScheme,
        "Modeling_Granularity": Modeling_Granularity,
        "OpBytes": OpBytes,
        "Tensor_Loc": Tensor_Loc,
    }


def _profile_one(model, seq: int, num_kv_heads: int) -> AuditRow:
    torch = model["torch"]
    arch = model["H100"]()
    parallel = model["ParallelScheme"]()
    granularity = model["Modeling_Granularity"](
        mode="coarse", comp_comm_overlap=True, auto_tune=False
    )
    atten_bytes = model["OpBytes"](
        input1=model["Tensor_Loc"](torch.bfloat16, "ddr"),
        input2=model["Tensor_Loc"](torch.bfloat16, "ddr"),
        output=model["Tensor_Loc"](torch.bfloat16, "ddr"),
    )
    stats = model["OpPerfStats"](op_name="fa3_table4_audit", dump_perf_log=False)

    _, predicted_s = model["fa_prefill_wrapper"](
        bs=1,
        seq=seq,
        hidden=64 * 128,
        num_head=64,
        num_kv_head=num_kv_heads,
        head_dim=128,
        parallel=parallel,
        atten_parallel=parallel,
        atten_bytes=atten_bytes,
        granularity=granularity,
        single_chip=arch,
        noc_hierarchy=None,
        stats=stats,
    )
    stats.finalize(total_time_s=predicted_s)
    predicted_ms = predicted_s * 1e3
    stage_ms = [float(row[0]) * n * 1e3 for row, n in stats._hete_rows]
    # FA3 performs Q@K and P@V.  Counting both tensor-core GEMMs gives this
    # independent utilization check.  The archived four-stage wrapper's
    # stage-2 formula omits tb_m, so its aggregated tensor_util_pct accounts
    # for almost exactly one of the two GEMMs.
    two_gemm_flops = 4 * 64 * seq * seq * 128
    two_gemm_tensor_util_pct = (
        two_gemm_flops / arch.fp16_tensor_flops / predicted_s * 100
    )

    return AuditRow(
        seq=seq,
        num_kv_heads=num_kv_heads,
        predicted_ms=predicted_ms,
        versus_paper_tilesight_pct=(predicted_ms / PAPER_TILESIGHT_MS - 1.0) * 100,
        versus_paper_ncu_pct=(predicted_ms / PAPER_NCU_MS - 1.0) * 100,
        l2_hit_pct=stats.l2_hit_rate_pct,
        l2_util_pct=stats.l2_util_pct,
        smem_util_pct=stats.smem_l1_util_pct,
        tensor_util_pct=stats.tensor_util_pct,
        two_gemm_tensor_util_pct=two_gemm_tensor_util_pct,
        sfu_util_pct=stats.sfu_util_pct,
        stage_ms=stage_ms,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepstack-root", type=Path, required=True)
    parser.add_argument(
        "--seq",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096, 6144, 8192, 12288, 16384],
    )
    parser.add_argument("--kv-heads", type=int, nargs="+", default=[4, 8, 64])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    model = _load_model(args.deepstack_root.resolve())
    rows = [
        _profile_one(model, seq=seq, num_kv_heads=kv_heads)
        for kv_heads in args.kv_heads
        for seq in args.seq
    ]
    rows.sort(key=lambda row: (abs(row.predicted_ms - PAPER_TILESIGHT_MS), row.seq))

    print(
        "seq kv_heads predicted_ms vs_TS_% vs_NCU_% "
        "L2_hit_% L2_util_% SMEM_% TC_source_% TC_2gemm_% SFU_% stages_ms"
    )
    for row in rows:
        stages = ",".join(f"{value:.4f}" for value in row.stage_ms)
        print(
            f"{row.seq:5d} {row.num_kv_heads:8d} {row.predicted_ms:12.5f} "
            f"{row.versus_paper_tilesight_pct:7.2f} "
            f"{row.versus_paper_ncu_pct:8.2f} "
            f"{row.l2_hit_pct:8.2f} {row.l2_util_pct:9.2f} "
            f"{row.smem_util_pct:6.2f} {row.tensor_util_pct:11.2f} "
            f"{row.two_gemm_tensor_util_pct:10.2f} "
            f"{row.sfu_util_pct:5.2f} {stages}"
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "warning": (
                "Table 4 omits sequence length and KV-head count; this is a "
                "candidate sweep, not an independent reproduction."
            ),
            "paper": {
                "tilesight_ms": PAPER_TILESIGHT_MS,
                "ncu_ms": PAPER_NCU_MS,
                "batch": 1,
                "num_heads": 64,
                "head_dim": 128,
            },
            "rows_nearest_first": [asdict(row) for row in rows],
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
