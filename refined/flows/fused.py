"""AG+GEMM and GEMM+RS of ThunderKittens on eight GPUs: the GEMM of one rank as a tile program, with communication attached to its tensors.

Tile order, CTA assignment and reserved communication SMs follow kernels/parallel/{ag_gemm,gemm_rs}; see tilesight/distributed/examples.py.
No measured time is an input.
"""
from tilesight.distributed import Node
from tilesight.distributed.examples import tk_ag_gemm, tk_gemm_rs


def predict_ms(gpu, op, m, k, n, comm_sms, rank=0):
    node = Node(gpu.lower(), ranks=8)
    program, comm, args = tk_ag_gemm(node, m, k, n, comm_sms=comm_sms, rank=rank) if op == "ag_gemm" else tk_gemm_rs(node, m, k, n, rank=rank)
    sms, persistent = args["sms_per_tile"], args.get("persistent")
    compute = node.compute(node.place(program, (comm,), sms_per_tile=sms, persistent=persistent), sms_per_tile=sms, options=args["options"], data=args["data"])
    p, top = (node.predict(program, comm, compute=compute, clock=clock, **args) for clock in ("dvfs", "max"))
    short = node.predict_run(program, comm, 20, 5, compute=compute, **args)          # 25 iterations from idle, the first 5 not timed
    return dict(no_dvfs_ms=1e3 * top.total_s, dvfs_ms=1e3 * p.total_s, short_ms=1e3 * short, target_mhz=p.clock_hz / 1e6, board_w=p.power_w,
                limited_by=p.fused.solution.limited_by, bottleneck=p.bottleneck)
