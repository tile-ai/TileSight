"""Control-node kind policies; effects remain owned by the surface catalog."""

_CONTROL_CALLS = {
    "tirx.ptx_commit_group": "sync",
    "tl.set_max_nreg": "token",
    "tl.named_barrier_arrive": "barrier",
    "tl.fence_proxy_async": "fence",
    "tl.mbarrier_wait_parity": "wait",
    "tirx.ptx_arrive_barrier": "barrier",
    "tl.wait_wgmma": "wait",
    "tl.warpgroup_fence_operand": "fence",
    "tir.tvm_storage_sync": "sync",
    "tirx.tvm_storage_sync": "sync",
    "tl.storage_sync": "sync",
}

_PERSISTENT_BREAK_CALLS = {
    "tl.break_loop",
    "tl.break_loop_if",
    "tl.loop_break",
    "tl.tileop.break_loop",
}
