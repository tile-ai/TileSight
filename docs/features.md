# Refined model

Paths are relative to `refined/model/tilesight/`. AG+GEMM is an all-gather fused
with a GEMM, and GEMM+RS a GEMM fused with a reduce-scatter.

| Feature | Applies to | Code |
|---|---|---|
| Power and clock (DVFS) | GEMM, FlashAttention-3/4 (FA3, FA4), fused kernels | `power/` |
| Tile-program interface | single-GPU kernels | `tilesight_new_api/program/` |
| Shared HBM and L2 bandwidth, link power | AG+GEMM, GEMM+RS | `distributed/fusion.py` |
| Multicast and remote-atomic bandwidth | AG+GEMM, GEMM+RS | `distributed/nvlink.py` |
| Communication attached to a tile program | AG+GEMM, GEMM+RS | `distributed/node.py`, `distributed/examples.py` |
| Arrival time of each remote row | AG+GEMM | `distributed/node.py`, `distributed/row_profiles.py` |
| NVSwitch reduction (NVLS) | all-reduce | `distributed/nvls.py` |
| Byte counts | collectives, Ulysses | `distributed/switch_collectives.py`, `distributed/ulysses.py` |

## Power and clock (DVFS)

Dynamic voltage and frequency scaling (DVFS) limits the power of a GPU. A dense
kernel under sustained load reaches the board power limit, and the GPU
lowers its clock. `power.predict(program, arch)` solves for time and clock
of a long run together:

1. The performance model counts operations and bytes and gives the time at a clock.
2. The power model converts these event rates into board power.
3. The controller picks the highest clock within the power limit.

`power.predict_run(program, arch, launches, warmup)` covers a run of any length that
starts from idle (`power/window.py`). Two limits act on two time scales:

| | Rated power | Limit from the first launch on | Window of the rated power |
|---|---:|---:|---:|
| B200 | 1000 W | 1310 W | 73 ms |
| H200 | 700 W | 890 W | 82 ms |
| B6000 | 600 W | 745 W | 128 ms |
| A100 PCIe | 300 W | 420 W | 49 ms |

- **Short window**: board power stays below a limit of 1.24 to 1.40 times the rated power.
- **Long window**: the average power over the window stays at the rated power. When the
  average reaches it, the clock drops to that of `power.predict`.

We measured both limits with step loads: a synthetic kernel starts on an idle GPU and
records its own clock every millisecond. No GEMM or attention time is used. The H200
lowers its clock on a 70 ms tick, so single drops vary between 28 and 107 ms. The model
gives the mean. `Node.predict_run` does the same for fused kernels.

The MI210 also starts above its rated power, but returns to it within about 10 ms. The
model therefore uses the sustained clock for all its runs.

The operands matter as well. The short GEMM runs use the default small integers of the
CUTLASS profiler, which draw less power than Gaussian data. On the B6000, they stay
below the rated power, and the clock does not drop.

We fit the energy per event, the voltage-frequency curve, and the static power to
microbenchmarks (`power/calib/*.json`), and two parameters of the H200 limiter
and a DRAM scale to cuBLAS kernels. For the A100, we added
microbenchmarks after a first comparison with GEMM times: tensor work combined with L2
and DRAM reads, which gave a new voltage-frequency curve. No GEMM time is fitted. The limits are 700 W (H200), 1000 W
(B200), 600 W (B6000), and 300 W (A100 PCIe and MI210). The [result matrix](result_matrix.md) compares the
errors with and without DVFS.

To turn DVFS off, call `tilesight.analyze(...)` instead of
`tilesight.power.predict(...)`, or `Node.predict(..., clock="max")` for fused
kernels.

## Tile-program interface

A tile program lists the loads, computation, and stores of one loop iteration,
the buffers and their stages, and the launch order of the tiles. The model
derives the initiation interval, the cache traffic, and the overlap between
tiles from it. FA3 and FA4 follow the configuration in the kernels' source.

## Fused kernels

Computation and communication share HBM and L2 bandwidth. The predicted time is
the longest of the pipeline, the HBM traffic, and the L2 traffic. Multicast
bandwidth depends on the number of streaming multiprocessors (SMs) that send, and
remote atomics have their own bandwidth. The constants are in `data/model_inputs/calibration/`.

`distributed.Node` takes the tile program of one GPU and the communication of its
tensors, for example `AllGather("A", engine=Multicast(sms=8, tile=(256, 128)))`.
`distributed/examples.py` describes AG+GEMM and GEMM+RS in this way. In AG+GEMM, a compute tile waits until the remote row that it reads has arrived.
The multicast timings on eight GPUs behind this step are in
`distributed/row_profiles.py`.

## Collectives

All-reduce overlaps in-switch reduction and multicast. For R bytes reduced and
W bytes multicast, the time is `max(aR + cW, dR + bW)`. Four microbenchmark
points per GPU determine the coefficients (`nvls_four_points.csv`). All-gather
and reduce-scatter move the full tensor over the link, and all-to-all scales
with the batch size.
