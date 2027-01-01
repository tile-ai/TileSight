# Interconnect

These microbenchmarks measure the communication constants of the `refined` model. To recompute
our constants from the stored runs, without a GPU:

```bash
python micro_benchmark/interconnect/fit_interconnect.py
```

| Measurement | GPUs | Constants |
|---|---:|---|
| `link` | 2 | bandwidth and energy of remote stores and atomic adds |
| `multicast` | 2 | multicast bandwidth against the number of sending SMs, and energy |
| `nvls` | 8 | reduction and multicast in the NVLink switch (NVLS), alone and at the same time |
| `multicast.cu` | 2, 4, 8 | time to deliver one row of tiles, for the overlap of all-gather and GEMM |

The first three use the tensors of [ThunderKittens](https://github.com/HazyResearch/ThunderKittens)
(commit `4b0aa30d`), PyTorch, and `nvidia-ml-py`:

```bash
cd micro_benchmark/interconnect
TK_ROOT=path/to/ThunderKittens ./build.sh H100          # H100 for the H200, B200 for the B200
torchrun --standalone --nproc_per_node=2 run_interconnect.py link      --out link.jsonl
torchrun --standalone --nproc_per_node=2 run_interconnect.py multicast --out multicast.jsonl
torchrun --standalone --nproc_per_node=8 run_interconnect.py nvls      --out nvls.jsonl
python fit_interconnect.py --gpu H200 link.jsonl multicast.jsonl nvls.jsonl
```

The energy of stores and adds is the difference between a remote and a local run at the same rate. Multicast has no
local run, so its local power comes from the power model at the measured clock and temperature.

`multicast.cu` needs only CUDA:

```bash
nvcc -O3 -std=c++17 -arch=sm_90a multicast.cu -lcuda -o multicast        # sm_100a for the B200
./multicast --cluster=1 > rank.csv                                       # --cluster=2 for the B200
python summarize_multicast.py rank.csv
```

## NVLS

Reducing R bytes and multicasting W bytes at the same time takes `max(a R + c W, d R + b W)`.
The pure loads give `a` and `b`. Two mixes, 3:1 and 1:3, give `c` and `d`. An all-reduce has R = W
and is not used for the fit.

The constants go to `data/model_inputs/calibration/` and to `NVLinkProfile` and `NVLSService` in
`refined/model/tilesight/distributed/`.
