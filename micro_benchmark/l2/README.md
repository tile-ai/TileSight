# L2 capacity

```bash
python micro_benchmark/l2/l2_capacity.py micro_benchmark/l2/data/l2_bandwidth_*.csv        # our sweeps, no GPU needed
python micro_benchmark/l2/l2_split.py my_gpu.jsonl --arch sm_80                            # measure how much fits
```

In `l2_capacity.py`, all SMs repeatedly read the same data, and the size of the data grows. The script reports the size where
the read bandwidth starts to fall.

The model uses an effective capacity, which can be smaller than the physical L2:

| GPU | L2 reported by CUDA | Effective capacity in Fig. 6 |
|---|---:|---:|
| A100 | 40 MiB | 30 MiB |
| H200 | 60 MiB | 40 MiB |
| B200 | 126.5 MiB | 83 MiB |
| B6000 | 128 MiB | 128 MiB |

`l2_split.py` measures how much data fits in the L2 from the latency of each access. Our reports are in [`data/`](data/).
