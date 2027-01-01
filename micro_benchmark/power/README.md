# Power calibration

The `refined` model predicts the clock under a power limit. It needs the energy of each
kind of operation, the voltage curve, and the idle and leakage power. These microbenchmarks
run one unit at a time (tensor cores, FP32, SFU, shared memory, L2, HBM) at several SM counts
and with several data patterns, and record the board power and the SM clock.

## Refit our calibrations

The runs of our GPUs are in `data/`. This needs no GPU:

```bash
python micro_benchmark/power/calibrate.py b200          # or a100, h200, b6000
```

The script fits the model and compares it with the calibration in
`refined/model/tilesight/power/calib/`:

| GPU | Fitted values within 0.1% | Others |
|---|---:|---|
| A100 80GB PCIe | 82 of 84 | maximum clock and power level, set from the runs |
| H200 | 76 of 81 | memory power and die limit, set from cuBLAS GEMMs |
| B200 | 85 of 85 | |
| B6000 | 92 of 92 | |

## Calibrate your GPU

| | A100, B6000 | H200, B200 |
|---|---|---|
| Kernels | `power_ubench.cu` | `power_bench.cuh`, `power_bench_h200.cu`, `power_bench_b200.cu` |
| Run | `run_ubench.py`, `sweep_a100.sh` | `run_powerbench.py`, with the plans in `plans_h200.py` and `plans_b200.py` |
| Fit | `fit_ubench.py` (B6000), `fit_a100.py` | `fit_powerbench.py` |

On a B6000:

```bash
cd micro_benchmark/power && mkdir -p build data/my_gpu
nvcc -O3 -std=c++17 -arch=sm_120a power_ubench.cu -o build/power_ubench -lnvidia-ml -lpthread
python run_ubench.py --gpu 0 --plan calib   --nsm 188 --out data/my_gpu/calib.jsonl                  # about 30 min
python run_ubench.py --gpu 0 --plan supp_cp --nsm 188 --out data/my_gpu/supp_cp.jsonl
python fit_ubench.py data/my_gpu/calib.jsonl data/my_gpu/supp_cp.jsonl --name my_gpu --out my_fit --l2-core \
    --p-cap 600 --f-ref 2430e6 --sm-count 188 --arch-tensor-flops 432.86e12
```

Set `--p-cap` to the power limit, `--f-ref` to the maximum SM clock, and `--arch-tensor-flops` to the
tensor rate of the GPU description. `run_ubench.py` skips the FP8 runs on a GPU without FP8 tensor instructions, such as the A100.

For the A100, `sweep_a100.sh` runs these plans and adds runs at more clocks. `fit_a100.py` then fits a free voltage curve instead of a straight line:

```bash
cd micro_benchmark/power && mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_80 power_ubench.cu -o build/power_ubench -lnvidia-ml -lpthread
./sweep_a100.sh data/my_a100
python fit_a100.py data/my_a100/{calib,supp_cp,feed,warps,vf}.jsonl --out my_a100.json
```

The H200 and the B200 have their own library, which uses their native tensor instructions and TMA loads. On an H200:

```bash
cd micro_benchmark/power && mkdir -p data/my_h200
nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -Xcompiler -fPIC -shared power_bench_h200.cu -o libpowerbench_h200.so
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
for plan in calib supp supp2 cuda thermal; do
  python run_powerbench.py h200 --gpu 0 --plan $plan --out data/my_h200/$plan.jsonl
done
cp data/h200/level_split.json data/my_h200/             # or measure it, see below
python calibrate.py h200 --data data/my_h200 --out my_h200.json
```

On a B200, replace `h200` by `b200` and `90a` by `100a`, and run the plans `calib cuda repeat supp l15 thermal`.
The runs are appended to the output files, so use a new folder for every calibration.

`level_split.json` has the shares of the loaded bytes that come from the L1.5, the L2, and the HBM. To measure it with `ncu`, which needs
[permission to read the hardware counters](https://developer.nvidia.com/ERR_NVGPUCTRPERM):

```bash
METRICS=$(python -c "import level_split; print(','.join(level_split.METRICS))")
ncu --csv --metrics $METRICS --target-processes all python level_split.py h200 run > split.csv
python level_split.py h200 parse split.csv > split.json && mv split.json data/my_h200/level_split.json
```

On the B200, `gemm_pipeline.py` and `fit_pipeline.py` add the energy of moving tiles through a pipelined loop. `gemm_pipeline.py`
explains its steps. Without its output, `calibrate.py` leaves this energy out.

## Short runs

Under a heavy load, our GPUs exceeded their power limit for about 30 to 100 ms before the clock dropped. `short_runs.sh` starts a heavy load
on an idle GPU and records this drop. It gives the power before the drop (`p_fast_w`) and
the averaging window (`window_s`):

```bash
cd micro_benchmark/power && ./short_runs.sh h200
```

| | Power limit | `p_fast_w` | `window_s` |
|---|---:|---:|---:|
| A100 80GB PCIe | 300 W | 420 W | 49 ms |
| H200 | 700 W | 890 W | 82 ms |
| B200 | 1000 W | 1310 W | 73 ms |
| B6000 | 600 W | 745 W | 128 ms |

The fit does not set these two values. Add them to the new calibration by hand, together with `p_idle_w`, the power of the idle GPU.
To use a new calibration, save it in `refined/model/tilesight/power/calib/` and load it with `PowerModel.load`.
