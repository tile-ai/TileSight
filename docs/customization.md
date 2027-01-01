# Customization guide

All examples run on a CPU, after `source venv/bin/activate`. Each accepts another
problem size as `M N K`.

| Goal | Example | Time |
|---|---|---:|
| Predict a GEMM of any size | `python examples/gemm.py` | 2 s |
| Get a full report: time, power, hit rates, timeline | `python examples/report.py` | 10 s |
| Write a new kernel | `python examples/custom_kernel.py` | 2 s |
| Write a kernel for the B200 | `python examples/b200_kernel.py` | 3 s |
| Run your kernel on 8 GPUs | `python examples/multi_gpu_kernel.py` | 5 s |
| Change the hardware | `python examples/custom_hardware.py` | 3 s |
| Calibrate the model for your GPU | `python examples/calibrated_gpu.py` | 3 s |
| Search tile shapes, stages, and launch orders | `python examples/schedule_search.py` | 10 s |
| Overlap all-gather and GEMM as ThunderKittens does | `python examples/multi_gpu.py` | 15 s |

The predictions for modified hardware are what-if results. We validated the model only
on the GPUs in the paper.

## 1. Write a kernel

A kernel is a tile program written with `KernelBuilder`. The syntax is close to
[TileLang](https://github.com/tile-ai/tilelang): the same buffers, copies, and pipelined
loop, but the program is analyzed instead of compiled. The
[syntax reference](syntax.md) lists all calls next to their TileLang form.

[`examples/custom_kernel.py`](../examples/custom_kernel.py) extends a GEMM to
`C = relu(A @ B + bias)`. Only the part after the loop is new:

```python
with loop.epilogue():
    kb.copy(Bias["m", "n"], bias, name="load_bias", engine="ldst")
    kb.elementwise("bias_relu", [acc, bias], out, (("add", 1.0, "cuda"), ("max", 1.0, "cuda"), ("convert", 1.0, "cuda")))
    kb.copy(out, C["m", "n"], name="store_C", engine="ldst")
```

Work that is not a GEMM is given as operation counts per output element.

**From the H200 to the B200.** [`examples/b200_kernel.py`](../examples/b200_kernel.py) writes the
same kernel for the B200. The accumulator moves to tensor memory, and one copy brings it back:

```python
acc = kb.tmem("acc", (BM, BN), "fp32", carried=True)      # was: kb.fragment(...)
...
kb.copy(acc, acc_r, name="tmem_load")                     # tensor memory -> registers
```

The script also asks whether it is worth fusing the bias and the ReLU into the GEMM, or
better to run them as a second kernel.

Larger programs are in
[`refined/model/tilesight/tilesight_new_api/program/examples/`](../refined/model/tilesight/tilesight_new_api/program/examples/):
FlashAttention-3 and -4, multi-head latent attention, reductions, and RMSNorm.

## 2. Read the report

[`examples/report.py`](../examples/report.py) takes `gemm_h200`, `gemm_b200`, `fa3_h200`, or
`fa4_b200`. `report(program, gpu, name)` in the same file works for your own kernel, as
`custom_kernel.py` shows. For FlashAttention-3 on the H200, it prints:

```text
fa3_h200, sustained load
  time      1555.7 us, 2048 tiles on 132 SMs
  clock     1443 MHz, limited by: board
  power     690 W = 87 static and leakage + 3 clock + 388 tensor cores + 137 other on-chip work + 75 HBM
  hit rate  L2 81.4%  (Q0: L1.5 0%, L2 0%; Q1: L1.5 0%, L2 0%; K: L1.5 84%, L2 85%; V: L1.5 84%, L2 85%)
op               count  in flight  utilization (of the launch's slot time)           traffic (share of the launch)
---------------  -----  ---------  ------------------------------------------------  ------------------------------------------------------------------------------------------
load_K           96256  33.9%      l1_5 21.9% · tma 14.0% · smem 14.0% · l2 4.8%     ddr read 99.5 MB (37.4%) · l2 read 683 MB (47.7%) · l1_5 read 4.34 GB (49.6%)
gemm_QK0         96256  23.6%      tensor 22.9% · lsu 15.6% · issue 0.3%             smem read 5.91 GB (28.8%) · register read 34.7 GB (15.4%) · register write 34.7 GB (18.8%)
online_softmax0  96256  24.1%      sfu 23.4% · issue 13.5% · alu 8.7% · fma 5.9%     register read 34.7 GB (15.4%) · register write 19.5 GB (10.6%)
...
```

- `in flight` is the share of a tile's time during which the operation runs. Operations overlap, so
  the shares add up to more than 100%.
- `utilization` is the share of each resource that the operation uses.

It also writes two files to `results/report/`:

| File | Content |
|---|---|
| `NAME.json` | all numbers, with each term of the power model |
| `NAME.trace.json` | timeline. Open it in [Perfetto](https://ui.perfetto.dev) with *Open trace file* |

[`prebuilt/report/`](../prebuilt/report/) has these files for FlashAttention-3, so you can open the
timeline without running anything:

![FlashAttention-3 in Perfetto](../prebuilt/report/fa3_h200_perfetto.png)

- `main spatial` shows the whole kernel: one row per SM, with the tiles that it runs.
- `main work unit` shows the inside of one tile. Rows with `res:` are hardware resources, such as
  the tensor cores (`tensor`) or the special function units (`sfu`). Rows with `actor:` are the
  groups of threads.

## 3. Change the hardware

A GPU is a Python object with public fields. Start from a GPU in
[`refined/model/tilesight/arch/`](../refined/model/tilesight/arch/) (`H200_SXM`, `B200`,
`B6000`, `A100`, `MI210`) and overwrite what you want to change:

```python
arch = H200_SXM().set_to_microbench()      # measured rates
arch.ddr_bandwidth *= 2                    # bytes/s
arch.l2_capacity = 80 * 1024**2            # bytes
sight.analyze(program, arch, options=sight.Options(cache="fast"))
```

| Field | Meaning |
|---|---|
| `sm_count` | number of SMs |
| `fp16_tensor_flops` | tensor-core rate of the whole GPU |
| `sfu_flops` | rate of `exp2`, `rsqrt`, and similar operations, whole GPU |
| `fma_lanes_per_cycle`, `alu_lanes_per_cycle` (H200), `fp32_cuda_core_flops` (other GPUs) | scalar rate, per SM and cycle or for the whole GPU |
| `ddr_bandwidth`, `l2_bandwidth`, `l1_5_bandwidth`, `smem_bandwidth` | bandwidth of the whole GPU |
| `l2_capacity` | effective L2 capacity |
| `configurable_smem_capacity` | shared memory per SM. A program that needs more is rejected |

Most rates are for the whole GPU, so a change of `sm_count` must also scale the rates of
the SMs. `custom()` in [`examples/custom_hardware.py`](../examples/custom_hardware.py) does this. Its output:

```text
GEMM 8192 x 8192 x 8192, BF16, fixed clock
  H200                      1453.9 us   speedup 1.00
  1.5x SMs                  1133.4 us   speedup 1.28
  0.5x HBM bandwidth        2236.3 us   speedup 0.65
  4x L2 capacity            1450.5 us   speedup 1.00
  0.25x HBM bandwidth       4443.8 us   speedup 0.33
  0.25x HBM, 4x L2          2065.1 us   speedup 0.70
Sustained load, H200 with another power limit
   500 W                    2602.1 us   SM clock 843 MHz
   600 W                    2071.1 us   SM clock 1059 MHz
   700 W                    1823.4 us   SM clock 1204 MHz
   800 W                    1694.3 us   SM clock 1298 MHz
```

The power limit belongs to the power model:
`predict(program, arch, model=replace(PowerModel.load("h200_sxm"), ...))`, as in the same file.

## 4. Search a schedule

The tile shape, the number of stages, and the launch order are ordinary arguments.
[`examples/schedule_search.py`](../examples/schedule_search.py) builds one program per schedule,
calls `sight.analyze`, and sorts by time. Change the lists in `itertools.product` to search
another space.

## 5. Add communication

`Node` takes the tile program of one GPU and the communication of its tensors:

```python
node = Node("h200", ranks=8)
node.predict(program, AllGather("A", dim=0, engine=Multicast(sms=8, tile=(256, 128))))
```

[`examples/multi_gpu_kernel.py`](../examples/multi_gpu_kernel.py) adds this to the kernel from
`b200_kernel.py`, and compares copy engines, two numbers of sending SMs, and an all-gather
that runs before the kernel. [`examples/multi_gpu.py`](../examples/multi_gpu.py) does the same for
the GEMM of ThunderKittens on the H200 and the B200.
