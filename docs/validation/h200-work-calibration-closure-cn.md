# H200 Work Calibration 闭环报告

> 日期：2026-09-02  
> GPU：NVIDIA H200，SM 1500 MHz，memory 3201 MHz  
> Timing：CUPTI CUDA kernel activity；CUDA event 不作为权威计时

## 1. 结论

本轮将当前 TileOps concrete census 中所有“结构、Work 与 TileSight assembly 已完成，只差 cost”的请求
全部闭合。四层 observation 按 kernel class 依次覆盖后：

| 项目 | 数量 |
|---|---:|
| 静态发现 kernel class | 226 |
| 有官方 concrete fixture | 191 |
| 进入 adapter | 172 |
| 完整产出 latency | 137 |
| readiness partial | 35 |
| builder unavailable | 19 |
| 当前官方 fixture 未覆盖 | 35 |
| `DAG_COST_CALIBRATION_MISSING` | 0 |

这意味着当前剩余 kernel 不再被 workload calibration 阻断；它们停在更早的 entry、semantic、Work、
topology 或 scope 边界。

## 2. 补齐的 calibration

### 2.1 Pointwise / SFU

所有 benchmark 使用 `64×128` logical domain、128 semantic threads、132 CTA 和 20 次 CUPTI capture。
chain sweep 拟合得到：

| operation | dependent slope | R² |
|---|---:|---:|
| exp | 548.720 ns | 0.999999 |
| log | 1287.179 ns | 0.999997 |
| log2 | 1389.155 ns | 0.999995 |
| sqrt | 2972.471 ns | 1.000000 |
| rsqrt | 374.100 ns | 1.000000 |
| sin | 7590.182 ns | 1.000000 |
| cos | 7661.613 ns | 0.999999 |

pack 保存 lane-operation coefficient，而不是把目标 kernel latency 回填进表。float32 是实测 dtype；
bool、bf16、fp16、int8/int32/uint8 的复用继续显式标记为 migration assumption。

### 2.2 Reduction

补测当前 census 缺失的精确 `(semantic_threads, axis_extent)` 组合：

| kind | threads | domain | dependent slope | R² |
|---|---:|---:|---:|---:|
| sum | 32 | 64×32 | 171.331 ns | 0.999999 |
| sum | 128 | 64×64 | 37.714 ns | 0.999944 |
| sum | 128 | 32×256 | 793.727 ns | 0.999996 |
| sum | 128 | 2×4096 | 314.563 ns | 0.996785 |
| sum | 128 | 1×8192 | 95.342 ns | 0.998435 |
| sum | 256 | 16×256 | 304.162 ns | 0.999907 |
| max | 128 | 64×64 | 41.573 ns | 0.999835 |
| max | 128 | 8×512 | 858.479 ns | 0.999970 |
| max | 256 | 16×256 | 347.749 ns | 0.999544 |

runtime lookup 已从单一 extent 扩展为 `(semantic_threads, axis_extent)`；旧 bare-extent key 仅在 reference
threads 相同时兼容，避免把不同线程组织静默视为同一 workload。

### 2.3 Shared → fragment transfer

最初的同地址 shared-load sweep 得到不可信的 185.3 TB/s，存在 invariant load 被编译器提出循环的风险，
因此没有进入 pack。正式 benchmark 使用四个 shared tile 的 ring address，使生成 CUDA 保留
`(stream_index & 3) * 8192` 的迭代相关地址：

```text
raw slope                 190.831 ns
pointwise-corrected slope 167.501 ns
effective bandwidth       25.8229 TB/s
R²                        0.999982
```

### 2.4 Tensor operand orientation

最后两个 `cost_incomplete` request 实际来自同一 phase：FP16→FP32 contraction，
`transpose_A=True, transpose_B=False, clear_accum=False`。专门的 `128×128×32` shared/shared WGMMA
dependency-chain sweep 得到：

```text
dependent slope  206.082489 ns
fit range        8..256 macro iterations
R²               0.999999143
```

generated CUDA 已审计为独立的 `wgmma_ss` layout；该结果与原 orientation 的 206.592 ns 接近，但 pack
仍绑定本次实测 payload，而不是因为数值接近就复用旧 entry。

## 3. Pack 与证据

```text
pack       calibration_packs/h200-sm90a-1500mhz-work-v1
digest     60c104a0f6ec0fd4dda28c13d41c484f3ffdfdb87f38ba61598e1ec899c2d8ef
artifacts  artifacts/h200-work-calibration-20260901
summary    docs/manifests/tileops-calibration-closure-summary.json
```

pack 内每个 source payload 均由 digest 绑定；manifest parameter projection 会在加载时重新验证。原始
Nsight report 留在实验机，仓库只保存拟合 profile、最终 generated CUDA 和 GPU clock state。

机器可读闭环汇总绑定四层 observation：191-class full capture、多-periodic override、56-class
calibration replay，以及最后一个 tensor-orientation replay。后层只按 kernel-class identity 覆盖前层，
不会把局部重放误解为新的全仓扫描。

## 4. Gate

- calibration pack digest/projection load：通过；
- global→fragment calibration contract gate：通过；
- calibration-only H200 replay：56/56 official pytest 通过；
- 最后一个 orientation replay：1/1 official pytest 通过，full-native 与 periodic request 均 complete；
- merged census：137 complete，35 readiness partial，calibration-missing diagnostic 为 0；
- focused cost/composition tests 与全量 Python suite：见本提交最终测试记录。
