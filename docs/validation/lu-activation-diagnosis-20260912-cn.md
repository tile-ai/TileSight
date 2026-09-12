# ReLU、PReLU 等激活函数误差排查

本轮只做诊断、NCU 采集和记录，没有修改解析器、模型、TileOps kernel 或正式路由。

## 1. 范围与结论

核对 ReLU、PReLU、GELU、SiLU、ELU、SELU 和 LeakyReLU。当前 101 全仓记录中，这些函数的大幅稳定误差集中在两类：

- ReLU direct：模型明显低估。相同 FP16 数据使用 explicit_parallel 则接近实测；NCU 确认 direct 的实际显存吞吐远低于模型采用的带宽。这与 bool direct 的现象一致，不是 bool 独有问题。
- PReLU：模型明显高估。已经复现到缓存接口输入：重复访问同一个通道权重，被转换成每个 CTA 各有一块独立的大数组，丢失了地址相等关系。

其他列示测例目前未见同等级问题。不能由这些有限测例推断所有 dtype、布局和大小都正确。

## 2. 原有模型与 CUPTI 对比

元素总数均为 67,108,864。PReLU 原输入形状 `(1,64,1048576)`，权重 `(64,)`；其余为一维。时间单位 µs；误差为 `(预测 / CUPTI - 1) × 100%`。以下均是原扫描的稳定记录，不是本次 NCU 的计时。

| 函数 / 配置 | dtype | 模型 | 101 CUPTI | 误差 | case ID |
|---|---|---:|---:|---:|---|
| ReLU / direct | FP16 | 71.017 | 206.835 | −65.7% | a5bcbd189081e616 |
| ReLU / explicit_parallel | FP16 | 71.088 | 74.433 | −4.5% | 91a8d7e4febc4f37 |
| PReLU / 256 threads、4 elements/thread | FP32 | 213.276 | 132.178 | +61.4% | 71852e7cff101197 |
| GELU / register_copy | FP16 | 71.231 | 75.634 | −5.8% | d4aef8c27cbbbee8 |
| SiLU / register_copy | FP16 | 71.125 | 71.809 | −1.0% | 59d5a1b0a97b70e2 |
| ELU / register_copy | FP16 | 71.305 | 74.898 | −4.8% | 327507486088d7c4 |
| SELU / register_copy | FP16 | 71.125 | 73.105 | −2.7% | 80fa202882623117 |
| LeakyReLU / register_copy | BF16 | 71.253 | 68.129 | +4.6% | ce99a2ad1d91fa17 |

PReLU FP16/BF16 也分别观察到 +56.5%/+57.0%，但原三次观察未满足稳定条件，不将其作为严格误差结论。FP32 的稳定记录足以确认需要排查。配置、原 test ID、参数覆盖及其他 dtype 均保存在原 ledger，不能只按函数名字合并测例。

## 3. ReLU direct：实际执行无法达到所用带宽

同样是 FP16 ReLU、同样 67,108,864 个元素：

- direct：262,144 CTA × 256 threads，每 CTA 256 元素。配置字典中的 `num_per_thread=8` 不由 direct builder 消费，不能再乘一次。
- explicit_parallel：65,536 CTA × 128 threads，每 CTA 1024 元素，每线程处理 8 元素。
- 两者逻辑流量都是输入 128 MiB + 输出 128 MiB；模型都接近用 256 MiB 除以官方有效 DDR 带宽 3.78 TB/s。

101 NCU 实际采集如下。带宽统一换算为 TB/s；指令数是 `smsp__inst_executed.sum` 的动态 warp 指令数，不是源码表达式数量。

| NCU 指标 | bool BitwiseNot direct | uint8 BitwiseNot register_copy | FP16 ReLU direct | FP16 ReLU explicit_parallel |
|---|---:|---:|---:|---:|
| 本次 NCU duration，µs | 177.024 | 34.496 | 184.928 | 73.760 |
| DRAM 吞吐，TB/s | 0.779 | 3.847 | 1.472 | 3.674 |
| DRAM 峰值吞吐百分比 | 16.60% | 82.51% | 31.39% | 78.46% |
| registers/thread | 16 | 16 | 16 | 24 |
| 驻留上限，CTA/SM（本次资源限制最小值） | 8 | 16 | 8 | 16 |
| achieved occupancy | 68.50% | 77.92% | 72.67% | 86.36% |
| 动态 warp 指令数 | 35,651,584 | 2,621,440 | 29,360,128 | 11,534,336 |

这些证据支持：direct 的每 CTA 工作较少，实际执行组织及访存等待不能达到相同的带宽；目前的按字节服务成本未体现该差距。**尚不能仅凭这一组计数器，把差距全部归因于 CTA 启动开销、某种访存指令或编译器错误。** 指令总数更大也不等于指令发射单元已经饱和。

NCU 的寄存器和驻留上限没有指出意外寄存器限制；不能以修改 occupancy 或添加 bool/ReLU 专用系数来“修正”结果。连续标量访问也可能合并，不把 direct 等同于非合并访存。

### bool lowering 的边界

TileOps 的策略代码明确因向量 bool lowering 限制选择 direct。TileLang 的 [PR #3117](https://github.com/tile-ai/tilelang/pull/3117) 修复向量 bool 逻辑非生成失败；这是编译可用性证据，不是本次标量 bool 比较慢的直接证明。当前四个 NCU 对照均编译成功、正确性测试通过。FP16 direct ReLU 同样慢，说明不能只诊断为“bool 运算本身慢”。

## 4. PReLU：缓存接口丢失权重广播关系

使用原 TileOps builder 的 `get_tir(threads_arg=256, npt_arg=4)` 重建，TIR SHA256 与原全仓测例完全一致：

`4c3b2ba6dbf4b3c0f10f418431440161c26ecbd7f1b1d53c30eeeb51d85164ed`

关键 IR 为：

```python
idx = bx * 1024 + i * 4 + j  # 0 <= i < 256, 0 <= j < 4
ch = idx // 1048576 % 64
w = weight[ch]
y_reg[i * 4 + j] = val if val > 0 else w * val
```

在本例范围内可以证明：`ch = bx // 1024`。一个 CTA 的 1024 个元素都读同一个 float32；连续 1024 个 CTA 也读同一个权重。完整权重只有 64 × 4 = 256 字节。这不代表真实 DRAM 事务精确等于 256 字节，但足以否定将它视为逐元素不复用的大数组。

原模型实际输出：

| 项目 | x | weight | y |
|---|---:|---:|---:|
| cache request count | 65,536 | 65,536 | 65,536 |
| payload / request | 4096 B | 4096 B | 4096 B |
| DDR miss rate | 1.0 | 1.0 | 1.0 |
| 每 CTA DDR service | 143.035 ns | 143.035 ns | 143.035 ns |

权重和输入被给了完全相同的访存成本。模型汇总 DDR 读 512 MiB、写 256 MiB；其中权重读取占了额外 256 MiB。

进一步检查真正提交给官方 cache 模型的 key：

| CTA bx | 真实权重下标 | 传入 cache 的 weight key |
|---:|---:|---|
| 0 | 0 | `(0,)` |
| 1 | 0 | `(1,)` |
| 1023 | 0 | `(1023,)` |
| 1024 | 1 | `(1024,)` |

问题位置是 `model/lowering/cache_projection.py` 的通用投影：提取“依赖哪些 block 轴”后使用 `Projection(kept_axes)`，没有保留轴到实际地址的整数除法关系；同时把 Work 中重复读取的逻辑字节数直接用作 `tile_shape`、`payload_bytes` 和 `allocation_bytes`。

因此不是整个 cache 模块未调用，也不是抽样预算问题：本次 `cache_status=approximate`，`sample_budget=None`，官方模型已经被调用，但其收到的区域大小与复用键不符合真实地址。也不是本例进入了 `source_no_reuse_standalone` 分支；实际 transport 为 `coalesced_ldst`，disposition 为 `cache_modeled`。

### 后续修改方向（尚未实施）

1. 保留逻辑读写次数，但另外表示访问覆盖的地址区域及其大小；不能把重复读取次数直接当作独立缓存占用。
2. cache key 使用经证明的地址映射，而不止判断是否依赖 block 轴。本例需要表达 `bx // 1024`，不是删除 bx 依赖，也不是按 PReLU 名称特判。
3. 将这种事实传给 TileSight 的区域、事务和复用接口，由其继续估算层级流量；不要直接指定命中率为 100%。
4. 修改需回归普通逐元素访问、通道广播、跨通道边界及现有 GEMM/BMM/Attention 访问映射。先形成设计并审阅，不在排查时直接修补。

本轮没有生成“修复后预测值”，也没有声称上述修复足以解释全部误差。

## 5. 复现条件与证据

- 设备：101，GPU 2，H200 NVL，UUID `GPU-22a6a96e-63d9-b348-e2db-ff3e4813a989`，132 SM；未锁频。原模型使用官方 H200_SXM microbench 表。
- 原模型 adapter：`df0127a4967c0dcee148aed11a03b39f267cac39`。
- TileOps：`7435f7411ec797075a9f08c3b6d08f41feb01071`。
- TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
- Python 3.12.12，TileLang 0.1.12，PyTorch 2.9.1+cu128，CUDA 12.8；NCU 2025.3.0.0。
- NCU：禁用 TileLang 缓存，沿用冻结测试和参数，5 次 warmup，20 次隔离输入的捕获调用，NCU 只选择捕获区间内第一个 kernel。采集 LaunchStats、Occupancy、SpeedOfLight、MemoryWorkloadAnalysis、SchedulerStats、WarpStateStats、InstructionStats。
- `--clock-control none --cache-control none`，NCU 有多遍 replay。其 duration 与原 CUPTI 条件不同，不能替换上表 CUPTI 时间；NCU 明确警告缓存/频率未受控。
- 四项 pytest 的 setup/call/teardown 均 passed，退出码 0；每份 NCU raw CSV 只有一条 kernel 数据记录。原 capture plugin 的 JSON `measurement.timing_source` 仍带 Nsight Systems/CUPTI 字样，**本次收集器以 manifest 和 `.ncu-rep` 为准，是 NCU，不是新增 CUPTI 结果**。

原对比表：`reports/tileops-three-way-20260912/released/ledger.csv`。

原始证据保存在仓库外 `../tilesight-scan-101-20260911/bitwise-diagnosis/`：

- `ncu-bitwise-lu-20260912/`：四份 `.ncu-rep`、raw CSV、日志、测试元数据与执行 manifest。
- `71852e7cff101197.{json,profile.json,tir.txt}`：冻结 PReLU 测例与模型输出。
- `prelu-memory-evidence.json`：原接口复算得到的每访问成本与实际 cache keys。
- `inspect_prelu_memory.py`、`run_ncu.py`：诊断脚本，不属于产品路径。

远端同一证据根目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/`。没有覆盖原全仓计时或模型记录。
