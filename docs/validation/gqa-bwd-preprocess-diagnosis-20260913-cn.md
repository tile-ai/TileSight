# GQA/MHA backward 预处理：源层工作量与实际执行对照

本轮只诊断，没有修改 kernel、adapter、TileSight 或定标。对象是 `FlashAttnBwdPreprocessKernel`，不是完整的 `GQABwdWgmmaPipelinedKernel`，也不是整个 backward Op 的总时间。

## 1. 测例与结果

冻结 case：`c8c930cd6f26e8bc`，来自 `tests/ops/attention/test_mha.py::test_mha_bwd[full-bwd-fp16-large]`。源文件为 `src/tileops/kernels/attention/gqa_bwd.py`，实现被 GQA/MHA 复用。

- B=16、S=8192、H=16、D=128，o/do 为 FP16，delta 为 FP32。
- 输入布局 `[B,S,H,D]`，输出 `[B,H,S]`；本例 causal=false，预处理本身不消费 causal。
- 固定 `blk=256`，128 threads；grid=(16,32,16)，共8192 CTA。
- 当前代码重建 TIR 摘要 `ee4b57c91ef943126123879d5d3306c760d9ea823377eb512c40840ff6bb9f9c`，与原扫描一致。

| 数据 | 时间 µs | 说明 |
|---|---:|---|
| 当前正式模型重算 | 578.969600 | 与原预测不变 |
| 原101 CUPTI | 1028.686500 | 三次稳定观察，未锁频 |
| 本轮101 NCU | 1029.792000 | 一个选定 launch，多遍计数器采集 |
| 诊断覆盖为2 CTA/SM | 579.746242 | 仅诊断进程改上下文，未修改正式策略 |

正式模型相对原 CUPTI 低估43.72%。不能将 NCU 结果当作一次新的 CUPTI 测量。

## 2. 抽出的六个 phase

源码计算 `delta = rowsum(o * do)`，其中乘法在 FP16、累加和归约在 FP32。没有矩阵乘、TMA 或显式 warp specialization。

```text
clear(acc)
→ copy(o → o_frag)
→ copy(do → do_frag)
→ acc += cast_fp32(o_frag * do_frag)
→ reduce_sum(acc, axis=1 → delta_frag)
→ copy(delta_frag → delta)
```

当前图有6 phase、7 dependency、1 carry、0 periodic region；`ceildiv(D,256)=1`，中间有限循环仅一次。carry 保留累加关系，不意味着此处存在实际稳态流水。

| phase | 当前每 CTA 工作/服务 | 当前 completion |
|---|---|---:|
| clear | 本地 fill，无独立成本 | 0 |
| o load | 256×256 FP16；DDR 131072 B | 4.577117 µs |
| do load | 同上 | 4.577117 µs |
| multiply/accumulate | 65536 FP16 mul、FP32 cast、FP32 add | 0.583103 µs |
| reduction | 256行、每行256列，65280次归约加法 | 0.193540 µs |
| store | 256个 FP32；DDR 1024 B | 0.035759 µs |

有限区域按源顺序组合，单 CTA 时间9.966636 µs；最终使用官方多 CTA resource_bound，DDR service 主导。不能只因六段都在，就声称每项成本均正确；下面分别列出已确认的缺口。

## 3. 我们的源层输入流量多算了 padding

源码固定申请 `o_frag/do_frag/acc[256,256]`，但全局 tensor 的最后一维 D=128。两次 copy 请求最后一维 `[0,256)`，只有 `[0,128)` 位于输入范围内，其余由 copy 的边界处理补零。

每 CTA：

- 每份输入真正有数据的区域：256×128×2=65536 B。
- 当前按请求 tile 的256×256×2=131072 B作为全局流量。
- 两份输入整个 grid 实际有效 payload 合计1 GiB；当前 Work/cache payload 记为2 GiB。输出仍为8 MiB。

当前官方 cache 已调用，返回 approximate、DDR miss rate=1。其输入的 `payload_read_bytes=2147483648`、`payload_write_bytes=8388608`，不是 cache 未接线。

位置：`model/lowering/work.py::_access_footprint` 优先使用 `access.region_shape` 计算大小；`model/lowering/cache_projection.py` 的普通访问投影消费相同的 phase access Work/region 大小，没有在这里把全局有效域与请求 tile 分开。输入 buffer shape、索引及 region extent 已在语义树里，修正应基于通用 copy 边界，不按 attention 名称特判。

这属于 adapter 可从 Python/TIR 处理的流量解释问题。但它会**抬高**预测，不是当前低估的原因；只修此项会进一步降低预测，不能作为缩小误差的快捷补丁。fragment 的完整逻辑计算域、global 的有效 payload 和 cache transaction 不能混为一谈，也不能将所有 phase 的工作量直接减半。

## 4. NCU 确认高寄存器压力和 spill

| 指标 | 模型上下文 | 本次 NCU |
|---|---:|---:|
| block threads | 128 | 128 |
| CTA/SM 上限 | 16（源层线程/shared容量上界） | 2（寄存器限制） |
| registers/thread | 未作为输入 | 255 |
| shared dynamic/static | 无声明 shared | 0 / 0 B |
| driver shared | 源层预留容量项 | 1024 B/CTA |
| 实际 warp occupancy | 不测量 | 12.009% |
| 寄存器 spill 相关指令次数 | 不建模 | 16,187,392 |
| DRAM 吞吐 | 名义有效容量3.78 TB/s | 1.666691 TB/s |

NCU resource limit：threads/warps允许16 CTA/SM，registers只允许2。12.009%的实际 warp occupancy 与两CTA共8warps、硬件64warps的12.5%容量量级一致；这不是 source threads 解析错误，而是忽略最终寄存器分配的上界与实际驻留不同。

已有 source 视图中的 warp级执行计数：

- LDL 及其变体：9,109,504。
- STL 及其变体：7,077,888。
- 合计16,187,392，与 NCU spill 汇总一致。
- SHFL.BFLY：10,485,760，属于归约实现中的跨 lane 数据交换。
- 未发现 BAR.SYNC、LDS/STS、TMA；本例不能归因于新增全 CTA barrier 或共享内存流水。

这些是指令执行次数，不是字节数；尤其不能按 warp数×32 推断所有 predicated 指令的有效线程数，也不能将 local-memory spill 指令全部当作DDR miss。

源码 `acc[256,256]` 本身很大：若朴素平均分到128线程，光 accumulator 就是512个FP32值/线程。这是压力风险提示，不是精确寄存器估计；是否同时存活及如何复用仍取决于 lowering。实际255寄存器加spill则由NCU证实。

## 5. 只改驻留数不能解释误差

仅在诊断脚本覆盖 source residency 为2，其他 Work、Phase Timing和cache参数不变，完整预测从578.969600变为579.746242 µs，几乎不变。

原因：当前多 CTA resource_bound 仍按原有DDR service组合。减少并发槽位、增加wave数量，并不会自动给phase增加spill流量、访存等待或寄存器重载开销。当前per-CTA Timing仍沿用名义per-SM能力。

因此不能把修复方案写成“把16 CTA改成2就能算准”，也不能把这一手工覆盖迁入正式模型。本轮没有精确分摊spill、指令执行及访存等待各自贡献的微秒数，不声称已量化解释全部误差。

## 6. 责任边界和后续方向（未实施）

后续更新（2026-09-14）：以下第1项已完成通用修正和独立审阅，输入有效读量由2 GiB修正为1 GiB，预测变为290.611200 µs；第2–4项未扩展。见[实施验证](typed-copy-valid-region-20260914-cn.md)。本报告前面的数值保留为修正前诊断依据。

1. 源层 copy 的有效输入范围与padding流量，是我们可系统修正的问题。先设计统一有效域/请求域合同，再独立审阅，不修改原始 tile 形状来凑时间。
2. 大 fragment 导致的最终寄存器分配与spill，是实际实现开销；目前约定的source-only模型不消费此类编译产物。不能自动称为TileLang正确性bug，也不应为这个case添加手工spill系数或新寄存器模型。
3. 归约的 shuffle 成本是否由官方吞吐近似充分覆盖，可保留为能力边界；本轮不新增细粒度成本。
4. 尚未排查完整GQA backward主kernel，本报告结论只适用于这个共用预处理kernel。

## 7. 复现与证据

- 模型代码：已推送4938151对应的101 `unused-work-YeIJIlqx/src`，正式路径无修改。
- TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`；TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；TileLang0.1.12；PyTorch2.9.1+cu128。
- 101，H200 NVL，GPU UUID `GPU-22a6a96e-63d9-b348-e2db-ff3e4813a989`，未锁频，CUDA12.8，NCU2025.3。
- 原测试通过捕获worker隔离目标kernel，kernel名为 `flash_bwd_prep_kernel`；NCU选择一个launch，18 replay passes，clock-control=none/cache-control=none，TileLang缓存禁用。测试通过。采集期间有设备内存备份到系统内存的警告，采集耗时不是kernel耗时；replay累计备份字节也不是kernel流量。
- 本地仓库外 `../tilesight-scan-101-20260911/gqa-bwd-diagnosis/` 保存原TIR/profile、当前重算 `gqa-bwd-diagnosis-20260913-r1/`、驻留敏感性 `gqa-bwd-diagnosis-2cta-20260913/`、NCU原报告/CSV/source/日志/metadata以及诊断脚本。
- 远端证据根目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/`。当前诊断仅使用 `_flashattn_bwd_preprocess_kernel.__wrapped__.get_tir(...)` 解开明确的lru_cache，TIR摘要严格核对后才继续。

没有重新全仓扫描，没有改官方成本，没有将NCU数据写入正式模型。
