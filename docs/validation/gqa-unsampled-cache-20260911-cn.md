# GQADenseWsKernel：取消缓存抽样的端到端对照

2026-09-11。仅重跑模型，不新增 CUPTI，不修改 kernel、TileSight 或流水规则。沿用实验分支已修改的 `sample_budget=None`。

## 输入与结果

- TileOps `GQADenseWsKernel`，revision `7435f7411ec797075a9f08c3b6d08f41feb01071`。
- B=1、Hq=16、Hkv=4、Sq=Skv=8192、D=64、FP16、非因果、softcap=0、sm_scale=0.125。
- TIR SHA256：`b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`，与上轮模型和历史 CUPTI 测例一致。
- TileSight revision `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；官方 H200 内置成本。
- 仍按用户批准的 WGMMA 简化假设传入 1 CTA/SM，不代表实际寄存器占用已知。

| 指标 | 原抽样预算 512 | 不抽样 |
|---|---:|---:|
| 预测 kernel body | 502.698637 µs | 502.698637 µs |
| 平均每逻辑迭代 II | 964.876142 ns | 964.876142 ns |
| 两逻辑迭代组成的周期 II | 1929.752284 ns | 1929.752284 ns |
| 聚合 L1.5 命中率 | 73.4619% | 74.2454% |
| L1.5 未命中后的条件 L2 命中率 | 33.9970% | 31.2420% |
| 聚合 DDR 未命中率 | 17.5160% | 17.7083% |
| 相对历史 CUPTI 731.6105 µs 的误差 | -31.2888% | -31.2888% |

模型状态 complete。缓存 diagnostic 从 `tile-reuse-distinct-range-sampled-v1` 变成 `tile-reuse-distinct-fenwick-v1`，不再包含 weighted systematic samples 提示，确认正式路径实际使用了不抽样计算。

## 变化落在哪里

只有两个 Phase 的 DDR/L2 service time 变化，它们的 completion 均保持 188.351361 ns；L1.5 service 为 188.351361 ns、SMEM service 为 88.200151 ns，均未变。其 DDR service 分别从约 7.335/7.242 ns 变为 8.940 ns；L2 service 从约 44.503/19.241 ns 变为 29.342 ns。

这些变化没有改变本例最终的 II 或完整时间。因此缓存抽样不能解释目前约 31.3% 的低估；本轮没有进一步归因到其他约束或更改计算吞吐。

## 核对与产物

- 源 TIR、Work、operation cost 均与原记录相同。
- finite instances/edges、periodic nodes/edges，以及同步 actor domains/actions/events/constraints 逐项相同。
- 整体包装中的部分 digest 不同，不以完整 JSON 字节相等作为声明；检查的结构字段和数值如上。
- 使用现有 `tools/check_source_residency_regression.py --references . --cases gqa --output gqa-unsampled.json`，执行 Python builder→TIR→正式 `profile_source_primfunc`。
- 183 工作目录：`/home/ang.gao/wgmma-residency-policy-20260911-90WFaw`；`CUDA_VISIBLE_DEVICES=`，JIT compile 被禁止。
- 原始结果及日志：`artifacts/wgmma-residency-policy-20260911/gqa-unsampled.json`、`gqa-unsampled.log`；原抽样基线为同目录 `formal.json` 中的 gqa 行。
- 历史 CUPTI 为 183 同配置记录，不使用 101 NCU 时间替代，也没有新测量或全仓扫描。
