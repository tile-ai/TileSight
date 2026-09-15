# 五个显式 TileOps kernel 的 NCU 与联合分析验证

日期：2026-09-15。此记录验证显式测例能否使用既有 NCU runtime、独立报告和联合模型；不是全仓 CUPTI 扫描或精度验收。产品模型、runtime 和上游 kernel 源码均未修改。

## 范围与条件

- adapter 固定 `cc8c691`，TileOps 源码快照 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`，官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
- 与 [五例源层验证](tileops-explicit-cases-20260915-cn.md) 使用同一 `tools/tileops_cases/cases.yaml`。Op 仅组织测例，不执行 forward。
- 183 H200，132 SM，GPU UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`。每例开始前检查设备空闲及核心/显存频率 1500/3201 MHz；NCU 的实际平均频率另存，不重定标官方成本。
- NCU 2026.1.1，`profile_from_start=off`，`application` replay，`cache_control=none`、`clock_control=none`、5 次 warmup。每次 driver 的采集区间仅调用一个目标 kernel 一次；重放不是独立 CUPTI 样本。
- 使用原清单的确定性 CPU 随机/固定值生成方法，输入保留在 GPU 并供 warmup 与目标调用使用。JIT 自动分配输出；实际输入、输出及动态参数逐项核对。没有做数值正确性验证。
- 模型准备隐藏 GPU，继续只读 Python/高层 IR。编译和实际设备元数据读取仅在独立 runtime driver 中进行。

## 接入方式

本次采用仓库外实验包装 `entry.py / experiment.py / batch.py`，不是已集成的 `tools.tileops_cases.run ncu` 子命令：

1. 文件入口返回原 `build_source(case)` 的 PrimFunc，沿用清单的显式输入值。
2. 使用正式 `prepare_manifest` 和文件级模型入口；五例纯模型 latency 与先前原始 PrimFunc 入口精确相等，TIR SHA 一致。
3. runtime 使用原 `jit.compile`，保留 pass_configs、compile_flags、out_idx，显式设置 sm_90a，另记有效编译后 target/backend；编译后再次核对高层 TIR SHA。
4. 从实际编译模块取得唯一目标 symbol，不猜名称或后缀。driver 独立生成 manifest/receipt，核对真实输入与输出 ABI。
5. 使用原 `capture → build_report/export_report → run_joint → 联合报告`。未修改产品接口、未减少注册指标、未新增成本公式。

## 数值结果

单位 µs，误差为 `(模型 / NCU - 1) × 100%`。联合预测不保证比纯模型更接近实测。

| 测例 | 纯模型 | 联合模型 | NCU | 纯模型误差 | 联合误差 |
|---|---:|---:|---:|---:|---:|
| WS GEMM，8192³ FP16，4 stages | 2191.467054 | 2315.200733 | 1601.984 | +36.80% | +44.52% |
| WS GQA，S8192/H16/KV4/D128 FP16 | 817.974222 | 821.239843 | 915.104 | -10.61% | -10.26% |
| Sum，8192×8192 FP16 | 36.049200 | 37.051644 | 33.984 | +6.08% | +9.03% |
| GELU，67108864 BF16 | 71.231390 | 71.236825 | 83.808 | -15.01% | -15.00% |
| GroupNorm，M8192/D256 FP16 | 4.510000 | 1.484715 | 9.120 | -50.55% | -83.72% |

NCU 时长不覆盖到旧 CUPTI 字段。采集配置和输入与历史其他 GEMM/GQA 不同，不能直接解释为同一测例性能变化。报告未提供独立官方定标环境参考，因此 `accuracy_assessment=not_assessed`；上述是本次条件下的数值比较，不是精度验收。

## 已核对的反馈和边界

前四个完成联合分析的测例（GELU、Sum、GroupNorm、GEMM）均实际采用执行容量和四组流量：DDR read/write、L2 read/write。独立审阅核对每组 NCU 值、sector×32 字节转换、分配总量、每次需求×发生次数严格守恒，native 使用的 memory digest 与解释对象一致。有效容量分别为 12、8、16、1 CTA/SM。

GQA 随后也完成联合分析，`applied_execution=true`、`applied_memory=true`，观测寄存器/SMEM 容量上限为 1 CTA/SM。五例 wrapper baseline 与原先纯模型精确相同，五个 probe/采集/联合 worker 均返回 0；批次状态 `finished_attempts`，未重试采集。GQA 单例 probe 之后的 NCU 与联合处理进程共耗时约 875 秒，不是 GPU kernel latency。

独立报告中的命中率、利用率、stall、local/spill 等不等于全部可回灌。已选择直接 L2/read 流量后，不再叠加命中计数派生流量；Phase 并没有获得所谓实测起止或实测时长。

所有五例 NCU 导入均为 `partial`，注册指标中只有 `sfu_utilization_pct` 不受当前设备/NCU 发布支持；不填零。此导入状态不表示所有返回数值都已经过物理合理性验证，见下一节 GQA 异常。

## 本轮发现的问题（只记录，不修改模型）

### GroupNorm 联合预测进一步偏低

独立核查没有发现实验脚本的单位或重复次数错误。NCU DDR read=256 B、write=67840 B；L2 read=134752 sectors=4312064 B，write=196725 sectors=6295200 B。read 有四个成员、write 一个，每成员发生 8192 次，总量守恒。源层与观测容量均为 16 CTA/SM。

98.97% L2 命中率本身只报告，没有再次乘入成本；真正采用的是上述分层流量。4.51→1.484715 µs 的变化是现有模型消费这些输入后的结果。尚未确定为什么它与 9.12 µs 的 NCU 时长差距较大，不能仅凭高命中率认定全部根因，也不以修正系数对齐。

### GQA 的原始 L2 命中率超出正常范围

原始 NCU 返回 `l2_hit_pct=102.45%`。不能将其当成有效概率，不能裁剪到 100% 后冒充观测。当前 importer 将其记为 supported，说明字段被采到，不代表数值合理；报告缺少此类比例的范围标记是待处理问题。

此项比率属于 report-only，不作为独立成本 owner 回灌。原值、NCU 文件和 CSV 均保留。异常来源与对其他多遍计数的影响仍需独立研究，本轮不推定为 kernel 错误或 adapter 工作量错误。

## 证据位置

- 远端：`/home/ang.gao/explicit-cases-ncu-20260915-ymzlZjH7/`。
- 每例包括 `entry.json`、`manifest.json`、`baseline.json`、`baseline-check.json`、`runtime.json`、`compile-options.json`、`receipt.json`、原始 NCU report/CSV、独立报告、联合结果及报告、进程记录。
- 仓库外实验脚本：`C:/Users/AG/新建文件夹/tileops-five-ncu-experiment-20260915/`。
- 完整本地备份：`C:/Users/AG/新建文件夹/explicit-cases-ncu-results-20260915/`。内含各例独立及联合 HTML/JSON/CSV，与原始 NCU 文件。
- 完整压缩包 SHA-256：`5cb8e943225e1934a65c102c1bbee413d72106cbd3f8306f8358c0e197004282`。

远端批次和五个 worker 均正常完成后，本地 SSH 连接仍未返回；确认远端无 batch/NCU 进程、最终状态及备份完整后，仅终止了本次本地 SSH 客户端。该连接退出不作为采集失败，也不伪造为传输进程自然返回 0；采集结果以保存的逐 worker 返回码及最终状态为准。
