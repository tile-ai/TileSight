# TileOps 扫描工具桥接整理：独立审阅

结论：PASS（2026-09-09）。这是工具桥接验收，不是全仓覆盖或预测精度验收。

审阅 session：`review_tools_bridge`，独立读取代码并运行合同测试，未修改实现。

## 范围

8 个扫描工具从 `experiments/drivers/` 移至 `tools/`。
模型 worker 复用 `tileops_scan_pytest_plugin` 的 Op 构建记录与 `Kernel.__call__` 捕获，
只注入当前 `profile_source_primfunc` 回调；CUPTI worker 配置已有
`tileops_cupti_pytest_plugin.SourceCaptureContract`，不再自己安装 Kernel/JIT 拦截器或重复实现重放循环。

## 首轮审阅及修正

1. provider 的 PrimFunc 与模型一致，不足以证明实际执行的 JIT 与模型一致。
   修正：实际 JIT PrimFunc SHA-256 必须直接匹配模型 contract；不匹配即拒绝。
   source 模式不读取 generated CUDA、PTX 或 binary。
2. 监控物理 GPU 1 不足以证明子进程也在该卡执行。
   修正：子进程显式绑定监控 GPU UUID；保存实际执行 UUID，并把一致性纳入有效测量条件。

复审结果：上述阻断均解决；绝对路径和子进程 PYTHONPATH 修正没有引入新阻断。
独立审阅者运行 `test_large_tileops_bridge.py` 与 `test_tileops_cupti_validation.py`：48 passed。

## H200 两点桥接验证

同一张 H200：`GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，SM / memory 1500 / 3201 MHz。
fresh compile；每个测例仅 1 session、20 次 CUPTI Activity，供接口验证。

| 测例 | 模型 µs | CUPTI 中位数 µs | 单 session 误差 |
| --- | ---: | ---: | ---: |
| ReLU，2^26 元素，FP16 | 75.163833 | 65.679000 | +14.4412% |
| GEMM，8192×8192×8192，FP16 | 2417.244441 | 2416.078500 | +0.0483% |

两点均通过：模型 PrimFunc 与实际 JIT 一致、GPU UUID 一致、锁频检查、单 kernel 活动数检查、
官方测试数值断言。没有针对这些误差修改模型。ReLU 的结果仍须按完整三 session 扫描口径报告，
不能把本表当作最终精度结论。

原始证据目录（183）：

- `/home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/bridge-check-model`
- `/home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/bridge-check-cupti`

本地归档：[两点原始证据](../manifests/tileops-tools-bridge-check-20260909.tar.gz)，
SHA-256：`cda743e557a56b3ee0786424c9d2dabb90f8ec337715afa464b65ac9ed6cf0b2`。

## 后续

允许继续全仓测例构造与扫描。必须逐 kernel 保留未覆盖情况，补齐测试生成器、种子与输入参数记录，
以三 session 稳定结果统计误差；不得把这两个通过点或上一批 84 个候选测例当成全仓完成。

## 设备中断后的续跑增量审阅

独立 session `review_tools_bridge` 再次审阅并给出 PASS。
审阅者直接从原始归档的 399 条记录核对续跑清单：11 case、32 session，
29 个尚未执行，3 个对应明确排除的 Log/2、Log/3、Neg/1，没有重放其他测量。

本次工具变更只包括：

- `run_large_tileops_cupti.py` 的显式 `--session-plan` 选择；默认运行范围不变，输出必须是新目录。
- 汇总器以 run/case/session 唯一匹配事后排除，原样本和原 valid 标记保持不变；
  仅排除后恰有 session 1/2/3 三条有效记录才计算正式误差。

独立 CPU 验证：`tests/test_large_tileops_bridge.py` 和 `tests/test_tileops_cupti_validation.py`，
共 **62 passed**；本地执行同样通过。没有改模型、编译产物读取边界、warmup、输入副本或数值容差。
审阅提出的文档同步项（旧汇总器尚不支持排除的陈述）已更新。
“无法证明独占不等于已证明受到性能干扰”的限定继续保留。

另外执行了一次不重跑模型的离线汇总：原 Log 只剩一条有效 session，Neg 为零，均不再给出正式误差。
完整中断快照有 96 个有效测量 case，其中 93 个可与模型比较、75 个超过 10%；
这是续跑前的状态，不是全仓最终结果。
