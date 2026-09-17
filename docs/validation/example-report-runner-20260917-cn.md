# 四个示例的模型、NCU 与联合报告入口

日期：2026-09-17。实现基于 `5d20415`，本轮修改尚未提交。

## 范围

`examples/run.py` 复用四个原示例的参数表，提供 model/runtime/joint/all 模式。`examples/runtime_config.json` 明确目标符号、原装饰器编译选项与采集条件；不修改 kernel、语义解析、成本或报告算法。

采集仍复用 `tools/run_ncu_source_case.py` 和 `tools/capture/validate_ncu_joint.py`，后者仅新增默认关闭的 `--no-joint` 选项，以支持独立采集/报告，不另跑成本模型。输出包括输入与文件摘要、逐步命令、日志、原始观测、独立和联合报告；输出存在或执行失败时停止，不覆盖、不自动重试。

## 本地及远程测试

```text
python -m pytest tests/test_example_report_runner.py tests/test_example_kernel_contracts.py tests/test_runtime_source_driver.py -q
21 passed, 4 skipped
```

Windows Python 3.14 与 183 的 Python 3.12 均得到上述结果。4 个 skip 是未开启的真实模型 opt-in 测试；下述现场运行另外通过正式示例入口执行，不把 skip 算作通过。

检查包括：四例参数复用、编译选项与源码装饰器一致、模型模式不查 GPU、不启动 runtime、缺设备提前报错、失败停止且留痕、拒绝覆盖、设备占用和频率检查、runtime 模式显式禁用联合重算。CLI 帮助与文档链接检查通过。

## 现场运行条件

- 183 H200，GPU UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，预期 SM/显存时钟 1500/3201 MHz。
- TileLang `0.1.12` 环境；官方 TileSight 固定提交 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`、干净 checkout。
- NCU 2026.1.1；application replay，5 次预热，cache/clock control 均为 none，默认指标集合。
- 本轮设置 `TILELANG_DISABLE_CACHE=1`；NCU 多遍 application replay 可能重复编译。程序不修改锁频、权限或驱动。
- 明确分配所有 buffer，默认零输入；未做数值正确性测试，未采 CUPTI。
- 远程独立目录：`/home/ang.gao/examples-report-20260917-WXYrXs/`。运行 `examples/run.py all --mode all`，顺序为 GEMM、GQA、Sum、GELU。
- 源码为基线归档加本轮文件覆盖；归档不含 `.git`，因此 `run.json.repository_revision` 可为空，基线由本记录指定，实际脚本、kernel 和配置 SHA-256 在 `run.json` 中保存。

## 阶段性结果（不是四例最终验收）

| 示例 | 纯模型 | NCU | 联合分析 |
|---|---|---|---|
| GEMM 8192³、3 stages | complete，2671.755831 µs | 已生成独立报告，2404.832 µs | complete，3106.675842 µs；采用执行容量与访存需求 |
| GQA S8192、D64 | complete，502.698637 µs | 正在采集 | 尚待完成 |
| Sum | 排队 | 排队 | 排队 |
| GELU | 排队 | 排队 | 排队 |

GEMM observation 为 partial：`sfu_utilization_pct` 未由工具/设备提供，其余状态以原始 JSON 为准。纯模型相对 NCU 为 +11.10%，联合为 +29.18%；联合模型更偏离实测，不据此修改模型或输入。比较缺少正式定标环境对照，不能宣称精度验收通过。

完整结果应以运行目录 `reports/results.json` 及各例原始产物为准。本记录还不能声称四例的 NCU 和联合路径全部完成；后续只更新真实结果，不把流程启动当作测试通过。
