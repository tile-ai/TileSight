# TileOps 显式测例套件：实施与验证记录

后续工具固化与 GELU CUPTI 补验见[批次工具验证](tileops-runtime-tools-gate-20260915-cn.md)。本页保留当时五例 source/NCU 的分阶段记录，不表示后续始终未采 CUPTI。

日期：2026-09-15。独立工作分支 `tools/manifest-dispatch-20260915`，adapter 基线 `4c83b3d010fd290e8ab41b594e7eec72539fb827`。未修改主工作区，未 push。

## 已完成

最新设计为 [v0.3 显式测例方案](../design/tileops-manifest-dispatch-tools-20260915-cn.md)，已由独立 session 审阅通过。它替换此前的自动 dispatch 讨论，不要求执行或解释 Op.forward。

1. 固定 TileOps `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。完整 `src/tileops` 加 LICENSE/pyproject 共 317 个文件，原目录、原字节快照，逐文件 hash。
2. `tools/tileops_cases/cases.yaml` 集中记录 5 个显式 case：WS GEMM、WS GQA、Sum simple、GELU regcopy、GroupNorm affine。Op 只组织测例，不声称重现 Op 默认分派。
3. 模型使用原始 factory/JIT 的 get_tir，调用现有正式 `profile_source_primfunc`；不调用 Op/Kernel.forward，不编译 CUDA。GELU 外置 shim 仅注册上游原始函数体。
4. CUPTI 是独立显式命令，比较 source/config/input/TIR 身份后才编译；指定编译 target 与设备身份，保留采集前后频率及实例数。当前未运行该命令。
5. 失败有边界及原始异常；不覆盖旧输出；没有 kernel 的记录不会被写为零 latency。

## 实际验证结果

| 检查 | 结果 | 证明范围 |
|---|---|---|
| `python -m tools.tileops_cases.run check` | 317 文件、5 case 校验通过 | 文件 hash、路径、符号、参数表、输入表 |
| `python -m unittest tests.test_explicit_tileops_cases -q` | 19/19 通过 | CPU 合同，包含模拟 JIT 禁止 compile/__call__、正式入口传参、显式值与 shape 一致、快照换行属性 |
| Ruff `--select F`（仅新增工具和测试） | 通过 | 未使用变量/导入与名称等静态检查 |
| 独立代码审阅 | CPU/静态 CODE PASS，修订后独立重跑 19/19 | 对照真实源码签名，不代表实际导入执行 |
| 真实 Linux get_tir / TileSight 五例 | 5/5 complete | 隐藏 GPU，直接 get_tir → 正式 source DAG 模型，各例输出 kernel-body latency |
| 后续独立 GPU compile / NCU 实验 | 五例采集、独立报告、联合分析均完成 | 见[NCU 记录](tileops-explicit-cases-ncu-20260915-cn.md)，不代表精度通过 |
| CUPTI | 未运行 | 没有恢复全仓 CUPTI |

首轮测试有一个测试拼写错误：将上游 `utils/__init__.py` 写成 `utils.py`。修正的是测试期望路径，未修改快照。独立审阅指出需保护原始换行；实际已存在套件 `.gitattributes` 的 `sources/** -text`，补充 `git check-attr` 测试确认 `text: unset`。另一项建议是让 runtime 编译目标实际采用 case 中 `sm_90a`，已显式设置 JIT target 并在 capture.json 记录。

## 183 上的真实源层验证

2026-09-15 使用提交 `cc8c691` 的独立副本，未修改上游源码或模型实现。环境为现有 Linux Python 3.12.13、TileLang 0.1.12，官方 TileSight 固定为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，使用 `H200_SXM.microbench` 能力表。设置 `CUDA_VISIBLE_DEVICES=''`、`TILELANG_DISABLE_CACHE=1`；没有启动 CUPTI 或 GPU kernel 测试。已有 TileLang 安装会加载开发版动态库，因此这不是“无 CUDA 依赖安装”的验证。

| 显式测例 | 主要参数 | 预测 kernel-body latency | 结果 |
|---|---|---:|---|
| WS GEMM | 8192³，FP16，tile 128×128×64，4 stages | 2191.467054 µs | complete |
| WS GQA | B=1，S=8192，H=16，Hkv=4，D=128，FP16 | 817.974222 µs | complete |
| Sum simple | 8192×8192，FP16，block_m=1，threads=256 | 36.049200 µs | complete |
| GELU regcopy | 67108864 元素，BF16，threads=128，npt=16 | 71.231390 µs | complete |
| GroupNorm affine | M=8192，D=256，FP16，block_m=1，threads=128 | 4.510000 µs | complete |

同一 Linux 环境的 19 项合同测试全部通过。每例保存原始 TIR、profile.json、result.json、worker 日志及命令记录。预测数字来自 `profile.results.kernel_body_latency`，不是 Python 分析进程耗时；例如 GQA 分析进程耗时约 149 秒。GQA 的动态长度由清单中 `input_values` 显式传入。

本次证明五个固定测例的接入成立，不证明全仓覆盖、预测精度或全局最优流水。结果仍含源层驻留和吞吐假设；例如 GEMM 的 `search_complete=false` 不能解释为已穷举最优调度。

独立 session 对本次真实结果只读复审结论：**source gate PASS**。五例 source DAG/native 均 complete，blocking_reasons 为空；result/profile/native 三处 latency 一致且有限为正，TIR SHA 与 identity 一致，317 个源码文件字节校验通过。GQA 的 Q/KV 长度 8192 与输入 shape 对应，值分析解出 grid 64、KV 循环 64 和 consumer 循环 63，无值求解假设。GEMM 与 GQA 的 `search_complete=false` 保留，不声称全局最优。审阅未重复执行模型或 GPU 测试。

- 远端证据：`/home/ang.gao/explicit-cases-source-20260915-3FhOFccZ/results`。
- 本地副本：`C:/Users/AG/新建文件夹/explicit-cases-source-results-20260915/results`。
- 完整结果压缩包 SHA-256：`b4d48600eb7e1bff9ee220697ad63b2a60b8552a28681a01181a745a130147a1`。
- Windows 中转副本保留 checkout 的 CRLF；按 `core.autocrlf=true`、`core.filemode=false` 核对 Git 无差异。源码快照另有 `-text` 及逐文件字节校验，工具实际内容 hash 保存在每例 identity 中。

## 尚待完成

- GPU 空闲且主线同意后，再执行代表性同源 CUPTI 验证。全仓 CUPTI 仍然暂停，不随本工具检查自动恢复。
- 新 case 使用 tensor 内容决定 workload 时，补充相应共享确定性 fixture 和 model input_values 一致性检查；首批只需 shape 来源的动态长度。
- 首批没有用到多 kernel Op 的前置结果，后续以独立输入 fixture 描述每个 kernel，不运行 Op.forward 代替输入说明。

此前生成的 `tileops-manifest-dispatch-syntax-20260915.json` 与只读 inventory 脚本是方案演进中的调查材料，不参与当前 suite 的选择、构建、成功统计或运行门槛。当前成功范围仅是表中具体 case，不将清单外项目计为 adapter 失败。
