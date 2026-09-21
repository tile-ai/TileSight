# 可选 device 执行环境：子项验收记录

日期：2026-09-21。基线 `fe5630959b1709dcad626c25d211b08c81f2b731`；本轮产品未提交、未 push。工作区既有 manifest、R1/R3/R4 和并行 copy 修改均保留。本记录只负责 [optional-device 方案 A](../plans/optional-device-context-plan-20260921-cn.md)，不把其他子项测试或旧四例回归当作本轮正式验收。

## 结论与实现范围

已获[独立限定 CODE PASS](../plans/optional-device-context-code-review-20260921-cn.md)，OC-1～OC-3 全部关闭。最终合并后的四例正式成本模型、全套测试及 wheel 由主会话统一验收；本子项不重复运行。真实 GPU/runtime joint 仍未验收。

- `CapturedKernelIR/v2` 保存完整 source/raw middle/host/device 模块、normalized middle 和可选 device selection。raw middle 先经出现位置检查证明单执行范围，才 normalization；多范围、范围外实质执行和 host 控制不合并为一个 kernel。
- `KernelExecutionSelection/v1` 只拥有采用决定、原因与同次捕获/输入/semantic 身份，不复制 launch/shared 数值。未采用时 `device_execution=None`；旧 middle 成本分支保留，绝不回退原始 `get_tir` 建树。
- 完整模块、source root 与 source PrimFunc、raw middle 与 normalized middle、调用出现位置均重核；最终 host 的循环/条件/提前返回及未知 helper 不冒充唯一一次 launch。固定 ABI 参数拆包、assert、set-device 与 TileLang runtime 的 TMA descriptor 初始化保留。
- 已证矛盾、lowering 失败、损坏与同进程配对错误仍拒绝；仅没有证据或支持能力不足可按既有字段/整个 device 层回退。live snapshot 按对象身份登记，删除 selection/context 不能把正式 prepared 降为旧低层入口。
- prepared payload、scan 和 residency 给出同一选择原因。V4 manifest 仍需已采用的唯一 device 映射；未采用时明确 `RUNTIME_ASSOCIATION_UNPROVED`。joint/工具/examples 保留独立 model 结果并列 `not_eligible`；独立运行时报告保留原观测和 baseline，但不做 joint 预测、数值比较或虚构观测应用。
- 原 runtime 记录不会自动重打 capture v2 身份。纯 JSON codec/read/report 不授予进程内资格。copy 逐操作机制、新增同步、Program/analyze 迁移和寄存器精细建模均不在本子项。

## 定向测试

| Gate | 实际结果 | 原始结果 |
| --- | --- | --- |
| 本地 JSON/API 输入与 manifest 定向 | 80 passed，7 skipped | 过程控制台；无本地 TileLang |
| 本地新 selection/manifest 最小合同 | 30 passed，8 skipped | 过程控制台；真实 lowering 测试本地跳过 |
| 183 真实 CPU optional + 原 device + selection 合同 | **40 passed，0 failed/skipped，12.41s** | `/home/ang.gao/optional-device-20260921-T35Ln9/optional-review-fixes.xml` |
| 本地 runtime 状态、独立报告、examples、原 runtime 与 selection 回归 | **65 passed，0 failed/skipped，3.09s** | `C:/Users/AG/AppData/Local/Temp/optional-runtime-status-final.xml` |

测试集有交叉，不将数字相加。真实 CPU 最小例覆盖 device 额外定义/单 host 调用受循环或条件控制/未知 host call 时仍可完成 middle 模型；重复对象的两个执行位置、多 middle 范围、范围外 Bind=call_extern 明确拒绝；source 与 normalized 组合篡改、已证冲突和未知关系区分；缺关联时 manifest/直接观测应用拒绝。报告测试使用导入 CSV 的合同 fixture，不是真实 NCU 重采。

首轮新增范围外表达式用例曾用了该 TIRX 不存在的 `LetStmt` 构造器，改为真实 `Bind + SeqStmt` 后通过；没有改放行期望。报告 fixture 补齐原输出所需的空 operations 列表，随后整条 `run_joint(not_eligible) → build_report → export_report` 通过。保留了独立 reviewer 的发现和关闭记录。

## 四代表：仅 prepare/adoption，未重新跑成本

原始目录 `/home/ang.gao/optional-device-20260921-T35Ln9/representative-adoption-v2`；四项全部 `adopted / DEVICE_ENVIRONMENT_ADOPTED`，五 IR 产物完整。正常 host 拆包/返回/descriptor 未被新的保守检查误降级。

| 代表 | grid | block | 动态池 bytes | device 所选 shared 总量 bytes |
| --- | --- | --- | ---: | ---: |
| GEMM | 64×64×1 | 256×1×1 | 98304 | 98352 |
| GQA | 64×16×1 | 384×1×1 | 98304 | 98376 |
| Sum | 4096×1×1 | 128×1×1 | 32768 | 32768 |
| GELU | 32768×1×1 | 128×1×1 | 0 | 0 |

这些是实际 compiler 声明/池与独立 barrier 分配，表内不包含既有 1024-byte 模型余量。GEMM/GQA 的总量不能误标为动态池本身。没有新增预测延迟结论，正式四例数值不变仍待主会话验收。prepare 耗时约 4.0/31.8/0.73/1.83s；最初 probe 因 `entry_for` 缺 source-root 参数在任何 lowering 前停止，v2 修正 probe 参数后运行。

## 原 F02 的 14 项：均为 middle 多 launch

[机器可读分类](optional-device-f02-classification-20260921.json)逐项保存范围路径/数量、四个原始 artifact SHA、耗时与文件写入 UTC。分母固定为原失败台账的 F02，不混入另一组 F03：**14/14 都是 `MIDDLE_LAUNCH_SCOPE_UNSUPPORTED`**，其中 11 项有 2 个区域，2 项有 4 个，1 项有 5 个；没有捕获准入成功后待补跑模型的 F02。BS1 decode 也是 raw middle 的两个独立区域，不是仅因两个 device 函数而反推。

每项只做一次正式 CPU lowering，保留完整 source/middle/host/device，normalized 未执行；没有为凑五份补造产物。原始目录 `/home/ang.gao/optional-device-20260921-T35Ln9/f02-capture-v1` 的 `cases.json` 保存实际 builder/输入，`code-sha256.json` 保存 src/runtime/probe 身份，每项 `capture-failure.json` 保存 compiler/target/pass config、经过的 passes 与四 artifact 摘要，`*.json.gz` 是完整原始模块。初始完整源码同步包 `optional-device-sync.tgz` 仍保留于该远端根目录，含 tools、tests、examples 与冻结 case 文件。

上述原始证据亦归档至 `C:/Users/AG/AppData/Local/Temp/optional-device-evidence-20260921`。截至子项冻结，本地 capture.py、capture_selection.py、occurrence.py SHA 与 F02 捕获时一致。其后 runtime/report 状态补丁没有改变捕获合同；不能将它们描述为 F02 原始运行时已包含的文件。

后续合并 gate 可复用这 14 项同配置/同捕获实现的拒绝证据，与其余 23 项正式尝试分列；不得称为 37 项全新完整模型成功。设备层变为可选不会自动让 middle 多 launch、必要 Work 不可解或未支持 Python builder 变成成功。

## 环境和限制

183 使用 Python `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，`CUDA_VISIBLE_DEVICES=''`、`V2P_NUM_SMS=132`、`PYTHONDONTWRITEBYTECODE=1`。`TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，已指定新版 `7dd2179f0e8f89039cd1296b184750cde759fa5d`，继续 DAG/model_native；实际 TileLang `/home/ang.gao/workspace/tilesight-gemm-h200-goal-20260825/tilelang-v0.1.12-src`。

无 GPU/NCU/NVCC、无全仓重扫、未运行已知早编译 builder。此处 `not_eligible` 报告与模拟观测合同通过不等于真实 joint 通过；同配置 runtime 重采与旧 observation 身份不匹配仍如实保留。最终集成的独立结论由主会话记录。
