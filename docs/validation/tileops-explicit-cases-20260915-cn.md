# TileOps 显式测例套件：实施与验证记录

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
| 真实 Linux get_tir / TileSight 五例 | 未运行 | 不能声称五例输出 latency |
| 真实 GPU compile / CUPTI | 未运行 | 未启动 GPU 或全仓采集 |

首轮测试有一个测试拼写错误：将上游 `utils/__init__.py` 写成 `utils.py`。修正的是测试期望路径，未修改快照。独立审阅指出需保护原始换行；实际已存在套件 `.gitattributes` 的 `sources/** -text`，补充 `git check-attr` 测试确认 `text: unset`。另一项建议是让 runtime 编译目标实际采用 case 中 `sm_90a`，已显式设置 JIT target 并在 capture.json 记录。

## 尚待完成

- 使用既有 Linux 环境，在无可见 GPU 条件下执行五个真实 get_tir 和模型入口；记录成功或原始阻塞，不修改模型以配合测例。
- GPU 空闲且主线同意后，再执行代表性同源 CUPTI 验证。全仓 CUPTI 仍然暂停，不随本工具检查自动恢复。
- 新 case 使用 tensor 内容决定 workload 时，补充相应共享确定性 fixture 和 model input_values 一致性检查；首批只需 shape 来源的动态长度。
- 首批没有用到多 kernel Op 的前置结果，后续以独立输入 fixture 描述每个 kernel，不运行 Op.forward 代替输入说明。

此前生成的 `tileops-manifest-dispatch-syntax-20260915.json` 与只读 inventory 脚本是方案演进中的调查材料，不参与当前 suite 的选择、构建、成功统计或运行门槛。当前成功范围仅是表中具体 case，不将清单外项目计为 adapter 失败。
