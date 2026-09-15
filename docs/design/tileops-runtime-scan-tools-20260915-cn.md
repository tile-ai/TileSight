# 固化 TileOps runtime 测试接线，再运行全仓测试

状态：v0.2，独立设计审阅通过并补充覆盖/阶段状态口径。以已通过五例真实 source、NCU standalone/joint 的显式测试套件为基础；不改变模型、runtime 产品接口、上游 kernel 或 TileSight。

## 1. 本轮范围与顺序

第一件事是把仓库外实验包装固化到 `tools/tileops_cases`，审阅、定向验证后提交并 push GitLab。第二件事是使用它运行全仓测试，记录失败、覆盖率、纯模型/联合模型与 CUPTI 的差异，不在扫描期间修改模型或 kernel。

继续使用唯一 `cases.yaml` 和原样源码快照，固定 TileOps `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。Op 仅组织覆盖；工具直接调用清单中指定的 factory/JIT，不解释默认 dispatch、不执行 Op.forward，不以名称选择 cost model。

模型仍采用两种输入方式：源码足够就直接分析；不足则由清单显式值与确定性输入补齐，仍不足明确报告失败。优先采用有代表性的 8k 以上合法输入，不支持该规模的 case 明示限制。

## 2. 接口与证据

保留 `run list/check/model/cupti`。新增独立 NCU 实验适配模块，公开命令完成：

1. `prepare`：构造正式 file entry → `prepare_manifest` / `profile_source_file`。与原 suite PrimFunc 入口的模型时间及 TIR 身份核对，不同就停止。
2. `probe`：仅 runtime 阶段编译原 JIT，保留 out_idx、pass_configs、compile_flags、execution_backend，显式指定目标。读取真实 compiled device module 中的导出符号；实际输入及返回输出按 PrimFunc ABI 核对。
3. `capture`：复用正式 `tilesight_tilelang_runtime.collect.capture`；沿用固定输入生成，预热在采集区间外。请求、driver receipt 与 manifest 保持一致。
4. `report/joint`：复用现有独立报告、`run_joint` 与联合报告；保留每项观测被采用、仅报告或拒绝的原因。异常命中率不由工具修正后回灌。
5. CUPTI：仍由既有 `run cupti` 独立记录 kernel activity，不使用 CUDA Event；NCU duration 不替代 CUPTI 时间基准。

NCU 与 CUPTI 都要求显式设备 UUID，并记录实际频率与锁频要求。采集前检查设备，不操作他人的进程或修改权限。nsys 的 TMPDIR 使用本次用户实验目录，不依赖共享 `/tmp/nvidia` 权限。未知符号、多 launch、ABI 不符、source identity 不符均是明确失败，不猜名字、吞掉错误或返回零值。

每个 case 输出包含：公共快照及模型版本、完整参数和输入配方、TIR/manifest 身份、实际编译选项与符号、grid/block/输入输出、环境与频率、原始 NCU/CUPTI 文件、模型/独立/联合报告、采纳决策、时间及带符号误差。保留已有输出，不覆盖历史数据。

## 3. 全仓清单与测例扩充

增加只读 inventory 工具，记录完整 manifest Op 清单和源码 kernel 声明清单，并按 **源文件相对路径＋符号** 关联，不把 kernel 名称解释为模型类别。Manifest 只提供来源关系；缺失或过期映射保留为清单差异。清单外源码 kernel 也必须有记录。

`cases.yaml` 仍是唯一可执行测例表。每个 inventory 行列出关联 case 或缺口：`case_available`、`fixture_missing`、`source_mapping_unresolved`、`not_applicable`、`excluded`，原因与来源必须可读。运行状态另列 `source_failed`、`model_incomplete`、`compile_failed`、`ncu_failed`、`joint_failed`、`cupti_failed`、`complete`，不把入口问题归为模型误差。

扩充采用固定上游 manifest/workload/test 中的合法参数，人工核对其 source builder，并把最终选定值写入表；不运行或复制 Op dispatch 逻辑。共享 factory 的简单算术/激活/归约可共用少量外置注册与输入准备代码，但算法体必须引用原函数，不复制公式。复杂 kernel 如需要额外输入，使用明确 fixture；无法构造时记录缺口，不能强造大 shape 或默默排除。

全仓报告必须同时给出：Op 总数、kernel 总数、明确映射数、缺少测例数、实际进入 source/model/runtime 的数量及各失败原因。仅执行现有五例不能宣布全仓可执行覆盖完成。发布工具后先扩充常见共享 builder 的测例，再扫描全部清单；扫描完成仅表示所有清单行有结果或明确缺口，不表示每个 kernel 均已成功得到 latency。

## 4. 实施阶段与验收

Inventory 身份是源码相对路径＋限定符号（含类与嵌套作用域）。分别统计 kernel 声明数、Op→kernel 关联数和具体 case 数；共享 factory 或 ReduceKernel 的一个 case 通过不意味着所有变体通过。静态关系不明的条目保留 unresolved。

每个 case 分别记录 source/model/compile/NCU/joint/CUPTI 状态和未执行原因，不以一个最终失败覆盖前序成功。模型不完整不能进行 joint；若正式 manifest 门槛阻止采集，NCU/CUPTI 记为 blocked_by_model，不记 runtime 失败，也不隐藏该行。

| 阶段 | 工作 | 必须通过的检查 |
|---|---|---|
| A | 独立审阅本计划 | 范围、两件事顺序、工具与产品边界、全仓覆盖口径一致 |
| B | 固化已验证 wrapper/driver 与批次记录，加入 inventory | CPU 定向合同；同 case manifest/ABI/fixture/compile 配置不丢；完整 inventory 行数守恒；旧 model/cupti 接口保留 |
| C | 定向验证、代码独立审阅、发布工具 | 五例 source 已有证据；新包装至少一个真实 NCU standalone/joint 与 CUPTI，同源 baseline 不变；失败/非法缓存计数测试；不重跑无关 gate；审阅通过后向主线报告提交范围/目标再 push |
| D | 扩充显式测例并执行全仓 | 完整清单所有行均有对应 case 或缺口；所有可运行 case 顺序采集，保留原始结果；记录纯模型/联合模型与 CUPTI 差异，不修模型或 kernel |
| E | 汇总并审阅全仓结果 | 覆盖分母明确；结果与原始文件可追溯；大误差条目逐类记录，不把 unsupported/missing 算作成功 |

仅针对新接口做必要合同测试与代表性真实验证，不重复跑旧全套回归、wheel 和多轮相同全仓扫描。CPU 模型最多两个进程，GPU 严格串行。执行期间设备忙或权限失败就停止并汇报，不自动换卡、解锁频率或清理他人任务。

## 5. 提交边界

独立工具 clone 基线 `4c83b3d`，已有显式 suite 提交 `cc8c691`。本轮提交只含 tools/tests 与本计划、工具验证文档。主线追加的 GEMM 频率/计时诊断文档不混入工具提交。正式远端为 `git@aisw.aigcic.com:aisw/infra/kt-tilelang/kt-tilesight.git`，发布前再次检查 main 历史与 fast-forward 条件，禁止 force；本地 origin 当前指向主 clone，不能误当 GitLab 推送。

大体积原始 NCU/CUPTI 产物保留于实验目录；仓库提交汇总、条件、文件路径及 hash，不将报告缺失伪装成采集完成。
