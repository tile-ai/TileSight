# Phase 7 前 repository 整理计划

> 状态：Phase 6 已冻结为 commit `a77fef3`；文档/实验导航与 tracked-artifact provenance 已建立。
> 尚未执行目录搬迁、compatibility API 移除或 profiler evidence 删除。
> 目标：在不改变 profiling 语义和 Phase 6 基线的前提下，建立可导航、可复现、可审计的仓库。

## 1. 为什么在 Phase 7 前整理

Phase 7 将开始 TileOps 全仓 census/decoder coverage。若继续把正式入口、历史实验、测量脚本和审计
产物放在同一层，新增 coverage 很容易误用旧 runner、旧 cost 口径或大体积临时产物。整理工作的目标
不是减少文件数量，而是让每类文件只有一种明确身份：

- production library：公共 API、事实抽取、graph、cost composition 与 backend bridge；
- executable specimens：可由 CLI/Python API 直接调用的最小 kernel 文件；
- experiments：生成 calibration 或复现实验结论的 runner；
- evidence：小而稳定、带 provenance、可以进入版本库的结果；
- history/audit：解释决策演进，不再充当当前接口规范。

## 2. 当前盘点

`rg --files` 当前可见 170 个文件：

| 区域 | 文件数 | 角色 | 当前问题 |
|---|---:|---|---|
| `src/` | 43 | production package | 主路径与显式 legacy GEMM 高级入口并存 |
| `tests/` | 23 | contract、unit、vertical gates | 结构健康；需保持本地/183 两级 gate |
| `examples/` | 12 | kernel specimens 与示例 runner | specimen 和高级历史 runner 尚未分栏说明 |
| `experiments/` | 38 | microbenchmark、CUPTI、分析与 archive | 多类职责平铺；部分 shell/Python 是成对入口 |
| `docs/` | 19 | 当前设计、实施审计与早期研究 | 缺少“当前规范 / 历史材料”导航层 |
| `artifacts/` | 22 | 已提交的最小证据 | whitelist 正确，但缺少统一 retention 说明 |
| `calibration_packs/` | 11 | 可分发 calibration | 属于产品输入，应保持独立版本和 digest |

工作树外还有明确的 generated/ignored 数据：

- `.cache/`：约 1.0 GiB / 35,513 files，包含只读上游审计副本；
- `build/` 与 `*.egg-info/`：wheel/build 生成物；
- `.tmp-phase5-gemm-reports/`：空目录；
- ignored profiling artifacts：包括 `.nsys-rep`、SQLite、CUDA/cubin/SASS 和详细 sweep。

这些对象不进入 Git，但不能在未确认可恢复性前批量删除，尤其是 `.cache/` 中的上游源码副本和尚未
归档的 CUPTI 证据。

## 3. 代码盘点结论

目前没有发现可以直接删除的 production module。静态 import 盘点中
`workload_models.builtin/composition` 看似没有直接入边，是因为它们由
`workload_models/__init__.py` re-export，并由公共 API 和测试消费，不是死代码。

下列 general-GEMM 路径不在默认 component 路径上，但仍被显式高级示例或测试使用：

```text
analyze_gemm_primfunc
model_gemm_analysis_bundle
gemm_input.py
gemm_schedule.py
general_gemm_context.py
bind_general_gemm_analysis_plan
```

本轮只把它们标为 `compatibility/explicit experiment API`，不删除、不重新接入自动 router。是否在
package `0.3.0` 移除，必须先有调用方迁移表、deprecation gate 和数值基线替代物。

CLI controller 的 AST boundary、exception-message-independent 分类以及“无 family-name automatic
router”已经由测试冻结；repo 整理不得把分析逻辑复制进 CLI 或按文件名重建捷径。

## 4. 建议执行顺序

### C0：冻结 Phase 6 基线

状态：**已完成**，commit `a77fef3`。

- 先完成 Claude 对 review 补强的复审；
- 单独提交 Phase 6，不与目录搬迁或删除混在一个 commit；
- 保存本地 118 tests、183 118/118、三类 vertical gate、API/CLI equivalence 与纯 wheel gate 结论。

验证：Phase 6 commit 可独立 checkout、build wheel 并复现 GEMM CLI complete。

### C1：建立导航，不移动文件

状态：**本轮已完成**。入口为 `docs/README.md`、`experiments/README.md` 和
`docs/artifact-provenance-cn.md`。

- 新增 `docs/README.md`，将文档分为 current contract、validation evidence、implementation audit、
  history 四类；
- 新增 `experiments/README.md`，记录每个 runner 的输入、输出、GPU 需求和所属 calibration pack；
- 在 `artifacts` retention 表中记录每个已提交 JSON 的生成命令、来源环境和替换关系；
- README 只链接上述索引和最重要的用户入口，不再平铺全部历史文档。

验证：所有 Markdown 相对链接存在；新维护者可以从 README 找到用户接口、架构真相和可重跑 gate。

### C2：安全生成物清理

状态：**未执行删除**。当前执行环境拒绝递归删除命令；所有目标均已被 `.gitignore` 排除，不影响
tracked tree。后续只在明确绝对路径和可恢复性后单独执行。

- 可直接再生：`build/`、`*.egg-info/`、`__pycache__/`、空 `.tmp-*`；
- `.cache/` 与 ignored profiler 产物先生成保留/归档/删除清单，经人工确认后操作；
- 不把原始 generated CUDA、compiler log、`.nsys-rep` 或可能含路径信息的报告加入 Git。

验证：从干净 tree 仍能 build wheel；清理目标均在 `.gitignore` 内；删除前后 tracked tree 不变。

### C3：实验与 evidence 一一对应

状态：**已完成 inventory，尚未合并或搬迁 runner**。tracked artifact 已全部进入 provenance 表；两个
无当前自动 consumer 的文件被标为 candidate archive，等待外部备份确认。

- 给每个 tracked artifact 指定唯一 producer command；
- 合并只改变参数、没有独立逻辑的 wrapper；保留 Python 实现为事实来源；
- 把已经被正式 summary 替代的实验输出移到外部归档或删除，不保留两套“权威结果”；
- `experiments/archive/` 只保留会解释既有设计决策的脚本，并明确“不用于当前结果”。

验证：每个 tracked artifact 可追溯到脚本、配置、GPU/clock、版本和 calibration digest。

### C4：兼容代码与公共表面审计

状态：**只读盘点完成，未改变 API**。general-GEMM compatibility path 保留。

- 为 `src` 模块标注 production、compatibility、internal 三类；
- 对 compatibility API 建立调用方表和移除条件；
- 检查 `__init__.__all__`、console entry、package data 和 docs，只暴露有合同的对象；
- 只删除同时满足“无生产调用、无测试、无文档复现价值、已有替代”的代码。

验证：公共 API snapshot 有意变化；不存在隐式 family router；CLI 仍只是 `profile(...)` 的入口。

### C5：Phase 7 准入 gate

整理后的准入条件：

1. local 118 tests（允许 4 个依赖 skip）；
2. 183 锁频 H200 118/118；
3. GEMM capacity complete，elementwise/reduction strict partial，softcap Attention capacity/strict 均符合
   Phase 6 frozen summary；
4. Python API / CLI normalized equivalence；
5. clean-wheel GEMM gate；
6. Markdown link、artifact provenance、package contents 与 `git status --ignored` 审计通过；
7. cleanup commit 不包含模型公式、graph dependency、calibration 数值或报告 schema 的语义变化。

## 5. 本轮明确不做

- 不在整理 commit 中补 elementwise/reduction/softmax calibration；
- 不恢复 Attention 双 consumer-WG realized order；
- 不借整理重写 KernelPlan 或 component registry；
- 不删除 general-GEMM compatibility path；
- 不把 Phase 7 TileOps census 扫描与 cleanup 混在一起；
- 不未经确认删除约 1 GiB `.cache/` 或唯一的原始 CUPTI 记录。

## 6. 需要人工确认的删除边界

正式执行 C2/C3 前，只需确认两件事：

1. `.cache/` 中的上游 TileSight/TileLang 副本是否已有远端 commit 与本地可恢复来源；
2. ignored profiler artifacts 中哪些原始 CUPTI/NSYS 文件需要外部归档，哪些可以由已有脚本和 JSON
   summary 重建。

确认后应使用显式路径逐类清理，不使用仓库根目录递归删除，也不跨 shell 拼接删除目标。
