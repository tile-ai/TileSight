# 源层语义修复 A/B 发布检查

当前状态：八项新增回归已补齐，183 项定向测试、最终 wheel 与独立 CODE PASS 均完成；用户于 2026-09-16 批准本批修复提交并推送 GitLab。完整测试的其余失败保留待核对，不能宣称全套通过。

## 范围与版本

发布基线为 GitLab `main` 的 `2a42be506d2d2a7c4d6aab2c43f3b3964d518f63`，与工作分支基线相同。本次仅包含 shuffle-up、tile atomic、显式 async-copy/wait 的已审阅实现、测试、计划和验证说明。

不包含其他实验报告、NCU 命中率整理或扫描工具修改；不修改远端全仓采集副本及其冻结版本。控制/依赖和容量估计的剩余问题仍按计划继续处理。

设计和实现独立审阅结论及端到端边界见[第一组](source-semantic-closure-stage-a-20260915-cn.md)、[第二组](source-semantic-closure-stage-b-20260915-cn.md)。

## 验证环境

183 的隔离副本：`/home/ang.gao/semantic-closure-20260915-525Nzu/workrepo`。Python 环境为 `tilesight-tl012`。测试设置 `CUDA_VISIBLE_DEVICES=`，不运行 GPU kernel；没有重新进行 CUPTI/NCU 采集。

本地与远端本次修改的九个产品源码文件 SHA-256 逐一一致。atomic 测试的远端副本起初使用等价的 `zip(chain, chain[1:])`，发布检查同步为本地的 `itertools.pairwise(chain)` 后运行最终测试。

## Wheel 检查

`tools/refactor/check_wheel.py` 通过离线构建、全新虚拟环境安装、纯导入边界、CLI 帮助和错误输出、51 个 CSV 与 5 个 HTML 冻结结果校验。

- 产物目录：`/home/ang.gao/semantic-closure-20260915-525Nzu/m6-nh_h0b2d`。
- wheel SHA-256：`e88d8f4c42a3b7a5033fd06b0b267c26358b598686a01f68ff47453d609725a2`。
- 完整证据：该目录的 `result.json`。

## 全套测试

首次发布检查在三个失败处停止：211 passed、2 skipped。两项是命令遗漏 `TILESIGHT_SOURCE_ROOT`；另一项为 catalog B2 调度组件引用检查。未修改断言或产品实现以使其通过；补充环境后进行全套重跑，并独立在原基线核对 B2。

补充 `TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author` 后，完整执行 `python -m pytest tests -q --disable-warnings --tb=short`：**51 failed、1377 passed、7 skipped、300 subtests passed**，耗时 300.65 秒。失败数包含 pytest 报告的子测试失败；不能称全套通过。

### 原基线对照

原基线 archive 位于同级 `repo/`。单独执行 B2 失败项，复现相同的四个调度 component 引用缺失。另选 catalog、handler 注册、opaque 测试和流水入口合同的 24 项进行原基线对照，结果 22 passed、2 failed；两个 opaque 测试的失败在原基线也存在。

确认本轮新增的八项失败：

| 范围 | 数量 | 发现 |
|---|---:|---|
| `test_history_cleanup.py` catalog 闭包 | 1 | 新增 `semantic.operation.atomic` 被 component/surface 引用，但未登记到 fact-kind 集合 |
| `test_gemm_vertical.py` handler 注册清单 | 1 | 预期清单未同步新增的 async_copy、atomicadd |
| `test_source_pipeline_classes.py` | 2 | 测试中的 sync 替身是字典，新增分支直接读取 `actor_domains` |
| `test_source_pipeline_cost_entry.py` | 4 | 测试中的 sync 替身为 None，新增分支先触发属性异常，未抵达原 cost-accounting 断言 |

其他失败尚未逐一与基线对照，不一概称为历史失败。部分显示旧 fixture/旧接口、固定摘要或隔离副本不带历史 git 对象的问题，需要分别处理。

### 首次发布结论

当时决定**暂不提交或推送**。定向 161 项和四个代表例通过，不足以覆盖上述 catalog 与入口合同问题，需补齐新回归并复审。后续补充工作见下一节；此处保留首次失败记录。

## 补充修复与验证

上述发布暂停后，用户授权补齐八项回归；独立 reviewer `semantic_closure_design_review` 对补充方案给出 DESIGN PASS。

### 修改边界

- Atomic 的 catalog descriptor/surface 使用已有 `semantic.operation` 类型，而不是新增未登记的子类型。`operation.kind="atomic"`、读写访问、tile domain、handler/surface 身份不变；没有消费者要求 `semantic.operation.atomic`。无需引入 schema 版本迁移。
- handler/surface 测试明确列出当前八个 ID，仍严格验证完整集合；不使用数量下界或模糊包含关系。
- 两组流水合同测试共用 `tests/source_sync_fixture.py`，构造并验证正式冻结类型 `SourceSynchronizationPlan`：单一 generic 域、空 actions。替代旧 dict/None 测试输入，保持有效摘要、过期证明、零 body 轴及成本拒绝断言不变。
- 产品流水选择、成本组合和依赖逻辑不改；不添加接受无效同步对象的 `getattr` fallback。

### 验证结果

183 同一隔离环境中，原 A/B 相关 161 项加上 catalog/handler/流水入口回归：**183 passed，1 warning，11.31 秒**。新增八项均通过，没有跳过。另本地六项最小合同通过。

修改后的 wheel 重新离线构建及隔离安装通过；完整证据：`/home/ang.gao/semantic-closure-20260915-525Nzu/m6-7joj0ff_/result.json`。wheel SHA-256 为 `6c6bd3d1ec8649670a968f1b256ec817323701d7325167d5101769f811ebb098`。先前 wheel 仅是补充修改前的证据，不能当成最终产物。

没有再次运行完整测试集，不把八项之外的 43 项失败宣称已解决；它们尚未全部完成基线归因。也没有重跑全仓 GPU 采集。

独立代码复审 `semantic_closure_design_review`：**CODE PASS**。reviewer 另行本地复跑 `test_history_cleanup.py`，13 passed；确认没有放宽原断言、添加无效输入兼容或改变产品流水选择。

## TileOps 覆盖统计口径

冻结全仓结果是 272 个唯一 kernel 测例、212 个完整模型 latency、60 个未完成，并非 272 个 Op。A/B 定向验证另恢复 Cumsum、Cumprod、GDN recompute 三例的完整 latency；因此累计验证覆盖为 215/272（约 79.0%），剩余 57 例未验证完整 latency。该值是冻结结果与定向修复结果合并，不是修改后全仓重扫。

两例 Attention backward 恢复语义/DAG 和 II，但完整时间仍受容量估计阻塞，不计为完整 latency 成功。这里的“跑通”仅表示模型输出，不表示预测与实测误差达标。
