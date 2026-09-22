# 三路并行开发：集成进度记录

日期：2026-09-22。冻结点 `checkpoint/ir-three-track-20260922` / cc51c9f。
当前分支 `feat/ir-analysis-fallback-20260922`；本记录随已审阅的第一批集成提交保存，尚未推送。
本记录是阶段进度，不是固定 54 项或全仓验收结论。

## 1. 已审阅并合入工作树

| 修改 | 独立审阅 | 当前结果 |
|---|---|---|
| GEMM 实际循环归组 | 限定 CODE PASS | 不再把 selector 证明记录数当作循环数，联合分析仍要求完整同步和数据证明 |
| 中间 IR 精确稀疏条带访问 | 限定 CODE PASS | sync 和访问版本消费者使用相同集合，不用包围盒填洞 |
| 高级 IR 快照、来源及输入准备 | 限定 CODE PASS | 恢复源层分析，未搬回历史成本路径或整套渐进取证 |
| 公共 prepare/profile 及报告第一批 | 限定 CODE PASS | 显式 high-ir、middle-ir、auto 候选及选择已接线，默认仍是原 middle 路径 |

公共入口审阅发现并修复两项实际问题：延迟候选读取可变输入字典，以及高级 prepared 的消费参数未进入内部身份校验。
现在两候选分别从同一固定 JSON 输入/配置创建副本；parameters、buffer_shapes、model_parameters 均受校验。
auto 首版拒绝 live runtime_arguments，要求显式 JSON 输入；显式路径保留原接口。
非法 input_values 列表/标量不能经规范化变成合法对象。

独立审阅记录均在本目录：
`gemm-periodic-grouping-code-review-20260922-cn.md`、
`middle-ir-sparse-access-s4a-code-review-20260922-cn.md`、
`high-ir-restoration-port-code-review-20260922-cn.md`、
`ir-analysis-public-routing-code-review-20260922-cn.md`。

## 2. 四个原 example：公共文件入口和报告

使用 `tests/analysis_paths/public_examples_probe.py`，复用 `examples/run.py::entry_for` 的原配置。
调用 `profile_source_file`，由同一 payload 生成 HTML、Perfetto 和表单。
禁止设备编译和 GPU 执行；未重测 NCU/CUPTI，未改 kernel 或配置。

| example | auto 所选路径 | auto 预测 / μs | 显式 high-ir / μs | auto 模型墙钟 / s | high 模型墙钟 / s |
|---|---|---:|---:|---:|---:|
| GEMM | middle-ir | 2671.962441 | 2671.962441 | 43.304 | 39.118 |
| GQA | middle-ir | 516.897366 | 502.698637 | 183.942 | 164.283 |
| GELU | middle-ir | 71.231390 | 71.231390 | 3.122 | 2.226 |
| Sum | middle-ir | 36.621410 | 36.621410 | 1.065 | 0.513 |

八项均 complete。auto 四项没有触发回退，不能据此声称真实失败 case 的回退已验收。
GQA 两层既有模型差异保留，不宣称两层预测相同。高级结果标记为源层估计、runtime not_eligible。
GEMM 中间路径由原 3302.427094 μs 恢复为 2671.962441 μs，未调成本。
墙钟包括 builder 到完整模型，报告另计；不同进程时间不作严格性能对比。

TileSight revision：`7dd2179f0e8f89039cd1296b184750cde759fa5d`。
原始部署保留不改写：

- auto：`/home/ang.gao/ir-path-merged-20260922-9dYGhO/auto-examples/summary.json`。
  source.tar.gz SHA256 `577311cc818842e89a0dba149608f4364073a8501fa833733e501525e1f9168b`。
  含三批组件合入，早于两项输入隔离修复；这些固定输入未被修改。
- high 和合同组：`/home/ang.gao/ir-path-reviewed-inputs-20260922-m9evp3/`。
  source.tar.gz SHA256 `091895d3a527d59fcc4b41e4d92b4d36be1192356f6ccdd96d25017bb2c13317`。
  含两项输入隔离修复，早于最后非法 input_values 类型检查的四个纯 CPU 反例。
- 每个 example 子目录保存完整 model.json、HTML、trace、analysis 和 tables。
  summary 不能替代这些原始产物。

## 3. 测试口径

- 公共接线初次真实依赖验证：175 passed、1 skipped、14 subtests，44.33 s。
- 合并 GEMM、稀疏访问及高级准备，再修输入隔离：453 passed、7 skipped、14 subtests，78.84 s。
  原始 `merged-contracts.xml` 在 m9evp3。三个真实高级 prepared 参数篡改反例均通过。
- 七项跳过：一个移植期机械源码等价检查（公共 API 已采用共享 helper）；六个既有 cache 测试未从环境变量导入官方源码。
  为六项补齐 PYTHONPATH 后定向重验：6 passed、3 deselected，2.13 s，见同目录 `cache-import-followup.xml`。
  未改产品或预期；第一次的跳过记录保留，不把全部集合冒称为一次零跳过运行。
- 最后追加非法 input_values 反例：本地路由 14 passed，0.71 s。
- 独立公共接线审阅者最终回归：117 passed、10 dependency skips，2.06 s。

集合存在重叠，不能直接相加成独立测试总数。本轮最终全套、wheel、固定 54 双路径扫描尚未完成。

## 4. 覆盖缺口与后续任务

两原 GEMV 已越过稀疏访问首阻断，但仍 unsupported，无 latency。
新取证发现 allreduce 输出 arg3 被误记为 read，结果 local buffer 缺 writer；
m1 两条、m2 四条 unresolved，几何/预算均不是本次根因。
thread-allreduce 输出角色方案经主会话独立 DESIGN PASS，交独立会话实施；完成后另做 CODE REVIEW。
修复限定语义生产者，不改依赖边、成本、kernel 或测例。方案及审阅在 middle coverage 工作区，
整合实现时再一并移入主仓。

高级 IR 会话继续用上述已冻结集成源码扫描固定 54 原测例，单列高路径台账，先扫描不改产品。
中央清单为 273 项，目前没有本轮高级 IR 的全仓结果，历史 240 项成功子集不能替代新清单验收。
固定 54 正式批次：`/home/ang.gao/high-ir-fixed54-20260922-SAfAP8/results`，启动前核验 TileSight 为上述 `7dd2179f`。
此前 `nEiCzK` 批次因误用旧 TileSight revision 已停止，其版本不匹配结果不计 kernel 失败或覆盖率。
两个已确认超过 H200 shared-memory 容量的原配置单列跳过，保留 54 分母：
`deltanet-bwd-carry-s8192`（288 KiB）和 `gdn-dh-recurrence-bwd-tl-s8192`（307 KiB）。
记录时新批次尚未完成，不预报通过数量。
固定 54 最近完整 middle 检查点仍是 31 complete / 18 unsupported / 4 failed / 1 timeout。
本轮局部验证不改写这个统计；确认非法 kernel/config 保留失败并跳过，不新增替代例。

公共链路仍待完成：

1. v5 manifest 双身份与 runtime/joint 编排；当前 v4 明确拒绝 v2 请求，不静默降级。
2. native 的结构化能力失败生产者；目前没有已注册原因码的 unsupported 不自动回退。
3. CLI、四 examples 正式路径参数、扫描工具，以及 CSV 选择信息出口。
4. 真实失败 case 的完整 auto 回退、固定 54 双路径对照及全仓覆盖表。
5. 最终集成审阅与验证，再决定默认 auto 切换及发布。

省略 analysis_path 的旧请求仍按 v1/middle 执行，原 v4/runtime 不因本次接线升级。
没有宣称高级路径已具备编译关联或联合反馈资格，也没有用回退成功冒充中间 IR 修复。
