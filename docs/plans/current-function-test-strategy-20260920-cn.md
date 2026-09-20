# 现有功能的测试保留与运行策略

状态：分批审阅并实施中。基线：95d0ab3。第一批清理和R0/R1历史流程退出已获独立审阅通过；旧stage3/4处置尚未批准。具体删除与替代以[审阅记录](contracts-consolidation-review-20260920-cn.md)和[测试处置清单](contracts-test-triage-20260920-cn.md)为准，不以本表自动删除测试。

## 1. 判断标准

测试的存在理由是发现仍受支持功能的回退，而不是证明过去某次开发步骤发生过。
每组测试登记：维护的功能、实际入口/消费者、能捕获的错误、测试依赖、重复覆盖、保留/合并/迁移/退役决定。

- 名称含 phase、stage、legacy、refactor 不直接决定去留；它可能仍保护当前共享逻辑。
- 测试失败不决定退役；测试通过也不证明仍值得维护。
- 当前有效场景失去覆盖时须补替代测试；已退出的功能不要求制造替代测试。
- 不以恢复已退役模块、重建历史产物、永久维护多套数据格式作为“全绿”的代价。
- 不新增跳过/xfail 来遮掩当前支持范围的缺陷。

## 2. 应长期监测的功能

以下为责任矩阵，具体测试项及退出决定由配套盘点确认，不把文件名前缀当作自动删除规则。

| 当前功能 | 要发现的回退 | 现有测试入口举例 | 处理方向 |
|---|---|---|---|
| Python/PrimFunc 入口与参数 | 选错函数、参数身份错误、冻结值/JSON 转换丢失、错误状态丢失 | test_user_entry_contracts、test_entry、test_scalar_parameter_identity、test_source_entry_json_boundary、test_tileops_source_entry_values | 保留实际入口合同，合并同义测试 |
| 高层 TIR 语义提取 | 操作/区域/循环/分支遗漏、未知调用被当已支持 | test_vnext_phase1_semantic、test_call_semantics_stageb、test_source_math_calls、test_source_shuffle_calls、test_source_tile_atomic | 保留当前支持语义；旧 handler 清单按真实支持合同更新 |
| 值与作用域解释 | 名称猜测、状态错绑、缺输入静默估值、作用域混淆 | test_workload_values、test_semantic_values、test_source_finite_state、test_source_pipeline_quantity_context | 保留正反例；替身满足真实合同 |
| 工作量和有效访问 | 重复计数、广播/裁剪错误、表达式复用遗漏、atomic 参与数错误 | test_source_work_counts、test_compute_expression_graph、test_copy_valid_region、test_source_read_broadcast、test_atomic_execution_counts | 保留，使用可独立复算的小例子 |
| 依赖、角色与同步 | 漏边/多边、跨轮距离错误、分支串行相加、barrier/async scope 错误 | test_source_dependency_closure、test_source_synchronization、test_source_async_scope、test_pipeline_access_frontier、test_nested_thread_partitions | 保留当前依赖规则，不为旧图格式固定所有节点名 |
| 正式 TileSight 接入 | 单位、Timing、依赖、有限循环、驻留/grid 传递错误 | test_source_pipeline_*、test_source_residency_grid、test_tilesight_h200_capability_contract | 保留固定上游 API/行为合同，避免与公式实现同源自证 |
| 缓存与层级需求 | index map、遍历、范围、资源所有权/读写流量丢失或重复 | test_source_cache_access_views、test_cache_access_mapping、test_cache_read_region、test_source_cta_memory_independence | 保留正式路径；旧报告格式测试另看是否仍受支持 |
| Contracts/序列化/身份 | 字段丢失、摘要不一致、非法结构被查询、跨包同信息重复定义 | test_refactor_contract_boundaries、test_source_entry_json_boundary、有效 codec/反例测试 | 保留边界和round-trip；弱化对无意义文件位置的依赖，不弱化数据约束 |
| NCU 导入与独立报告 | 单位/统计口径错误、超范围处理未披露、错误kernel身份关联 | test_ncu_runtime、test_ncu_runtime_amendment、test_runtime_source_identity | 保留固定观测样例及失败路径；不每次重新采集 |
| 联合分析 | 实测总时长倒填Phase、流量重复反馈、错误身份输入被采用 | test_runtime_source_access_integration、test_runtime_*occurrences | 保留采用/拒绝及原始观测不变测试；test_refactor_runtime_contracts 只覆盖旧 CUPTI v1/not_run 合同，不能代替 NCU v2/联合路径覆盖 |
| 诊断与报表 | 六类问题分类错误、HTML/Perfetto矛盾、虚构时间线、有效数据变证据不足 | test_perfetto_primary_report、test_source_report_rendering、test_report_source_schedule、test_report_perfetto | 保留用户可见含义；不冻结无关HTML空白/动态ID |
| 测试工具与示例 | 测例选错kernel/参数、清单漂移、误测Op.forward、运行模式接错 | test_explicit_tileops_cases、test_tileops_runtime_suite、test_example_report_runner、test_example_kernel_contracts | 当前集中测例套件为主；旧桥接仅按仍需复现的批次保留 |
| 安装/发布 | wheel 缺模块/数据、依赖越层、干净环境不能调用、运行时包无法独立安装 | contracts/model/report/runtime 边界测试，tools/refactor/check_wheel.py，两个wheel安装 | 保留；冻结报告样例应代表当前交付格式 |

## 3. 优先评估退役或合并的测试

| 对象 | 无监测意义的情况 | 应保留的部分 |
|---|---|---|
| 历史 artifacts 路径/摘要 | 未跟踪历史日志只用于证明过去产物存在，无当前功能消费者 | 当前数据格式/有效语义的独立正反例，不伪造旧文件 |
| 历史扫描行数/整个发布快照 | 断言固定某一旧版TileOps全仓数量，与现有套件无关 | 当前测例清单完整性、身份与输入一致性、选定版本来源 |
| 旧编译/自测模型测试 | 仅保护已移除执行路径 | 正式 source 与官方 TileSight 的同类用户功能 |
| 一次性重构位置/全导出符号快照 | 只证明文件搬迁到某处、某个旧私有符号仍存在 | 纯合同无执行依赖、包边界、仍承诺的公开接口 |
| 旧报告/摘要链 | 格式已明确退出且无读取承诺/消费者 | 当前格式及确有公开兼容承诺的最小读取验证 |
| 重复静态扫描 | 多个测试完整重复扫描同一份源码，无独立风险 | 每个进程一次冻结扫描，加小型故障注入测试 |
| 与实现同源的数值断言 | 测试调用同一辅助函数得出期望值，无法发现该函数错误 | 独立手算小例子、固定真实输出、端到端数量守恒 |

特别注意：README 当前仍明确承诺旧结果读取，__init__ 仍导出 AdapterProfileReport 等，report/view 接受该格式。不能仅因没有新的模型生产者就认定它无用并删除；清理清单必须标明此项公开行为，撤销需明确告知用户。相反，源码中的 cache/results 旧格式也不能仅凭“存在测试”就自动获得永久维护资格。

## 4. 运行层次与成本

1. 日常纯 Python 回归：值、工作量小图、编解码、诊断、runtime观测fixture、工具绑定、架构边界；不依赖 GPU。
2. 依赖集成回归：真实 TileLang TIR、固定 TileSight、四个代表例和精确结果对照；固定183环境，source路径不需要启动GPU kernel。
3. 发布安装回归：模型/runtime两个wheel，全新环境，CLI与离线报告；不能只在源码目录内import。
4. GPU采集与全仓误差扫描：版本/采集工具/硬件相关改动及发布验证按需要运行，独立记录条件与结果；不作为每个codec修改都需重采的隐含门槛。

Windows 与 Linux 的完整现行单测均要求零失败。依赖性测试在对应配置环境执行，不把未执行当通过；保留收集数量和跳过理由。完整扫描不在每个小步骤重复，先定向测试，再对稳定候选运行完整矩阵。

## 5. 退出与验收记录

退出清单至少含原test ID/文件、原意、当前消费者证据、决定、保留场景对应测试（若仍有意义）、风险或公开行为变化。一次性历史格式/产物可无替代项，但必须说明已无当前功能；删除范围独立审阅。

验收不是“测试数不减少”，而是：当前交付功能有明确监测、关键错误有反例、全套有效测试通过、代表模型/runtime/joint/报告结果不回退。测试收集数量的增减及理由必须可审计。
