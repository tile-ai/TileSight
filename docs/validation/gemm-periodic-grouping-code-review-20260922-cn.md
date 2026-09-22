# GEMM 周期归属修复：独立代码审阅

日期：2026-09-22。审阅者：`/root/identity_test_fixture`，不是本修复实施者。
目录 `tilesight-gemm-diagnosis-20260922`，基线 `e4f60976be09d8d7bc50c31002b8f8c889af6fa8`。

## 结论

**限定 CODE PASS。没有发现本次范围内必须修改的阻断项。**

只批准已审 R1 范围：既有同一 thread control 下的一对 producer/consumer、每方一个真实 loop，汇总同轮 selector 片段，并由完整有限同步与数据证明授权旧 static 周期投影。不批准新的 actor 推断、任意循环偏移/递推、跨独立 sibling 联合或成本模型变更。

此结论不是“最终全套全部通过”：末次修复后全套未重跑。主分支吸纳时仍需集成 gate；不因此重采 GPU/NCU/CUPTI。

## 审阅依据和代码身份

完整读取修复计划（含 R1 定案补充）、独立设计审阅、实施验证记录；逐项读取本次六份产品文件和三份测试变更。
核对仓外 `gemm-diagnosis-artifacts-20260922/repair/repair-summary.json`：九份产品/测试 SHA256 全部与当前工作树一致。
补丁集合摘要：`edaf1d38be43f57b5a026fda146f3ec8407509892158f1ddedbbc46183b0bad3`。

审阅未修改产品/测试、未运行 GPU/NVCC/全扫，没有 commit/push。

## 核心检查

1. **真实身份与成员完整性。** `periodic_grouping` 以 actor key/真实 loop ID 分组，核 region、candidate axis/domain、carry、次数及初始轮次；保存全部成员证据，不用 proof 数充当 loop 数。失败片段显式进入 rejection/unresolved，不能被成功成员过滤掉。联合注解收集完整 loop region，不只收集 selector 模板中的操作。
2. **轴身份与旧格式。** canonical 表达式按 `bound_axis_fact_id`/中央 value dependency 查询；新格式缺绑定不能退回显示名。仅原 extractor-v1 使用词法唯一兼容；quantity preparation 标记不冒充 extractor 升级。runtime occurrence fixture 只补唯一词法轴绑定，原操作、条件与 expected 保留。
3. **状态版本。** `_initial_and_step` 检查 state 的全部实际写入，要求一个到达初始化和一个无条件轮末 `+1`，初始化/更新位置以结构先后判断；selector 必须位于更新前。多次更新、片段间更新、条件控制、偏移 modulo 或不同初始轮次不授权联合。没有恢复“相同步长集合即足够”的旧判断。
4. **有限授权不是候选标签。** `selector_authorization` 复用 synchronization→event phases→complete coverage→data proof，要求 finite/sync/data complete。按两个真实 loop 轴核全部轮次、候选槽、同轮发布、跨 stages 复用、合法 bootstrap 和有限尾部；逐 buffer 读版本绑定 producer 写实例，要求完成事件、静态 RAW 及相应 reuse token。只检查 sync.complete 的方案没有被采用。
5. **原约束保留。** 本次未修改同步解释器、访问版本证明、Work 或 Timing 公式。下游仍消费源 graph 的全部 dependency/carry 和 pipeline buffers；capacity=None 的 token 由已有 stages 逻辑提供容量，不变成无容量约束。没有通过新增同步边、删除操作或缩小工作量恢复预测。
6. **双入口门控。** periodic/native 均先执行原 device 校验，再执行当前 source/context 的有限授权；native 外带 periodic projection 也必须先过此门。之后既有 source-context 摘要与完整 async phase coverage 检查仍在，外带旧投影不能跳过授权。parameter/scalar/shape 输入全部传给统一授权入口，未引入跨调用全局缓存。

超出窄模板时保守 unsupported 是本次明示边界，不宣称通用多循环流水已支持。授权返回的摘要记录不是绕过当前校验的外部令牌。

## 独立运行和证据核对

本地以当前 `src;runtime/src` 运行：

```
python -m pytest -q tests/test_selector_periodic_grouping.py tests/test_selector_authorization.py tests/test_runtime_periodic_branch_occurrences.py tests/test_source_work_counts.py --tb=short
# 33 passed, 1 dependency skip, 17.92s

python -m pytest -q tests/test_workload_values.py::test_static_model_projection_preserves_gemm_counts_and_work tests/test_sibling_thread_partitions.py tests/test_nested_thread_partitions.py --tb=short
# 18 passed, 3.87s
```

第二组第一次误写了不存在的测试文件名，pytest 未执行任何测试；更正名称后的结果如上，没有把收集失败计为产品失败或通过。

独立核对历史完整套件 JUnit：唯一失败确为 `test_static_model_projection_preserves_gemm_counts_and_work`；最终定向 JUnit 包含该项，本审阅再次复验通过。不能据此将原 1629 passed / 1 failed / 289 skipped 改写为最终全套零失败。

授权反例单测 stub 前置 finite 链，是隔离门消费的测试，不是完整同步正确性的替代。真实证据来自保存的正式 CPU profile（本审阅不重复昂贵运行）：

| 原配置 | 正式结果 | 延迟 / μs |
|---|---|---:|
| GEMM | complete；最终严格状态/身份版本复验 | 2671.962441143505 |
| GQA middle | complete；后续小修对该例无 selector group/rejection | 516.8973663419235 |
| Sum | complete | 36.62140952380952 |
| GELU | complete | 71.23139047619047 |

保存的结构对账确认：原语义事实（独立 capture 的 stable_id 除外）、逐操作/phase Work、dependencies、pipeline buffers、periodic phase Timing 不变；4+5 份 proof 对应两个真实 loop，只生成一个联合注解；保留两个容量 3 的 token。

因此 3302.427094→2671.962441 μs 的变化有周期组织解释，不是调成本或删边的结果。仍余 NCU 差额不在本次修复结论内。

## 集成交接

可由主会话吸纳六份产品和三份测试，并执行与当前主分支修改叠加后的回归。应保留现有明确限制和全部负例，不把本次通过扩展成任意 selector、任意 actor 组合或全仓覆盖声明。
