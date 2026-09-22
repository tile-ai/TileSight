# generic 前置区域：独立代码审阅

日期：2026-09-22。审阅者：独立 session `progressive_s4_code_review`。
工作树：`tilesight-middle-ir-main-20260922`；基线：`e4f6097`。

## 结论

**本批限定 CODE / EVIDENCE PASS。** census 接线和元数据分类两项问题已闭合；
独立核对最终 111 项测试及四 examples 原始结果通过。没有宣称全部 54 项完成，
本批 11 个原失败测例仍全部 unsupported，其下一缺口保留。

初审后主会话新增真实 TIR 双嵌套前置循环测试：事件/phase 已生成 6 个唯一实例，
但既有 `cta_census.row` 仍将其当作静态 generic entry，报
`cta_census_nonentry_generic_work`。该真实失败保留，不能据下面的原限定测试宣称
计量通路已全部闭合。

已独立读取 `model/work/cta_census.py` 并批准有界补充：复用同一前置根选择器，
全部根在一次 generic `actor_walk` 生命周期中进入原 Census.walk；只将选中根实际
覆盖的 operation 从旧 entries 排除。原未覆盖单次入口兼容、交错/后置循环拒绝、
角色 state-only 与 Work 所有权保持。新增 census 差异已经复审，符合上述边界；
主会话报告真实双嵌套的 6 个 occurrence 与 phase_counts 对齐。不修改 fold。

随后主会话报告四 examples 中 GQA 从 complete 变为 unsupported，当前不得给批次
集成 PASS。独立静态核对发现需要检查的具体分类问题：选择器把所有 control_id 都
视为可执行，但 `tl.set_max_nreg` 的目录定义只有 control effect，默认 protocol 却
为 synchronous。前置部分线程条件中的该元数据若被 generic walk 发为动作，会触发
partial actor 拒绝；事件投影也会将 synchronous 标为 Work owner。应区分已登记的
同步控制与零 Work 元数据，继续保留 metadata 的零成本校验，不能简单丢掉全部 control
或按 GQA/函数名特判。

主会话真实探针随后确认 `unsupported_partial_actor_action:control:0001:synchronous`。
修复后的 `is_metadata_control` 只接受已登记 surface、token 类型、恰为 control 的
effect_set 及 synchronous 默认协议；选择器与 generic walk 共用该判断。未知 control
及真正同步控制不被跳过；coverage 仍要求 `requires_zero_work_metadata`。新增独立
元数据根和被选 sequence 内元数据两项测试通过，旧 actor token 路径未修改。
该有界修复已独立复审；最终正式 GQA 重放确认恢复，四例结果见末节。

完整读取本批合同及其独立 DESIGN PASS 后，审阅两份未提交产品差异
`model/graph/actor_execution.py`、`model/graph/synchronization.py`，以及
`tests/test_generic_prelude.py`。本审阅未修改产品或测试，没有执行 GPU、NVCC、
新模型扫描，也没有恢复已取消的 progressive 路线。

代码批准只覆盖前置根选择、一次 generic 执行、既有事件/Work 投影、线程前沿传递
及屏障边界限制。不是全部 54 项完成验收。本批 11 项真实重放和四个 public
examples 的非退化结果由主会话运行，审阅者核对记录，不能将同步改善当作新增 latency。

## 核对结果

| 项目 | 代码核对 |
|---|---|
| 前置根与覆盖 | 候选须仅由 generic 拥有，并经 `semantic_region_precedes` 证明先于全部 actor 片段。选中父根即停止下探，输出为按源码顺序排列的最大反链；不会靠 visited 消除选择器重复。 |
| 独立同步 control | operation 和 control 所属的可执行 phase 都进入所有权判断，TMA 与独立 arrive 不因分属两个根而漏掉。含未保留控制或时间循环的外层节点不会被跳过后无条件执行其叶子。 |
| 一次执行 | 多个前置根在同一次 `execute_actor` 内顺序 walk，共享 FiniteScalarState、frontier、pending transfer/group 及 arrival/wait 生命周期；结束检查不在根间清零。 |
| 线程入口 | full CTA 域与 actor 的 axis IDs 必须一致，actor 成员须为其子集；每个 actor 独立复制同一前置逐线程 frontier，而不是继承上一个 actor 的结束。 |
| issue 与 completion | 传递的是原执行器已经选择的事件端点；普通同步操作沿用 completion，异步提交/arrival 沿用 issue。不新增隐式全 CTA 完成等待。 |
| 屏障跨界 | 对实际执行的相同 barrier identity/slot 检查；仅接受前置 TMA/arrival 构成一代且贡献数吻合、角色侧各一次 parity0 wait。前置 wait、角色继续 arrival/提交、重复角色 wait 及 parity1 均不能借私有计数重置通过。其他 slot 不受此 cut 规则影响。 |
| 未完成异步组 | 既有 WGMMA、cp.async、TMA pending 检查保留，没有把切换角色当作隐式完成。 |
| Work 与迭代 | 继续复用原 walk 的时间循环坐标与空间乘数规则；新增路径不另建 Work 账本。已有 phase 实例通过原 coverage 完成函数处理，不再补一次入口工作。actor 私有 state-only 重放仍不产生 Work。 |
| 范围未扩大 | 没有删除 iteration coordinates、放宽 fold、增加宽泛异常捕获或修改成本公式。无前置根时，原 actor 路径沿用原行为。 |

前置有限循环的下游 `finite_instance_has_unaligned_time_axis` 可以仍然出现，
这是已审设计明确保留的下一缺口，不能把“同步与次数表达完整”写成“已经输出 latency”。
后置/交错 generic 工作仍须经既有 coverage 检查；若真实旧成功项退化，须逐项解释，
不能仅凭本 CODE PASS 放行。

## 独立本地验证

运行命令：

```text
PYTHONPATH=src;.;runtime/src
python -m pytest -q tests/test_generic_prelude.py tests/test_actor_execution_steps.py tests/test_source_synchronization.py tests/test_named_barrier_generations.py tests/test_source_finite_state.py
```

初审结果：60 passed，7 skipped，7.47 秒。census 与元数据修复后，同一命令最终为
**62 passed，7 skipped，7.62 秒**。跳过项保留，不计通过；本地没有据此
宣称完成需要 TileLang 环境的真实入口验证。

初版新增 7 项测试检查分开的 TMA/arrival 根、前置工作唯一 owner、同步/异步前沿向角色
独立扇出、单层/嵌套/零轮循环的实例数与坐标、zero-trip coverage、parity0→parity1
及前置 arrival→角色 parity1 的拒绝、后置区域与不可跳过外层时间循环。
旧 actor state、同步组和 named barrier 测试一并保持通过。

初期主会话远端记录为 60 passed、0 skipped、11.15 秒；不与本地及后续重复测试相加。

## 最终原始证据复核

审阅者通过只读 SSH 核对 `/home/ang.gao/middle-main-20260922-RX6Blh` 下的产物：

- `s1-prelude-contracts-final.xml`：111 tests、0 failures、0 errors、0 skipped，
  17.652 秒。包含最终真实 TIR outer=0/2、CTA census 与相关合同测试。
- `s1-prelude-public-r2/results.json`：四例 model_status 均 complete，正式子命令
  exit_code 均为 0。各自 `model/model.json` 的 kernel_body_latency 与既有公共基线相同。
- 本地及该远端的 actor_execution、synchronization、cta_census 和新增测试文件
  SHA256 逐项一致，与实施验证文档所列四个摘要一致。

| Example | 原始报告 seconds |
|---|---:|
| GEMM | 0.003302427094456787 |
| GQA | 0.0005168973663419235 |
| Sum | 0.00003662140952380952 |
| GELU | 0.00007123139047619047 |

真实 TIR 新测试直接验证前置写量为 `outer × 3 × 64 × 4` 字节，census 对输入 Work
乘实例次数的总量保持一致。另发现的两个线程分支叶仍采用全 CTA 乘数，属于原 Work
参与线程计量缺口；已明确与前置计量验收分开保留，不能称整个小例总访存量准确。

11 项重放下一问题为 6 项访问证明、5 项 barrier/重复轴对齐，实施文档已逐组记录；
7 个原缺 arrival 目标现在同步 complete，但全部 11 项仍未取得 latency。
在此次批准范围外，不通过删除坐标、放松依赖或改成本使它们强行完成。
