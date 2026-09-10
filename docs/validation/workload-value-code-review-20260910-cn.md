# 工作量相关值分析：独立代码审阅（2026-09-10）

审阅基于[实施方案 v0.2](../workload-value-analysis-implementation-plan-cn.md)及[独立设计审阅](workload-value-design-review-20260910-cn.md)。本轮实现边界用 `artifacts/workload-values-20260910/before-src-tests.tar.gz` 区分；没有将仓库其他未提交修改算成本轮改动。已检查适用 AGENTS.md，未发现额外要求。

本审阅只读实现，唯一文档写入为本文；未运行 GPU、CUPTI、全仓 TIR 提取或全仓扫描。局部 CPU 反例复现和测试结果在下文单独记录。真实 TileLang、正式模型与 wheel 证据由实施方生成，最终结论前复核归档。

## 1. 实际审阅范围

核对新增 `workload_values.py`、`source_value_analysis.py`，以及本轮修改的 `semantic_extractor.py`、`source_profile.py`、`source_regions.py`、`source_semantics.py`、`source_work.py`、`source_cli.py`、`source_report_view.py` 和 `tests/test_workload_values.py`。对现有 `source_dag.py`、`schedule_resolver.py`、`periodic_projector.py`、`lowering/work.py`、H200 `native.py` 的消费接口作定点检查。

没有要求任意程序仿真、通用 memory-SSA、通用 persistent 识别或全仓名称轴迁移。关注本轮已承诺的身份绑定、位置相关状态读取、必要数量投影、统一外部条件、错误与报告消费。

## 2. 审阅发现及修订

| 项目 | 审阅中发现的最小问题 | 修订与复核 |
| --- | --- | --- |
| R1 外部参数身份 | 两个同名 scalar 参数的 `parameter_index` 不同，输入 `n=7` 曾被接受并同时绑定为 7。 | 名称注册表保留候选身份集合，拒绝歧义；resolver 使用参数位置或 shape 来源位置身份。增加重名外部参数和构造参数反例。 |
| R2 控制读取位置 | `if lengths[0]>0: lengths[0]=0; work` 的未知入口条件，曾在 work 位置重新读取已清零状态，错误禁用 work。审阅方本地复现了 `unknown → False`。 | 控制条件回到 `control.region_id` 求值，不能使用被保护操作的位置重新读取。增加对应反例。 |
| R3 状态前驱 | `buf[0]=7; if False: buf[0]=0; read` 曾返回未知；RMW/atomic 的 value_root 也可能被误当覆盖赋值。 | 确定不执行的写入不作为前驱；只有直接 write 可作为精确覆盖赋值，RMW/atomic 保留未知。追溯证据补读/写 access 与 operation。 |
| R4 primitive 数量身份 | 动态 copy/fill 的 primitive axis 没有 extent 表达式引用，给出 count 后仍可能报缺身份；操作轴原本统一在 root 查询。 | primitive axis 关联目标访问及对应维度表达式，并携带查询位置。新增动态 copy 测试，要求 domain 与两个 access 均为 12，读写各 48B。 |
| R5 数值与输入合同 | Mod 与 FloorMod 曾共用 Python `%`；整数 scalar 接受浮点输入；运行时 metadata 未检查静态 shape/dtype 冲突。 | 分开截断余数与 floor 余数；整数 scalar 非整数值拒绝；正式入口增加运行时 shape/dtype 校验。分别验证 `-5 mod 3=-2`、`floormod=1` 及输入错误路径。 |
| R6 整体互斥分支 | 只读外部 `flag[0]` 控制的互斥工作，未知时可能走原 runtime predicate 路径，把两侧串行相加。 | 对可证明统一的只读外部 selector 收集必要输入，缺失时报错，给出值后只消费所选侧；不能把有线程/循环轴依赖的条件误作统一 selector。 |
| R7 公共错误与重放 | 新 `--input-values` JSON 解析错误可能被旧 CLI 包装成通用失败；输入描述浅拷贝可能使报告与模型输入受调用者后续列表修改影响。 | 新选项解析失败转为 SOURCE_INPUT_INVALID；规范输入描述复制 shape/values，model root 从独立快照构造，调用者后续修改不影响记录。输入快照、补值后仍未支持、CLI 错误与 selected 报告测试均已独立通过。 |
| R8 验证桥接的 ABI | 运行时 metadata 校验发现旧 `tools/large_tileops_scan_worker.py` 直接把 wrapper.forward 的 `call_args` 当作 PrimFunc ABI 参数。TopK PrimFunc 中间有输出 buffer，二者顺序并无映射证明。 | 接受移除扫描桥接的未证明 runtime_arguments 传递，记录 wrapper ABI 未映射，保留原 recipe/参数 metadata 与构造标量；正式 API 继续接受正确 PrimFunc ABI 参数并严格校验。不能引入 TopK 特判或按形状猜位置。 |

R1–R8 已结合最终代码、局部测试和归档复核关闭。R6 的统一条件证明检查整个条件依赖闭包中的轴、unknown 和 effect，避免将 `flag[0] > tx` 当成整体选择。上述问题均有本轮合同或实际消费依据，不是要求扩展到任意算法执行。

R8 已由审阅方定点核对桥接源码：参数记录和 provider 解析并不构成调用 ABI 的位置证明。这是验证输入来源的必要修正，不是放松或绕过 API 校验。最终 TopK 前后差异必须区分去除错误 metadata 桥接与数量上界策略的影响，不能把所有变化笼统归因于 cap。该工具改动单独列出，不伪称包含在只覆盖 src/tests 的 before 归档中。

## 3. 正式消费与原始事实

正式 profile 在建原 SourceDAG 后准备数量投影，保留 `original_source_dag`，并记录原/模型 digest、输入描述及数量 resolution。派生路径清除旧 `resolved_schedule`，用原 resolver 重建并重新计算 assessment、periodic readiness；Work、region、native 接收派生 source。

投影保留 operation 与表达式树，不因已知输入内容删除实际 load/arithmetic 成本。循环上界作为模型数量记录，不能解释成内部 state 的实际值。现有 TopK 的外层最多四轮及 `min(state,4096)` 得到的内层最多四轮属于此策略；审阅不据此声称候选数始终等于外部 1024 或内部 cap 4096。

`_declared_uniform_buffer_value` 名称猜测已从正式绑定入口退出。正式 model root 带值分析版本标记，`source_work` 不再注入 buffer→名称值或单次循环→0；`source_semantics` 使用统一 resolver。旧未版本化 bundle/显式低层接口仍保留历史表达式兼容分支，应作为遗留边界披露，不能作为正式 profile 的后门。本轮不以全面删除旧接口为验收前提。

默认场景时间使用实际 `periodic_worst_order`，选中 scenario ID 从完整官方 scenario 结果取最大；原上下界和 best/worst 字段保持原义。报告视图根据 `selected_order` 读取同一完整结果并校验 seconds 一致，没有按每资源最大值重新拼接结果。

## 4. 验证证据

审阅方最终在本地执行 `C:\Python314\python.exe -m pytest tests/test_workload_values.py tests/test_source_report_rendering.py -q`：**25 passed、3 skipped**。跳过项依赖本地不存在的 TileLang，不计作真实 TIR 成功证据。早期另用局部事实构造复现 R1–R3 的原问题，未修改实现文件。

审阅方独立读取 `artifacts/workload-values-20260910/final-v2` 五份 reference 的 original_bundle，重新调用 `prepare_source_values`，与捕获的 value_analysis 及完整模型 bundle 比较公共 JSON 表示：**5/5 数量记录一致，5/5 完整模型 bundle 一致**。这一步重新求值、投影及 resolve，未直接复用已经替换的数量树。复核 `quantity-replay-r3/manifest.json` 的五例 quantity/native/periodic 三项均为 true；r2 的 Python tuple 与 JSON list 直接比较问题已由工具公共 JSON 比较修正，r3 为最终证据。

已读取 `final-tests.log`：183 环境相关主矩阵 **66 passed、7 skipped**；跳过为 1 个该 TileLang 版本不提供的 LetStmt 和 6 个测试未找到官方源码的 optional 项。`final-environment.json` 记录 Python 3.12.13、TileLang 0.1.12、TileOps revision `95ba6cae78856ec2f610535fde3d44df198d39e8`、官方 TileSight revision `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，两个上游 tracked status 为空。

审阅方将 `baseline-reference.tar.gz` 与 final-v2、extra-controls-r2 的正式 profile 逐项比较。单位为微秒：

| 代表 | 冻结对照 | 本轮正式结果 | 核对 |
| --- | ---: | ---: | --- |
| GEMM 方阵 | 2417.244441 | 2417.244441 | 原始 seconds 完全相同 |
| GEMM 16384×4096×8192 | 2417.244441 | 2417.244441 | 原始 seconds 完全相同 |
| GQA | 563.404612 | 563.404612 | 原始 seconds 完全相同 |
| MHA b1/h16/s16384/d64 | 3385.087099 | 3385.087099 | 原始 seconds 完全相同 |
| ReLU | 75.163833 | 75.163833 | 原始 seconds 完全相同 |
| Reduce | 1.369394 | 1.369394 | 原始 seconds 完全相同 |
| TopK | 541.911276 | 3246.727717 | 显式 starts=0、ends=1024；上界策略及桥接修正需保留说明 |

七例最终状态均 complete。TopK 输入只绑定 starts、ends 的实际参数 buffer，保留外层/内层数量上界策略；没有提交内部候选 state，也没有索取 index_score 内容。此验收不承诺 TopK 相对 CUPTI 的误差界。

已核对 `public-missing.json` 为 SOURCE_INPUT_REQUIRED、required_inputs=count 且没有 latency；`public-complete.json` 补输入后 complete。HTML 与表格产物存在，公开 JSON 与 `public-tables/report.json` 完全相同。局部报告测试验证 selected_order 使用完整较重场景结果。

审阅方独立计算 wheel SHA256 为 `34f6b3ed1f24f68b15713fbb1afb45581fb42928c19f3f16bba851776d9adb03`，并逐字节比较其中 **159 个包文件** 与当前 src，零差异；又核对 `artifacts/workload-values-20260910/venv/Lib/site-packages` 隔离安装中的同一 159 文件，无缺失、零差异。包路径为 `artifacts/workload-values-20260910/dist/tilesight_for_tilelang-0.3.0-py3-none-any.whl`。

补测缓存合同存在一项已知失败：`test_cache_projection_contracts.py:1164` 的 optional compilation `observed=[]`。审阅方读取 before-cache-tests.log 与 final-cache-tests.log，二者均为同一断言、**1 failed、20 passed、2 subtests passed**；这是本轮前快照在相同环境也存在的失败，不能计为本轮新增回归，也不能写成全部测试通过。本轮未顺手修改旧编译入口。

## 5. 最终状态

**CODE PASS。** 本轮代码、交付证据和[实施报告](workload-value-analysis-20260910-cn.md)已独立复核，R1–R8 均已关闭，未发现约定范围内剩余阻断项。

已核对[机器清单](../manifests/workload-value-validation-20260910.json)的七例 reference SHA256 与实际产物、最终 latency 和 r3 重放记录；[原始归档](../manifests/workload-value-validation-20260910.tar.gz)实际 SHA256 为 `f5b8d71464a1cee5e08169b59bdd05f0fe86eea37e29bb83cdf450ee2dbb959f`，与报告一致。另独立比较最终 GEMM/GQA/ReLU/Reduce 的完整 `tilesight_periodic` 和 `tilesight_native_latency` 与旧 `replay-reviewed-r3`，四例两项均完全相同，不仅是最终时间相同。汇总工具只读取既有证据；重放工具从 original bundle 与输入快照重新推导数量，以公共 JSON 表示严格比较，未放宽为容差或忽略字段。

此结论限于已约定的 workload 数量分析、正式入口与代表回归，不承诺任意状态程序解释、全仓测试全绿或 TopK 对 CUPTI 的准确率。既有缓存 optional compilation 失败、环境跳过项、历史未版本化低层兼容路径，以及 TopK 最大工作量和 wrapper ABI 修正的归因边界均已在实施报告中如实披露，不构成本轮新增阻断。
