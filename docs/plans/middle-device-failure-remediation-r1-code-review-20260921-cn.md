# R1 出现位置索引：独立代码审阅

日期：2026-09-21。最终结论：**R1 限定 CODE PASS；源码、末版定向测试、14 个 F03 语义重放、四个代表用例及安装回归证据已闭合，未发现阻断。** 这不是全部失败类别或全部 kernel complete 的批准。

范围限于 `model/frontend/occurrence.py`、`census.py`、`semantic.py`、`model/semantics/extract.py` 及 `tests/test_occurrence_index.py`。manifest 和 R4 不计入本次实现改动。依据 [分组设计审阅](middle-device-failure-remediation-design-review-20260921-cn.md)，不扩大到既有全局 stable_id 跨进程重构、未知 intrinsic 注册或同步支持。

## 源码核查

- `typed_visitor` 在单一位置读取当前 TVM 已登记 typed 方法，分别包装默认索引访问器和现有语义访问器；每个 wrapper 调用原方法一次，由 TVM 默认实现递归枚举字段。没有把已证实只见根节点的公共 hook 当作递归拦截，也没有复制 TIR 子字段语法表。
- `ObjectIdentity` 以 hash 分桶，桶内必须 same_as。持有对象引用，未采用 Python wrapper id、结构相等或裸 hash 作为最终对象身份；公开表达式编号按索引发现顺序生成，不序列化指针。
- 索引保留每个语句位置及紧凑表达式对象/直接引用边。census 与 extractor 接收同一次构建的索引；extractor 用父语句局部序号生成位置，再同索引对象进行 same_as 核对，不再按类型消耗全局队列。
- 语义表达式处理保留现有算法，独立传递 statement occurrence 与 expression_use。复读末版已覆盖 BufferStore value/index、嵌套 Call 参数槽、control token、For min/extent、Attr value、buffer shape、barrier 初始化及 tileop region 角色。`_record_call` 的键包含对象身份、语句位置和使用路径，分别保留共享节点的多次使用；payload conservation 校验未移除。
- 原变量定义/分支与循环作用域处理保留，不引入 CSE；新增语义 FactSource 使用 extractor version 2。旧 stable_id 锚规则继续保留。未知/派生表达式没有借此次索引修复获得新的语义注册。
- `require_bounded_expression_uses(10000)` 在紧凑 DAG 上饱和计数，每个 statement 只连接本语句的直接表达式引用；父子 statement 不作为此引用图的边，故不是全 kernel 或实际循环次数上限。索引仍保留重复 operand slot，不能借去重低估使用次数。预检不承诺替代所有既有解释器资源边界。

## 测试与闭合证据

已读取新增测试：相同语句对象复用、相同内容独立对象、共享 BufferStore/Call/load、if 两支和循环不展开、跨 wrapper same_as、hash 碰撞、嵌套调用和重复参数、value/index 分离、变量重绑定和分支恢复、共享 effectful extern、不匹配 payload 拒绝、紧凑 DAG 及超限拒绝、JSON 往返和冷进程有效内容比较。冷进程测试只排除已知旧 stable_id 字段，保留新位置/使用来源及其他有效事实，符合定案范围。

已复读末版补充：10001 个小 Evaluate 的索引包含 10002 个语句位置且通过预检；原普通 extern 测试更名，并新增仅测试注册的 control surface，实际覆盖 control token 分支的共享 Call 参数。两项建议已关闭，没有因此改动产品语义。

审阅者通过只读 SSH 独立读取 `/home/ang.gao/r1-occurrence-20260921-fRF8zO/r1-unit-results.txt`：**133 passed / 13 skipped / 2 subtests passed，13.31 秒**；随后读取同目录 `r1-occurrence-final.txt`：**17 passed / 2 subtests passed，7.38 秒**。后者覆盖末版新增测试；前者不追认为覆盖之后才加入的测试。没有重跑上述集合，13 项 skip 不算通过。

审阅者独立读取远端 `r1-semantic-replay/results.json`，并与失败台账的 F03 case ID 对齐：应有 14 个、实际 14 个、全部 `semantic_built`，原 census 异常均消失；其中 13 个 assessment complete，`fp8-lightning-indexer` 仍为 `unresolved_dependency_order`。完整重放为 18/18 semantic built；额外三个 F06 仍 partial，grouped GEMM 语义 complete。此组只关闭语义阶段，未调用 native/GPU，不能把 remaining partial 改记成功。

四个代表用例的原始结果、比较脚本及 `r1-representative-comparison.json` 已独立读取。baseline 为 `/home/ang.gao/manifest-contracts-20260921-uwSfkN/manifest-fixed-representatives`，新结果为 R1 隔离目录内 `r1-fixed-representatives`。四例均 native complete、partial compute/access 均为 0；source、middle、normalized、host、device 五份 IR 及 latency 精确一致。

| 用例 | phase / dependency（前后相同） | latency 秒（前后精确相同） |
| --- | --- | --- |
| GELU | 3 / 2 | 0.00007123139047619047 |
| GEMM | 23 / 6 | 0.0023560859203220186 |
| GQA | 163 / 521 | 0.0008560179174004867 |
| Sum | 5 / 4 | 0.000036049199999999994 |

不能声称 bundle/native/profile 全文件逐字相同。审阅者另以只读脚本递归比较四例完整 profile 的所有叶子，而非仅信任比较脚本的前 12 个差异示例；分别得到 214 / 341 / 2287 / 98 个变化叶子。变化仅限 stable_id、source_ref、extractor_version、新 expression_use/expression_object/statement_occurrence_id、occurrence 引用、operation_signature/schedule_id、摘要及 capture 耗时；上述类别之外差异均为 0。既有 stable_id 跨进程不确定性已在 manifest baseline 阶段证实，不误记为 R1 新回退；新索引与有效语义的冷进程合同由末版测试独立覆盖。

联合 R1/R4 全套回归报告为 **1533 passed / 272 skipped / 280 subtests passed，325.55 秒**。审阅者独立读取 `C:/Users/AG/AppData/Local/Temp/r1-r4-full-tests.xml`，确认 `tests=2085`、`errors=0`、`failures=0`、`skipped=272`，与包含 subtests 的上述合计一致。跳过项不算通过，末版 R1 新增 17 项另由远端最终日志覆盖。

审阅者独立比对本地与远端四个 R1 产品文件的 SHA256 一致：

| 文件 | SHA256 |
| --- | --- |
| occurrence.py | `1bc0ded1a1d41084d2e439db32f83bdc63710f32c02f1814217935ed4088772a` |
| census.py | `6d378d4d13c545dac063f55befc566d357110cc9e34c313b2cdc38f27d0e927d` |
| semantic.py | `f8fb36780254a5a6f6183a02e32ae1d9b013c01cd4958b0f2c3f80f8a73a2a39` |
| extract.py | `dd54494c9088eaed3b4bd3c8a1e2fa7a8e3c711ecdd67c0cb145c13048d48516` |

已独立核对交付 wheel SHA256 为 `831dacecacea3adc68874f2dfe236a1f6fd9032a7066f9424683043162e623ae`；在主 session 已建立的独立 venv 中只读重验 `pip check` 无缺损依赖，并以 `python -I` 冷导入 occurrence、central analysis/codec 与 runtime CLI；未导入 tilelang/tvm/torch/tilesight。此安装检查不等同于运行所有可选后端。

## 保留边界与交付判断

既有 unknown Let/未解读 Call 的潜在覆盖缺口未发现本轮新增反例，不在缺乏证据时改动 disposition ownership 或添加另一套语义解释；其能力边界单独记录，不能因此放松已有 partial 判定。F02 多 launch、F06 跨线程组写入与剩余类别不由本结论批准；fp8-lightning-indexer 的依赖顺序问题亦未解决。没有要求新增 device 同步或泛化代数/解释器重构。

本审阅仅修改审阅文档；未修改产品或测试、未运行 GPU/NVCC、未重新运行模型。上述只读证据核查与安装诊断足以关闭本次 R1 范围，不宣称 runtime 实测或全部 kernel 恢复。
