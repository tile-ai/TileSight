# S0d 原生输入与源证据分离：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施。** 完整读取 [方案](middle-ir-source-evidence-ownership-design-20260922-cn.md)，对照此前 [S0c 回归评估](middle-ir-source-snapshot-isolation-revision-review-20260922-cn.md)，核对 capture.verify、公开 source 字段及仓库内 runtime 消费者。

## 接受的边界

三种复制失败由主会话固定环境探针记录：JSON 破坏 Layout placeholder 身份、DeepCopy 破坏全局 Op 身份、renew_defs 未处理注解 buffer。继续自制完整 IR copier 不属于本修复。原生输入交给官方 lowering 是合理的最小修正，但须接受并公开其输入可能被上游修改的事实。

- source JSON 在任何 lowering 前冻结；source_module 和其 source_prim_func 是独立的证据对象，后者从同一证据模块的根取得。它们不承诺可重新编译，也不承诺与调用者原对象 same_as。
- lowering 必须使用原生输入，不得使用证据 clone。成功和 late failure 均不能用原生对象事后状态覆盖源证据。
- 事前 JSON 与证据对象重序列化逐字一致，返回前检查；verify 对 source artifact/模块/根函数及其它各层快照的所有现有校验保持。未知自定义对象若不能满足证据 roundtrip，应报错，不放松校验。
- source JSON 的持久化含义仍是编译前源快照，没有改变。公开进程内对象身份/所有权承诺发生变化，应在 capture API 和结果 source 字段文档说明；不能延续旧“不修改调用者输入”的测试/说明。
- 再编译应通过 builder 重新取得原生输入，而非将 source evidence 作为 compiler input。middle/host/device 的来源和模型入口不变，不新增高层回退。

## 消费者核对

产品 source 对象的直接使用集中在 capture.py 完整性检查。工具 `validate_ncu_joint.py` 使用 `prepared.capture.source_prim_func` 提取参数 shape/dtype 等 input_specs，不直接编译它。实际运行工具经独立 driver 构造原生 prim 后调用 `compile_captured_source`。本次不需要为此替换 runtime 编译输入，也不能把 evidence clone 接入它。

## 实施验证

成功和 late failure 的受控输入修改必须可见，同时捕获源证据保持原文；source evidence 的 root/模块保持对应，篡改仍拒绝。带自定义 Layout 的原公开 GEMM、NSA selected 必须实证通过；四 examples 数字回归通过后才能恢复 S0 集成结论。旧 mutation/checkpoint/设备归属测试保持，不能只检查 save/load JSON 相同就再次宣称编译语义等价。

本次仅设计审阅，无产品修改。实施后独立代码审阅，正式验证前原 S0c CODE PASS 仍为撤回状态。
