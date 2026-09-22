# S0c 编译器工作副本隔离：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可以实施。** 已完整阅读 [S0c 方案](middle-ir-source-snapshot-isolation-design-20260922-cn.md)，核对 `capture_kernel_ir`、`CapturedKernelIR.verify` 和 prepare 验证调用。

## 根因核对

当前 capture 在 lowering 前保存 source_json，但把同一个原 module 交给官方 lowering；原 source 对象的 live snapshot 在 lowering 后才保存。因此官方 pass 若修改共享的 Var/name 对象，会出现“调用前 source artifact 与调用后原 source live snapshot 不同”，即使调用方没有改输入。

主 session 保存件的 975 节点、一处 tx→thread_binding 差异及独立工作副本实验，与这一对象别名路径吻合。本独立审阅没有重复官方 lowering 实验。

## 批准边界

- 在 source_json 保存后，对完整 IRModule 做 save/load 得到 compiler-only 工作对象，只将它传给同一次 `lower_to_host_device_ir`。
- 公开 source_module/source_prim_func 仍是原对象；source artifact 不被替换为 lowering 后版本。
- 完整 module attrs、内部对象关系及函数定义由整个模块序列化保留，不改成单独复制函数或拼一个丢属性的新模块；既有单根准入不变。
- middle checkpoint、host/device 和编译配置仍来自同一 lowering 调用，不改变 tap、编译 pass 或跨层归属。
- `verify` 的精确 JSON、摘要、原对象、middle normalization、host/device association 校验都保留。不用 structural_equal 掩盖实际变化；原注释中 layout-map free-variable 的 roundtrip 比较限制不构成放松校验的理由。

这是输入与编译器工作对象的生命周期隔离，不是更换模型输入层或增加 fallback。

## 最小验收

方案中检查工作对象独立、调用前 JSON 一致、原 PrimFunc/module 不变、包装器替换工作函数不影响原对象，均必要且足够。应覆盖成功与 middle 后失败的已有 capture 路径，并保留现有篡改 snapshot/artifact 的拒绝反例。

NSA selected 原参数需走 prepare/profile 记录下一终态；推进到下游仍不算 complete。四 examples、capture、checkpoint、optional-device 回归沿用原参数与完整性合同。

主 session 当前报告固定 54 项累计 21 complete（另有 DeltaNet-fwd-state、GLA-fwd-state 完成）。本方案审阅本身不增加完成数，不承诺 latency 精度。

本次只写设计审阅，未改产品、未执行 lowering/GPU/NCU/CUPTI，未提交或推送。实施后独立代码审阅。
