# S0c：隔离编译器工作对象与源快照

2026-09-22，主会话方案，待独立审阅。

## 实证

NSA selected 越过 S0b 后，正式 prepare 在 capture.verify 报
`artifact differs from module snapshot: source`。源码快照在 lowering 前采集，
live source snapshot 在 lowering 后采集。两份 JSON 都为 975 节点，唯一差异是
第 227 项 ffi.String 从 `tx` 变成 `thread_binding`；不是用户更改输入。
原始模块与 lowering 之后 live 模块结构等价，但源对象被编译器改写了名称。

只读实验把传给官方 lower_to_host_device_ir 的 module 改为 save/load 独立副本：
原始 PrimFunc JSON 完全保持，capture.verify 通过。实验未改产品、测例或校验规则。

## 最小改动

在 capture 入口创建 source_json 后，用 `tvm.ir.load_json(source_json)` 建立编译器
专用 module，并只把这个副本交给官方 lowering。公开 source_module/source_prim_func
仍是用户输入对象；middle/host/device 仍从同一次编译器调用采集。

不重写 source artifact 为变动后的对象，不放松任何对象或摘要验证，不修改编译 pass，
不使用结构相等代替 capture 的完整性检验。保留 module 属性和全体定义；现有单根限制不变。
这里的复制是对象生命周期边界，不是新的语义 tap 或跨层猜测规则。

## 验收

- 测试以官方 lowering 包装器确认收到的是独立对象，其 JSON 与调用前模块一致；
  原始 source PrimFunc 与模块在整个 prepare/profile 后保持不变。
- 包装器故意替换其工作模块函数，原始对象不被改写；现有 capture mutation 反例仍拒绝。
- NSA selected 原参数正式 prepare/profile；新推进到下游失败不算完整通过。
- 原 capture/optional-device/checkpoint 测试，四个公开 examples 最终回归。
- 不更改配置、输入值、成本或 kernel 源码；独立代码审阅后归档。
