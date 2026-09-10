# 成本参数与非周期多 CTA 组合：独立设计审阅

日期：2026-09-09。审阅对象：[系统修改方案](../source-cost-policy-residency-plan-cn.md) v0.2。

## 审阅结论

**DESIGN PASS：v0.2 可以开始实施。** 外部参数绑定已通过 `specialization_digest` 纳入可复用 analysis context 的身份校验，容量及分配假设进入 context digest；本轮设计阻塞项均已解决。

本次是独立设计审阅，不是实施验收，也不声称已经证明新的十三点结果全部达标。未修改生产代码。

## 已核对的实现和证据

- `memory_costs.py::_phase_memory_timing` 未显式传入 `make_op_group.max_util`。
- `operation_costs.py::_bind_operation` 从该访存 helper 的函数签名读取利用率，再用于计算资源。
- `native.py::model_source_native_latency` 当前将驻留数设为 1；多个 launch builder 也写入 `residency=1`。实现必须同时修改实际使用的 launch 与 options，不能只修改报告字段。
- `native.py` 与 `periodic.py` 存在多个成本重新绑定调用，必须传递同一上下文。
- [Sum/ReLU 诊断](source-sum-then-relu-diagnosis-20260909-cn.md)区分了工作量计数、参数试算和正式结果。
- 六点旧基线已有源文件散列及原始报告，不能用工作树 HEAD 冒充当前代码身份。

## v0.1 未通过的原因

第一，所有共享声明相加是给定假设下的预算，不能称为真实 occupancy 的严格上界。内存预算偏大可能使算出的驻留数偏小；别名、编译器复用及隐藏分配还会改变实际结果。

第二，全局把 memory 利用率改成 1.0 的只读预检违反了原有精度保护：8192³ GEMM 预测从约 2.417244 ms 变成 2.176581 ms；MHA 8K 从约 0.851599 ms 变成 0.811532 ms。不能以改善 Sum/ReLU 为由接受这些退化。

v0.1 不得实施。预检失败应保留为方案选择证据，而不是覆盖原正式基线。

## v0.2 接受的修改

### 参数按分析方法集中管理

现有 serial/periodic/persistent 保留显式 0.9/0.9；新接入且结构适用的非周期多 CTA 资源下界使用 memory=1.0、compute=0.9。

这不是声称不同 kernel 具有不同实测带宽，而是公开区分两种估计方法的假设。选择只能由结构和源码预算决定，不得按名称、类别、CUPTI 或误差选择政策。

### 选择在成本之前完成

同一个 `SourceAnalysisContext` 贯穿 operation、memory、periodic 和 native，包括重新绑定。成本缺失时保留已选政策并报告 incomplete，不能换一套参数重新尝试。

除 semantic 和结构摘要外，context 还必须覆盖影响分析的外部绑定；否则同一个 IR 的不同特化可能错误复用驻留预算。无需建立新的缓存或注册框架，只需稳定摘要与输入一致性检查。

### 源码预算不冒充真实驻留

`source_budget_limit`、`complete_source_budget` 和明确的 allocation policy 表述正确。未知 alias/分配关系返回 unavailable；保守总和超容量也不能直接断言 kernel 非法。预算不推断寄存器、编译器 padding 或复用。

仅符合全部结构条件且预算大于 1 时调用官方 `resource_bound`。unsupported periodic 不能因调度失败被误选为无周期结构。LaunchIR 与 NativeModelOptions 使用同一个选定驻留数。

### 不回退要求足够明确

十三点矩阵覆盖两点稳定 GEMM、四点 MHA/GQA、一个无稳定 CUPTI 的大 GEMM、两点 Add、四点 Sum/ReLU。

六个原稳定点除保留树、Work、phase 和依赖外，还要求 phase Timing、II、kernel latency 在相对容差 1e-12、绝对容差 1e-15 秒内不变。这比“依然小于 10%”更能落实用户要求。无稳定 CUPTI 的点仅验证模型完整性。

Sum/ReLU 四点要求分别达到 10%，不能只看平均值；Add 不允许退化。保留已有失败与 skip，不修改 expected 使测试通过。

## 实施审阅时重点核对

1. context 的政策、参数身份与容量/分配假设进入稳定 JSON 和 digest；全部 binder 使用一致输入。
2. 真正提交给 TileSight 的 launch、options、Timing 与报告一致；同资源 owner 不重复。
3. 结构选择覆盖预算 1/2/7/8、未知别名、符号预算、unsupported periodic 和 warp specialization，不包含 kernel-family 分支。
4. 六点数值保护、十三点完整结果及 wheel 隔离安装都有可追溯证据。

不要求在本轮增加实际 occupancy、可构造最优调度或更精细内存模型；这些继续作为明确的待解决问题。
