# H200 Runtime 测量任务入口

本文原先保存一份早期 NCU/CUPTI 派工草案，其中使用 NCU 作为主计时来源，并定义了旧的
`kernel-latency-observation/0.1`。这两项已经被后续设计取代，不能继续作为实现依据。

当前唯一有效的交换合同是：

- [Runtime 实测数据交换契约](../runtime-observation-contract-cn.md)

派工时应直接提供该契约、冻结的 measurement request、测试包和 H200 登录/设备选择规则。当前职责为：

1. CUPTI Activity 提供完整 GPU kernel 的正式时间；
2. NCU 提供完整 kernel 硬件计数器，并按 acquisition 单独记录 replay、cache 和 clock 条件；
3. Runtime 返回规范化 observation 和不可变原始文件；
4. 模型侧负责身份匹配、误差、phase 折算和合并报告；
5. Runtime 不负责识别模型 phase，也不把 NCU 聚合指标称为实测 phase 指标。

历史草案需要查阅时从 Git 历史恢复，不应在当前工作树中复制一套并行合同。
