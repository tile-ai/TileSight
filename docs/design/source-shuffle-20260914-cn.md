# Warp shuffle语义接入

基线474b45b；状态：设计、实现、101真实TIR/冻结输入验证及独立代码审阅均通过。设计审阅见`source-shuffle-review-20260914-cn.md`，最终结果见[实施验证](../validation/source-shuffle-20260914-cn.md)。两个冻结输入bb0d1e2cad86a438、1fed117ec1aad93c的TIR SHA与原记录一致，均为同一GatedDeltaNet源码结构。本文不处理BMM/TopK依赖规则，也不读CUDA/二进制。

## 1. 已查明的结构

32线程CTA，两个lane共同处理一组数据，width=2。源TIR依次是：

1. 各lane完成64轮局部累加old_partial。
2. shfl_down(mask,value,1,2)将相邻lane结果送来，做组内求和。
3. k_rank==0的lane计算并写v_new。
4. shfl_sync(mask,v_new,v_lane*2,2)将组首lane结果广播到两lane。
5. 用广播结果更新状态，再各自做64轮累加out_partial。
6. 第二次shfl_down求和，k_rank==0写输出。

IR参数顺序是mask/value/source-or-delta/width；不是Python shfl_sync(value,srcLane,width,mask)的签名顺序。打印器显示的shfl_down_sync不一定是language模块公开函数，必须按Call.op.name匹配。

只读内存规则实验表明现有整组Phase图可以保存上述数据关系：32 phases、24 dependencies、2 carries；实验不是正式支持证据，不能只凭complete旗标验收。

## 2. 表示和边界

在集中shuffle规则表维护tl.shfl_sync（index）、tl.shfl_down_sync（down），并将已支持tl.shfl_xor_sync纳入同一合同。保持xor现有opcode不变。采用同一签名resolver供表达式、Evaluate、Call事实消费，不用核函数类别。

首轮支持32位float32/int32/uint32值、结果与value同型；mask为uint32字面量0xffffffff，width为1/2/4/8/16/32，源lane/delta为整数表达式。未知mask/width、错签名保持opaque，不假装完整支持任意活跃lane集合。表达式operand_ids完整保存四个参数，不能用CallOccurrence中只包含非字面量的argument_expr_ids恢复位置。

shuffle是线程组上的纯值变换，不是独立CTA存储barrier。沿用现有xor的pure_arithmetic表达式与cuda资源成本，不额外插入CTA同步phase，不建立逐thread成本模型。为避免把它误解为普通标量运算，在表达式来源及Work记录结构化collective信息：source call ID/identity、mode、mask、width、value和source参数expr ID、源层线程axis ID、scope=warp_subgroup，以及同步调用有效参与的源码假设。

lane选择语义保留为明确模式：index为当前width分组基址加srcLane模width；down为当前lane加delta，越出分组时取本lane；xor保留源intrinsic模式，不把它当reduction。每参与线程执行一次shuffle，每次调用只计一次，不再乘width。

## 3. 依赖怎么使用

当前DAG是整个线程组的Phase，而非每lane实例图。因此消费shuffle的Phase依赖输入值的生产Phase，广播需要等待条件生产分支完成。输入BufferLoad及其定义引用继续沿统一AccessUseIndex/SourceSemanticIndex建立依赖。不能因输入scope=local就切断这条跨lane取值链，不能把目标lane表达式当成额外张量访存。

阶段内保留collective成员与参数，整体Phase completion代表参与组的结果可用。既有私有工作消除按整buffer活跃性保留相关writer，不能增加逐lane删除；既有同operation纯表达式复用不能跨不同mask、width、source表达式或值版本。不会额外对每一条同步微指令估价。

成本仍用官方CUDA吞吐的一项issue-equivalent近似，非shuffle专用标定。在Work及binding.provenance说明；资源service不是通信的实测latency。若以后需要局部参与mask或跨actor细分，另行扩展，不在本轮假设已经支持。

## 4. 验收

- 单表签名测试：index/down/xor、四参数完整保留、错dtype/非full mask/未知width拒绝；所有参数在JSON往返后可恢复。
- 最小真实TIR：条件lane生产→广播→使用，证明DAG有生产到消费的依赖路径；two-lane累加→shuffle→输出。变更buffer/源lane/width不会被错误复用。
- 计数：32-thread一次shuffle=32 calls，而非2/1024；动态source表达式仅保留关系，不能要求输入tensor数据；独立循环重复因子只归属一次（N次循环内调用为32×N，循环外调用不乘N）。无显式thread变量的scalar_state输入同样由collective成员证明线程执行次数。
- 重放两个冻结输入，核对六步依赖，全部Work与官方成本可消费，取得有限完整时间；保存原SHA、config、collective参数、图和成本证据。
- 现有xor/collective、数学调用、有效访问与表达式复用回归，以及四个公开示例业务结果不变。TopK仍受C组依赖缺口影响，不把它计为本轮恢复。
- 完成后独立代码审阅。无新CUPTI精度验收，不改官方容量。
