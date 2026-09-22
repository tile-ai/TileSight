# S3c：纠正 copy wait 的计数范围

2026-09-22。主会话设计，独立会话确认下述限定范围 DESIGN PASS。

原 `gdn-dh-recurrence-bwd-tl-s8192` 的真实中间和device IR均出现wait(8)、wait(9)，
源IR无显式wait；现有CopyGroups硬编码0..7阻断了分析。
不得仅凭拒绝原因认定该kernel非法，也不能把WGMMA等待范围套用到copy。

[NVIDIA PTX说明](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all)
定义N为整数常量：只允许最近N个组仍pending，较早的组必须完成；本节未规定7为上界。
独立取证将补充LLVM/TVM的原始实现与测试依据。此修复不承诺所有整数在任意目标机器上
都能编译，也不运行NVCC；目标是忠实解释已取得的中间IR显式队列。

## 改动与保持项

- 在 `CopyGroups.wait` 及 synchronization 的显式 wait 参数入口一致移除未经支持的7上界，
  仍要求Python严格int且非负，bool拒绝。混合隐式copy路径只接受N=0的旧限制不变。
- 原 `max(0, pending_count-N)` 队列完成规则不变；N大于等于pending数不完成任何组。
- 未commit请求不能被wait完成；空commit占一个队列位置；wait不自动publication。
- 每actor独立队列、线程参与、compiler publication、访问冲突证明不变。
- 不修改WGMMA等待、kernel、配置、工作量、TileSight成本，不按case名称分支。

## 验收

CPU覆盖N=8/9/16及更大整数，pending少于/等于/多于N，有空commit，连续多次wait；
保留非整数/负数拒绝与未commit/pending访问冲突。原单元测试中8是错误的invalid例，
改为正例并记录理由，不删除该数值的监测。

固定环境运行S3b旧新publication、managed copy及同步回归。真实原gdn-dh测例走正式
prepare/profile；记录是否得到latency或新的具体阻断，不能只移除首个错误就计完成。
四examples与其他已成功项的同步逻辑不变。实施后独立CODE审阅。
