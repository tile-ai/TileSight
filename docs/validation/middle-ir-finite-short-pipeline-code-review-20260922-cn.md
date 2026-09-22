# S4a-2 短循环有限图：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现阻断项。** 对照 [设计审阅](../plans/middle-ir-finite-short-pipeline-design-review-20260922-cn.md)，本轮产品增量仅两个 enum 值及两个原失败点的 typed 化。

## 关键检查

- `_coordinate_alignment` 原“不存在唯一重复异步轴”检测改为 `NO_UNIQUE_REPEATED_ASYNC_AXIS`，条件未扩大或隐藏其它异常。
- fold 原“不足两个完整窗口”检测改为 `INSUFFICIENT_PERIODIC_WINDOWS`，计算 first/last/verified 窗口的逻辑未改。
- fold 入口 complete access proof、摘要校验不变；正式投影的完整同步准入不变。
- 缺全轮 barrier 映射和足够窗口条件下内部平移失败仍为普通拒绝，现有负例保留。
- 没有更改 native 消费者、Work、节点/依赖或成本；新增 reason 复用已有有限图路径，不产生周期 II。

## 独立验证

设置 `PYTHONPATH=src;runtime/src`：

```text
python -m pytest -q tests/test_source_pipeline_periodic.py tests/test_periodic_slot_streams.py tests/test_source_pipeline_classes.py --tb=short
```

**40 passed，1.27 秒，无跳过。** 新测试覆盖所有 typed 原因、多个非嵌套轴、不完整 access proof 优先拒绝；现有 classes 参数化涵盖新 enum 的 typed 与同文本普通 ValueError 区别。

主 session 报告 183 的 periodic/slots/classes/finite 合同 **51/51 passed，2.23 秒**。四个真实 case 的 `s4a-four-r1` 当时仍运行中，本次不提前计为正式 complete；真实结果应另列 latency、finite scope、II=None 和耗时。

仅新增审阅记录，未改产品/测试，未执行 GPU、NCU 或 CUPTI，未提交或推送。

## 正式四项补证

主 session 随后报告 `s4a-four-r1` 已全部完成：Conv1D pointwise、GDN dense group start scan、Mamba chunk-state、Mamba chunk-scan 均从原始 kernel 走完整模型入口得到正式 complete。四项不再处于运行中状态。

主线固定 54 项此时累计 **19 complete**。这是功能覆盖统计，不承诺预测精度或最优 periodic II；本审阅未独立重复远端 profile。
