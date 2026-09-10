# 大参数补充测例与离线汇总复审

审阅者：独立 session `review_tools_bridge`。
范围：新增 attention/grouped/paged/remaining 测例、选择器的补充测例保留规则、离线汇总。
没有修改或运行 GPU 批次；不是全仓扫描完成验收。

## 结论

**PASS，限于本轮按固定采集条件扫描并诚实报告。**
审阅者独立运行 `tests/test_large_tileops_bridge.py` 和
`tests/test_tileops_cupti_validation.py`，53 项通过。

确认：新增测例准备/参考未先调用其他 TileOps Kernel；分页容量随长度扩展；
FP8 参考的旧缓存反量化、新 KV 精度与 pinned 源码匹配；grouped 每 expert 的 M/N/K 不小于 8192；
显式补充测例不因同类去重而丢失；scope notes 只用于报告。

## 发现和处理

1. 原离线汇总仅数三条有效记录，没有核对三个不同 session。
   已修正为整数身份 1/2/3 均不同，重复记录不会产生正式误差，并加入反例测试。
   此修改不改变模型预测或采集样本。
2. 现有捕获器要求返回非 None，可能拒绝合法原地写入接口。
   本轮保持运行中的捕获器不变，准确记录为桥接限制；独立审阅接受这种处置，
   不把该接口能力判为已实现。

## 最终报告必须保留的限制

- `None` 返回导致的捕获拒绝不是 kernel 数值错误，不参与有效误差统计。
- RoPE append 的此类失败尚未实测发生；GQA backward 的实际 JIT 返回值仍未验证。
- 217 项测例、203 类已观察或有候选，不等于成功计时或精度通过。
- 保留全仓 226 类分母，以及 23 类共享基类/多程序 wrapper 的源码说明。
- 多程序 wrapper 内部 GPU 程序尚未逐个建立独立测例，不宣称全仓全部 GPU 程序已经测量。

原始进度与处置记录见[扫描记录第 8 节](tileops-large-only-reviewed-progress-20260909-cn.md)。
