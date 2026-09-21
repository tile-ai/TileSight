# R4 整数除法区间：实施与验证

日期：2026-09-21。依据[修复方案](../plans/middle-device-failure-remediation-plan-20260921-cn.md)、[分组设计审阅](../plans/middle-device-failure-remediation-design-review-20260921-cn.md)。代码审阅见 [R4 限定 CODE PASS](../plans/middle-device-failure-remediation-r4-code-review-20260921-cn.md)。未提交、未推送。

## 改动

只在现有 WorkloadValueResolver 中补整数 `div` 的区间传播；不修改 IR、同步、DAG、驻留和 TileSight 成本。

- 支持域：int/uint 的 8、16、32、64 位标量；有限整数端点与正整数常量除数，均在 dtype 范围内。
- 正除数下按向零截断分别求两个端点；不使用浮点转换，不将 div 等同 floordiv。
- 新区间规则不扩展浮点、向量、未知/负/零除数；原有精确求值分支不变。
- 继续保存原表达式、数量证明与输入来源；95 等松上界不是逐轮真实工作量。

## 验证

| 验证 | 结果 | 边界 |
|---|---|---|
| 本地新反例及既有 values/context 四模块 | 60 passed、3 skipped，5.00 秒 | 本地缺依赖的 3 项不算通过 |
| 183 同一四模块 | 63 passed，6.51 秒 | CPU TileLang；补齐本地跳过项，无 GPU |
| 独立审阅者整数枚举 oracle | 7,040 个区间与 6 个边界通过 | 纯 Python，无编译器 |
| prepare → ContextualLoopBounds | 松上界95；实际1+64或32+33，均65 | 聚焦数量与消费者的集成测试，不冒充完整流水 |
| 原根/数量证明/摘要保护 | 删除记录、改变表达式和旧摘要均拒绝 | 复用现有上下文合同 |
| 真实 persistent causal 原失败例 | 完整 Prepared，45.632 秒 | 未运行 TileSight latency，不宣称端到端 complete |

真实 case：`unmapped-gqa-ws-persistent-causal-8192`，原失败为 values_work 阶段 `SOURCE_VALUE_UNSUPPORTED`，required_inputs 为空。修复后 lowering 于3.247秒开始、semantic_graph 于10.478秒开始、values_work 于26.411秒开始，最终准备于45.632秒完成。三处相关循环保留95/maximum_workload 与原表达式，继续交给上下文分析求逐次精确数量。

这里的阶段时间是从进程内分析开始计的累计进度标记，不是各阶段独立耗时，也不是 GPU latency。

## 原始证据和源码边界

远端隔离目录：`/home/ang.gao/r4-division-20260921-ROnIlZ`，复制 manifest 末版 src/tests/tools/runtime 后仅覆盖 resolver 与新增测试；不包含并行进行的 R1 遍历修复。

- `r4-targeted.xml` 与 `r4-causal-preparation.log`，本地副本在 `C:/Users/AG/AppData/Local/Temp/`。
- 只读重放脚本 `tools/probe_r4_division.py` 保存在独立 copy-origin 实验 checkout，不是正式产品入口；仅允许已审计的该工厂，调用 prepare 后即结束。
- Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`；TileLang v0.1.12；TileSight 固定 `7dd2179f0e8f89039cd1296b184750cde759fa5d`。
- `CUDA_VISIBLE_DEVICES=''`，`V2P_NUM_SMS=132`，无 codegen/NVCC/GPU/CUPTI/NCU；命令有180秒超时。

本结果不关闭整个 F07/R4：grouped GEMM 尚未复核；后续 native 周期分析与非均匀组合是否完整仍需单列，不以准备成功代替延迟成功。
