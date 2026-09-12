# 全局访问与局部矩阵视图映射：独立设计审阅

审阅对象：[修复计划 v0.2](bmm-cache-access-mapping-20260912-cn.md)。

结论：**DESIGN PASS，可以按 B → C → D 实施。** v0.1 的一项必须修订已在 v0.2 解决。本记录是设计审阅，不代表实现或测试已经通过。

## 已解决的审阅意见：源和目标都可能带额外 singleton 选择

主线程冻结真实示例时确认：已有 WS GEMM 的 global source 为 `(128,64)`，copy destination 和 contraction operand 均为 `(1,128,64)`，额外维度来自 pipeline stage 选择。因而仅定义 source→destination 的单向删维不足，会把已有合法路径判为无法证明。

v0.2 已改为：source、copy destination、contraction operand 分别相对 contraction 的预期物理矩阵形状建立有序局部视图，再核验局部维度对应。各视图的外层 singleton 坐标只从局部形状中隔离，不从原始地址事实中删除。

v0.2 已明确 destination 与 operand 外层 stage 索引的兼容依据：相同表达式可采用，不同常量拒绝，不同符号表达式只在已有 resolved pipeline buffer 包含双方 access 和对应 producer/consumer phase 时采用，并明确记录没有重新证明运行时 stage 值相等。缺少关系时退出；局部矩阵起点和尺寸仍需验证。

此修改属于同一访问映射规则，不需要扩大为新的调度分析功能。复审认可其明确消费既有调度关系的边界；实现时应按上述三种 stage 情况加定向测试，不追加新调度推理。

## 核查依据

- `model/lowering/cache_projection.py` 的 `_global_source_for_operand` 当前只沿 copy 的 destination buffer 找 global source，未验证 destination 与 contraction operand 的访问范围；`_regular_contraction_projection` 随后直接比较全局 region shape 与二维 contraction tile。
- `_RegularContractionContradiction` 被单独捕获，不进入 generic projection。因此合法的 `(1,64,64) → (64,64)` 视图差异会阻断缓存分析。
- `BufferAccessFact` 已提供 buffer 身份、region shape、各维 index expression ID 和 enclosing axes；typed primitive arguments 已能关联 source、destination 和 operand access。这次修复可以局限在缓存投影，不需要新的 kernel 分类或重新抽取 CUDA。
- 官方 `TensorTileRegion` 将 tile geometry 与 `index_map` 分开；`Projection.key(coordinate)` 保留选定 work-grid 坐标，丢掉的坐标意味着复用。因此局部形状可以是二维，但变化的 batch 坐标不能从缓存键消失。
- 既有 generic projection 从原始地址表达式取得 block-axis dependencies，具备保留 batch 坐标的入口；三维 traversal 仍是带假设的通用近似，不等于精确 panel/swizzle 分析。

## 其余设计已认可

1. 采用 typed copy 的来源关系与局部区域验证，不是按名字识别 BMM，也不是无条件删除 size-1 维度。
2. 源到目标的有序维度嵌入保留目标中的合法 singleton；歧义不强选，extent > 1 不删除，显式变换不跨越。规则范围明确且足以覆盖本例。
3. “无法证明”和“事实矛盾”分开：前者可以尝试不依赖该矩阵解释的 generic，后者维持拒绝。不是单纯把异常改成可 fallback 来制造成功。
4. regular 仅在全部变化的全局坐标可表达时使用；batch > 1 通过保留原始坐标的 generic 或透明 fallback 处理，不新增三维 panel 功能。
5. 不改 Work、cost owner、occupancy、pipeline 或带宽；验收同时检查 payload、结构不变与四个代表性示例，能识别修复跨越边界造成的回退。

## 实施时应保持的具体含义

以下是计划已有要求的落地说明，不构成额外开发阶段：

- destination/operand “兼容”必须包括同 buffer、尺寸和起点关系，不能退化成只比较形状。表达式 ID 不同而等价性未知时，按无法证明处理即可，无需新建通用符号求解器。
- regular 的坐标覆盖检查要包含输入和输出访问，不仅检查 A/B。变化的外层坐标是否参与某次访问，由真实索引依赖决定；广播输入本来不依赖 batch 时，不应强行加入 batch。
- batch 验证应检查实际构造的官方 `index_map.key`：同一访问在不同 batch 的 key 应不同；对真正广播的访问则允许相同。仅检查内部记录里保存了 `bz` 字符串不够。
- 回归对比应使用修复前后的同环境输出；新预测偏离 CUPTI 的剩余部分单独报告，不以调参凑到阈值代替映射验证。

无需为本轮增加全仓重扫、精确地址模拟、任意 reshape/alias 支持或硬件实测。
