# Typed copy 有效访问范围修正

状态：实现、目标重放及独立代码审阅 CODE PASS；[验证记录](../validation/typed-copy-valid-region-20260914-cn.md)。不改变 spill 建模边界。

## 问题与目标

`FlashAttnBwdPreprocessKernel` 在 dim=128 时仍请求 256×256 的 copy tile。global 输入中只有 256×128 个有效元素，其余位置由 copy 的边界语义补零。当前 Work 按请求区域计数，两个输入累计读量为 2 GiB，正确的有效载荷应为 1 GiB。输出仍为 8 MiB。

这是通用的矩形 copy 范围问题，不按 Attention 或 kernel 名称分类。修正只涉及源层能确定的有效访问量，不缩小 fragment、计算域、归约域或依赖图，不引入新的成本模型。

修正后预测时间预计下降，并不会消除当前实测高于预测的问题。已经观测到的 spill 属于另一个问题：目前不从 CUDA/二进制提取正式模型输入，也不估算 spill 成本。

## 唯一处理位置

在 semantic Work 的 access 投影中统一计算有效范围。正式 source 路径已经通过 `CachePhaseAccessWork` 将 Work 的逐 access 字节数传给 cache；无复用的 streaming 路径也消费相同 Work。两者不得各做一次裁剪。

保留以下区别：

| 数据 | 含义 | 是否裁剪 |
|---|---|---|
| semantic region_shape | 源码请求的矩形 tile | 否 |
| local fragment/计算域 | 含补零位置的逻辑运算 | 否 |
| global access footprint | 落在输入/输出 tensor 范围内的有效载荷 | 有证明时裁剪 |
| cache transaction/allocation | TileSight 消费的访问及事务近似 | 消费有效载荷，再按既有策略处理 |

## 证明规则

只应用于具有明确 typed-copy 语义的 global read/write；不将普通 scalar load/store、atomic、call extern 或地址广播重分类成 copy。

每维请求区间为 `[start, start+extent)`，buffer 合法区间为 `[0, size)`：

`valid_extent = max(0, min(start+extent, size) - max(start, 0))`

地址起点通过现有、按事实身份索引的值求解器处理，不新增字符串求值器，不根据变量名猜测。保留 operation/access/buffer/表达式来源及请求量、有效量、证明状态。

首轮精确处理：所有实际执行位置上的有效维度均相同的矩形 copy。例如起点精确已知；或起点虽随 block/loop 改变，但整个区间始终在界内。可利用起点的保守上下界证明恒定交集；不得仅检查区间两端相同就断言中间也相同。

非均匀尾块、数据相关地址、未支持的显式 predicate、缺失索引或维度信息：保留请求量作为该访问的公开近似，不宣称得到精确有效量。首轮不新增逐 CTA 可变 Phase Timing，不将各 CTA 的平均量伪装成一致的 cache event。此限制要出现在 Work 解释和正式结果的假设中。

完全无效区域允许得到零 global 字节；仍保留 copy/局部补零和后续计算。应验证 cache 对零 payload 的处理：不得伪造一条正字节访问以满足接口。

## 实施步骤与验证

1. 独立审阅设计，确认统一入口、证明适用域和回退表述。
2. 增加集中管理的有效范围记录与通用投影；接入 Work，检查 cache 和 streaming 的消费。解释记录与实际传入成本计算的字节数一致。
3. CPU 合同测试：界内、正/负 offset、部分相交、完全越界、动态界内起点、非均匀尾块、符号地址、read/write、显式谓词、普通 pointwise/atomic 不变、编解码。验证计算量和局部 tile 不变，有限循环与 grid 不重复乘计。
4. 在 101 环境用原始 Python builder 重新取得 TIR，验证目标为每输入每 CTA 65536 B、合计 1 GiB；输出 8 MiB。比较 auto cache 与 streaming 使用的基础载荷，并记录新延迟，不以对齐实测为通过条件。
5. 重放已有 GEMM、GQA/Attention、elementwise、reduction 和已修复 BMM/PReLU/Lerp 的代表性用例；比较语义结构、工作量及预测。无边界裁剪的用例应保持原数值。只跑相关合同和必要重放，不重复全仓扫描或 NCU。
6. 独立代码审阅，记录已验证范围与尚未支持的非均匀尾块；不顺带修改 spill、bool lowering、RNG 等已暂停问题。

## 退出条件

修复有效访问量且两条内存成本路径一致；graph/计算域不被裁剪；没有 kernel 特例；既有代表性路径不退化。未解决的 spill 差异继续作为能力边界披露。

## 独立审阅补充

审阅 session：`copy_valid_region_review`。两项补充后设计通过：

- access.complete 表示数量可供成本计算，不保证有效范围精确。逐 access 保存 requested/valid/used、单位、倍率与证明状态；未证明的有效范围使用 approximate 证据，并进入正式 memory assumptions。
- mixed-zero 场景中，零 global 访问记为 `zero_valid_region`，其余访问仍使用 cache；全部 global 访问为零时使用 `no_global_service`，不制造 cache failure，也不取消 shared 服务、局部补零或后续计算。

解释记录的基础字节量以单次 copy 为单位，另存 Work 倍率；used×倍率必须等于实际 access footprint。grid/外层循环仍由既有归属机制计数。
