# 大测例工作量与周期 DAG 验证

日期：2026-09-09。范围：本轮优先验证的前两项——工作量/循环倍率、周期 DAG 与有限循环边界。

## 结论

9 个真实 TileOps 输入完成 Python → get_tir → semantic tree → Work 验证；3 个 GEMM、
4 个 MHA/GQA 成功组装并调用 TileSight PeriodicDAG，2 个 Add 正确报告无周期循环。
计算量和逻辑 global 访问量与独立公式一致。返回的 best/worst 调度均满足提交的数据依赖和
buffer credit 约束，有限迭代展开也能得到首轮、稳态和退出时间。

**尚未满足原设计中的“完整搜索”验收条件。** 7 个周期图均为 `search_complete=false`，
只能将结果解释为已搜索到的可行顺序，不能宣称全局最优/最差。图组装完成与搜索完成分别记录。
本次没有验收完整 grid latency，也没有新增 CUPTI 测量。

可复算摘要：[结构验证 JSON](../manifests/large-kernel-structure-verification-20260909.json)。
其中保存实验参数、每项检查结果、原始报告 SHA256、源码文件 SHA256、分支证明、依赖、token、
搜索配置、有限展开结果。原始报告位于 183 的
`/home/ang.gao/tilesight-structure-check-2u8ucE/results/`。

## 工作量与倍率

| 输入 | CTA 数 | 每 CTA 周期数 | 全 grid tensor FLOPs | 验证 |
| --- | ---: | ---: | ---: | --- |
| GEMM 8192×8192×8192 | 4096 | 128 | 1,099,511,627,776 | 与 2MNK 相等 |
| GEMM 16384×16384×16384 | 16384 | 256 | 8,796,093,022,208 | 与 2MNK 相等 |
| GEMM 16384×4096×8192 | 4096 | 128 | 1,099,511,627,776 | 与 2MNK 相等 |
| MHA/GQA，B=1，Hq=16，S=8192，D=64 | 2048 | 128 | 274,877,906,944 | 两次矩阵乘之和一致 |
| MHA/GQA，B=1，Hq=16，S=16384，D=64 | 4096 | 256 | 1,099,511,627,776 | 两次矩阵乘之和一致 |

MHA 的 Hkv=16，GQA 的 Hkv=4，其余形状相同。这里 GQA 的矩阵乘工作量不因 KV head 共享而减少；
KV 存储量及跨 CTA 的地址复用属于另一个量。

Add 的两个输入、一个输出都是 FP16。N=2²⁶ 时读 268,435,456 bytes，写 134,217,728 bytes；
N=2²⁷ 时读 536,870,912 bytes，写 268,435,456 bytes，均与 `3 × N × 2` 相等。
这里统计逻辑 global 访问量，不能将它直接解释为 DDR 流量。

所有这些输入的 `finite_region_axis_ids` 都为空：空间 tile 轴只进入 Work；真正的 K/KV 时间轴
进入周期循环。GEMM 的 3 个槽位候选只负责选择，不能再乘入 Work。128 次迭代的候选计数是
43/43/42，256 次是 86/85/85。

Attention 每个输入有 12 个 operation 被证明属于不执行的边界分支，保留在原语义树和 accounting
中，正式 Work/DAG 不重复计算。IR 原来只有 extent，本轮在 axis 的 source details 中补充从
`For.min` 获取的 `axis_min`。范围证明使用这个显式起点；缺失或不能证明时保持 unknown。
`(k_idx+1)*64 <= 8192` 在 `[0,127]` 上恒真，边界分支因此可以排除。
非整除时不把可能执行的尾部删除。

原冻结台账还漏记了 float32 LSE 输出：S=8192 时 524,288 bytes，S=16384 时 1,048,576 bytes。
模型从实际 output store 中提取到了它们。保留原台账不覆盖，在本次摘要里单独记录该修正。

## 周期图和有限循环

| 输入 | 周期 phase / dependency / token | 已搜索的 best–worst II（µs） |
| --- | --- | ---: |
| GEMM 8192³ | 18 / 12 / 2 | 0.620251–0.620251 |
| GEMM 16384³ | 18 / 12 / 2 | 0.936891–0.936891 |
| GEMM 16384×4096×8192 | 18 / 12 / 2 | 0.926795–0.926795 |
| MHA/GQA，S=8192/16384 | 20 / 26 / 2 | 0.559880–0.648080 |

这些是 TileSight 官方 H200 cost 和调度器返回的值。GEMM 搜索了 214 个顺序，Attention 搜索了
651 个顺序；配置完整保存在摘要中。`best == worst` 也不能替代 `search_complete`。

按官方调度器对各资源排列数取乘积的定义，当前 GEMM 有 241,920 种候选组合，Attention 有
367,873,228,800 种，超过默认 exact-search 上限 50,000，因此 `auto` 使用有限搜索。
这解释了 `search_complete=false`；它不表示图没有组装成功，也不能据此宣称已经穷尽顺序。

多 consumer 的 buffer 用同一个 acquire、每个 consumer 各一个 release credit 表示；
release 对应 consumer completion，capacity 对应槽位数。另行检查 producer 到每个 consumer
存在同迭代 data-ready 路径，避免拿 token credit 替代数据就绪关系。

有限展开使用固定官方 revision 的 `native_executor._finite_periodic_boundary`，这是验证工具中
对官方实现的诊断调用。一个周期表示一轮被选中的 slot 工作，不把三个 slot 再串行展开。
以下为 best witness 的周期主体时间，不含 pre-loop、post-loop、grid/wave 和 kernel launch：

| 输入 | 单独一轮完成（µs） | warmup（µs） | steady（µs） | drain（µs） | 有限主体总时长（µs） |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEMM 8192³，128 轮 | 0.775385 | 0.443850 | 78.771822 | 0.331534 | 79.547206 |
| GEMM 16384³，256 轮 | 1.092025 | 0.760491 | 238.907293 | 0.331534 | 239.999319 |
| MHA/GQA S=8192，128 轮 | 0.642763 | 0.559880 | 71.104719 | 0.082884 | 71.747482 |
| MHA/GQA S=16384，256 轮 | 0.642763 | 0.559880 | 142.769318 | 0.082884 | 143.412081 |

warmup/steady/drain 的分界依赖 anchor。原先选中了独立的控制节点，导致实际主体时间几乎全被
归到 drain。本轮以循环内最后的数据写入 phase 为参照，排除 scalar-state/barrier 记账节点。
anchor 只用于报告分解，不添加依赖，不改变 DAG 的 II 或有限主体总时长。

## 实现边界与测试

生产分析仍使用通用语义结构：thread-domain 分区、跨分区 buffer 数据流、周期 selector、
carry 和显式控制关系。不存在 kernel-level GEMM/Attention 标签。
验证工具为了构造已指定的测试输入会选择相应 TileOps builder；该选择不进入生产分析函数。

- 本地定向合同：60 passed，另有 2 个 subtest passed。
- 183 真实源码到官方周期调度：普通 GEMM 和 softcap Attention 两个 subtest 均通过。
- 9 个大输入的 8 项结构/工作量检查全部通过；7 个周期图均返回可行 witness。
- 范围证明覆盖整除、非整除、非零循环起点；selector 覆盖余数和改变比较符的反例；
  测试同时检查 kernel 改名不改变结构证明、多 consumer release 独立存在。
- 修改文件的 Ruff 检查通过。
- 183 的 154 个生产 Python 文件与摘要中的 SHA256 映射完全一致；14 个 best/worst finite witness
  在 anchor 修改前后的 makespan 和单轮完成时间均保持不变。

扩展运行旧 Phase 1 测试时有 3 个失败。已用 `62201aad` 的独立源码副本复现相同失败：
`analyze_primfunc` 旧入口不存在、旧 handler 注入预期不符、`_KNOWN_TYPED_EXPRESSION_CALLS`
旧私有符号不存在。二者均为 7 passed / 3 failed，记录为旧测试维护问题；本轮未改测试预期。

## 剩余事项

1. 周期搜索完整性：决定怎样使用官方搜索能力处理较大的 phase 图，或者明确接受“已搜索可行
   范围”的产品语义。当前设计要求完整搜索，因此该条件仍未通过；不能用 CUPTI 选择顺序。
2. 本次检查有限周期主体。完整正式入口中的条件 region、pre/post-loop 与 grid 组合仍须在下一项
   统一 residency 接线时验证，不能把上表当作完整 kernel latency。
3. 更复杂的混合边界、动态范围、selector 的更广泛形式和旧测试清理列入后续问题；本轮结论限定于
   这 9 个输入和已列出的反例，不宣称全仓验收。
4. 独立审阅提出的后续扩展项：selector 中额外 runtime dependency/复杂 slot index 的拒绝边界；
   将 `actor:generic` 与已证明 all-thread 的状态进一步区分；补充真实单 buffer→多个 consumer
   测例。目前多 consumer 由合成合同测试覆盖，这 9 个输入没有此类真实实例。

独立审阅结论：在上述 9 个冻结输入及本轮已实施的工作量/循环/周期 DAG 范围内 **CODE PASS**。
该结论不包含完整资源顺序搜索、完整 grid 组合和全仓覆盖的验收。

复现入口：`tools/verify_large_kernel_structure.py --manifest <freeze.json> --case <case_id>
--output <case_id.json>`。汇总入口：`tools/summarize_large_kernel_structure.py --input <results>
--output <summary.json>`。使用固定 TileOps/TileSight revision，设置 `PYTHONPATH` 与
`TILESIGHT_SOURCE_ROOT`，conda 和远端路径见 JSON 环境记录。
