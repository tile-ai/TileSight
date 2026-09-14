# 显式异步流水如何从 Python/TIR 接入 TileSight

> 版本说明：本文的数值表和实例数量来自 2026-09-10 的首次接入记录，不是当前性能基线。当前源层 H200 WGMMA 驻留策略为显式的 1 CTA/SM 假设，非本文历史示例中的 2；最新四例回归与 GQA 访存联合反馈见[2026-09-14 验证记录](validation/nonuniform-finite-pipeline-20260914-cn.md)。流程仍适用，但有限完整实例现可在没有周期模板时单独交给官方调度，并明确不输出 II。

本说明使用官方 TileOps `GQADenseWsKernel` 展示已经接通的路径。它不是手写 Attention 模型，
也不调用 FA3 专用完整时间替代 DAG。最终审阅见[阶段审阅](validation/gqa-stage4-cost-entry-code-review-20260910-cn.md)
及[目标审计](validation/gqa-pipeline-final-independent-review-20260910-cn.md)。

## 1. 当前支持范围与结果

固定 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`，TileSight
`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，TileLang 0.1.12 开发环境。
输入 B=1、Hq=16、Hkv=4、D=64、FP16、sm_scale=0.125，不融合 RoPE。

| Sq=Sk | causal | softcap | 每逻辑轮 II | 有限 CTA 时间 | 完整 kernel-body 预测 |
|---|---|---|---:|---:|---:|
| 8192 | false | 0 | 0.940563 µs | 61.220502 µs | 339.491146 µs |
| 16384 | false | 0 | 0.940563 µs | 121.318809 µs | 1357.964583 µs |
| 8192 | false | 50 | 1.599237 µs | 103.539296 µs | 603.448555 µs |
| 8192 | true | 0 | 不输出 | 不输出 | 当前不支持统一 CTA 时间 |

这些是官方模型预测，不是实测；不包括 host dispatch/kernel launch。
本轮没有与 CUPTI 对比，也没有声明硬件一定能达到该数值。
有界搜索仅找到一个可行资源顺序，best=worst 只表示本次候选结果相同，不证明全局最优或所有顺序等价。
双缓冲周期包含两轮，表中的 II 是官方合成周期 II 除以 2。

成本假设：使用官方静态计算/访存成本；首轮、内部窗口、收尾复用静态 phase 的名义 cache/service
输入，未预测逐轮缓存状态。同步等待通过依赖约束表达；人工生成的同步端点不另加服务时间，
没有测量或拟合硬件 barrier 开销。CTA 间采用官方 `resource_bound`，不是构造实际跨 CTA 排程。

causal 的错误是 `SOURCE_VALUE_UNSUPPORTED`：`axis:0058` 的循环起点 `expr:0377`
不能得到跨 CTA 统一的精确值。保留原 TIR/异常，不用最大 CTA 次数冒充所有 CTA，也不退回串行时间。

## 2. 如何使用

在可导入该 TileLang/TileOps 版本的环境中：

```python
from tilesight_for_tilelang.source_profile import profile_source_file

profile = profile_source_file(
    "/path/TileOPs/src/tileops/kernels/attention/gqa_dense.py",
    function="_gqa_dense_ws_kernel.__wrapped__",
    source_root="/path/TileOPs/src",
    factory_args={},
    specialization={
        "B": 1, "H": 16, "Hkv": 4, "D": 64,
        "is_causal": False, "sm_scale": 0.125,
        "softcap": 0.0, "dtype": "float16",
    },
    input_values={"seq_len_q": 8192, "seq_len_kv": 8192},
    tilesight_source_root="/path/TileSight",
)
result = profile.payload()
print(result["results"])
```

`source_root` 是 kernel 的 Python 包根目录，支持相对导入；`tilesight_source_root` 是后端库目录。
`__wrapped__` 是这个固定版本中暴露 `get_tir` 的具体 builder 路径，不是自动识别规则。
builder 参数进入 `get_tir`；序列长度是 TIR 外部 shape Var，通过 `input_values` 的唯一注册身份绑定。
工具不调用 kernel 编译/执行，但导入用户指定的 Python 文件仍会执行其模块代码，应只分析可信文件。

## 3. 从源代码读到了什么

源 block 为 384 threads；实际搬运分支覆盖 32 个线程，两组计算分支各覆盖 128 个线程。
其余线程未被偷偷加入搬运工作量。分组来自条件与线程域，不靠 producer/consumer 的名字。

以 8192 为例：每 CTA 处理 128 行 Q，两计算组各负责 64 行。K/V 各有两个 128×64 槽位。
Q 的两块 64×64 是不同的行切片，不是双缓冲；这点由索引关系区分。

| 部分 | 源码关系及实际工作 |
|---|---|
| 搬运组 | 读两片 Q；循环 64 次等待空 K/V 槽、提交 TMA、发出 ready |
| 每个计算组启动 | 等 Q/K ready，提交 QK[0]，等 WGMMA 结果，再做 softmax；此处没有 PV |
| 每个计算组主循环 k=1…63 | 提交 QK[k]；重缩放输出累加器；读 V[k−1] 并提交 PV[k−1]；完成相应等待及 softmax |
| 每个计算组收尾 | 提交最后一次 PV，等待完成，归一化、写回输出 |

两个计算组各有 64 次 QK 和 64 次 PV。QK tile=64×128×64，PV tile=64×64×128，
每次均为 1,048,576 FLOPs；全 CTA 共 268,435,456 FLOPs，不重复乘线程数或循环次数。

named barrier 约束两计算组的提交交接；K/V 的 free barrier 必须等两个组都用完才允许覆盖。
`wait_wgmma(1)` 与 `wait_wgmma(0)` 按未完成提交组解释，不当成循环距离。
TMA/WGMMA 的提交与完成分别保留 start/done 端点，因此源码提交顺序不等于完成时间全部串行相加。

## 4. 数据怎样流动

```text
Python 文件 + get_tir + 明确输入
  → semantic tree / resolved phases / 原始数量求值记录
  → 线程域、同步代次、完成事件、读写版本
  → 有限实例图 + 经平移检查的周期子图
  → 现有 SourceWork：空间工作量保留，时间重复由实例图负责
  → 官方 operation/cache/memory 绑定 → 每 phase Timing
  → 官方周期搜索 → 有限首尾完成
  → 仅用于 grid 组合的 CTA 摘要 Timing → 官方 native grid/wave
```

关键组件：

| 组件 | 职责与边界 |
|---|---|
| `source_value_analysis` | 按变量/输入身份求值；附加 `quantity_context`，区分精确值与上界 |
| `source_synchronization` | 解释明确的 ready/free、named barrier、TMA 和 WGMMA 提交/等待，不计成本 |
| `source_pipeline` / `source_pipeline_data` | 生成实例与端点、证明读取来源和覆盖顺序，不补假依赖 |
| `source_pipeline_periodic` | 用生产消费代次对齐各 actor 的时间坐标，验证窗口的节点/边平移一致 |
| 后端 `source_pipeline_costs` | 复用现有 Work 及官方成本；检查唯一 owner、metadata 零值、记录静态复用上下文 |
| 后端 `source_pipeline` | 将端点/周期距离映射到官方 DAG，调用官方有限边界算法 |
| 后端 `source_pipeline_grid` | 汇总有限 CTA 完成与逐资源服务，交给官方空间模型；不新算 phase cost |

选择新路径的依据是显式异步事实是否被原周期注解完整覆盖，不判断 kernel 属于哪一类。
新路径无法证明完整时报告原因，不使用旧串行路径来凑出 latency。

8192 的有限图有 4255 个实例、1812 个工作量 Timing owner；周期子图为 132 节点、168 边，
其中 56 个周期节点拥有工作量。172 个源 phase 全部有执行、恒假、零轮或元数据的明确去向。
16 项元数据经过无未消费 Work、官方成本状态和零 Timing 检查后，才允许不收费。

周期搜索额外接收由一个已验证内部窗口的源拓扑导出的候选顺序；该顺序仍须通过官方全部约束检查。
有限图保留启动和收尾，不简单用 II×循环数作为 CTA 时间。
`first_complete_repeated_window` 是首个已验证内部两轮窗口的完成，不等于第一轮或首个输出的完成；
8192 为 6.028852 µs，全部工作完成为 61.220502 µs。

## 5. grid 与报告证据

只用源声明估计驻留：384 threads，shared 加 barrier 声明共 98,376 B，
H200 配置 shared 容量 233,472 B，得到 2 CTA/SM。没有读取寄存器或 lowering 后的 shared reuse，
因此这是源层容量估计，不是实测 occupancy。
8192 的 grid 为 (64,16,1)，1024 CTA；16384 为 (128,16,1)，2048 CTA。

原 phase 仍是报告中的分析对象。CTA 摘要只在最后空间组合使用，不能把摘要的单 phase trace、
liveness 或 cache 当成原流水的证据。

JSON 对应关系：

- `results`：选中的 II 和 kernel-body 时间。
- `tilesight_periodic.source_pipeline.costs`：源同步、有限图、读写版本、周期映射、Work、
  官方计算/访存输入输出、逐 phase/实例 Timing、数量求值及静态成本复用记录。
- `tilesight_periodic.source_pipeline`：搜索配置、来源候选、官方 witness、有限候选与完成锚点。
- `tilesight_native_latency.source_pipeline`：源驻留估计、逐资源摘要、grid/wave、原周期结果 digest。
- `value_analysis`：明确输入以及每一项数量的求值证据。

完整证据索引见[验证清单](manifests/gqa-dense-ws-source-pipeline-20260910.json)。
独立审阅发现的动态 cache、更多复杂分支/地址图像证明、寄存器限制、扩大排程搜索等问题，
继续作为后续研究项；不在本次用特殊常数或分类规则补齐。
