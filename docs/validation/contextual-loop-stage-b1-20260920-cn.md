# 上下文循环 B1：实际执行覆盖验证

日期：2026-09-20。基线 `9065a328a9357d7da33cbabb89b61f8361a0e2d0`，分支 `fix/contextual-loop-execution-20260920`。本次在尚未提交的 A/named 修复上增量实现，不包含成本公式、正式路由、CTA partition 或旧测试迁移修改。

设计见[Stage B 接线方案](../plans/contextual-loop-stage-b-integration-20260920-cn.md)，独立审阅见[审阅记录](../plans/contextual-loop-stage-b-review-20260920-cn.md)。**B1 已通过设计和代码审阅；B2/B3/C 尚未完成。**

## 1. 修复的真实缺口

原始 persistent Attention 的 CTA 124 只处理一个 assignment，其中两段 KV 次数为 5、12。producer 在两次收尾搬运前的 `gi_vp` 分别为 4、16，因此均选择偶数缓冲区分支，收尾处另一个 `T.tma_copy` phase 从未执行。

同步 walk 已正确选择分支，但阶段覆盖检查没有保留该时刻的状态和选择证据，误报 `active_operation_missing_events`。CTA 0 有两个 assignment，会执行到两个收尾分支，因而原检查通过。

修复在原 walk 内保存进入过的 region 和明确跳过记录；phase 无事件时，必须从未进入且有匹配的完整参与域 skip 才可标记不活跃。若 region 曾进入但动作丢失，仍报错。零次、未选分支及 break 后缀使用通用规则，不按变量、phase ID 或算子名称处理。

没有补造操作、删除依赖或更改 barrier 配代；数据证明只增加对 `contextual_inactive` 的消费。中央 frozen dataclass 和原 JSON 编解码管理新增记录；旧固定路径不增加空字段。

## 2. 环境和来源

- 183：`tileops-dev`，Python `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，TileLang 0.1.12。
- 验证 checkout：`/home/ang.gao/tilesight-preview-20260920-r29R3c/contextual-b1-checkout`；与前一阶段目录隔离。
- TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`。
- TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，干净官方 checkout。
- 原始 factory：`tileops.kernels.attention.gqa_fwd_ws._gqa_fwd_ws_persistent_causal_kernel`。
- factory 参数：`[1, 32, 32, 2048, 128, null, 0.0, "float16"]`；`get_tir` 参数：`block_m=128, block_n=128`；`V2P_NUM_SMS=132`。
- TIR SHA256：`d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`。

探针实际调用 builder 的 `get_tir`，严格核对上述 TIR 摘要；隐藏 GPU，并把 JIT compile、TileLang lower、Torch CUDA 初始化替换成抛错函数。未读取 CUDA/PTX/SASS，未测量新的 CUPTI 时间。

## 3. 测试与真实输入

完整依赖环境定向测试 **85 passed，8.95 秒，无 skip**：

```text
test_contextual_phase_coverage.py
test_contextual_loop_execution.py
test_named_barrier_generations.py
test_source_synchronization.py
test_source_finite_state.py
test_source_async_scope.py
test_source_pipeline_quantity_context.py
```

新增覆盖测试 10 项，包括相同 phase 在不同迭代活跃/未选、缺动作不能用另一轮 skip 掩盖、错误来源、部分参与线程、零次、嵌套退出和外层继续。实现 session 本地 44 passed；独立审阅 session 六文件 68 passed、3 项缺固定依赖跳过。各组覆盖重叠，不相加成独立测试数。

远端中间一次出现 1 failed / 83 passed：刚新增的来源检查测试先于对应 `pipeline.py` 同步；随后同步最终文件，得到上述 85 passed。保留中间 XML，不以改 expected 消除失败。

| 真实输入结果 | CTA 0 | CTA 124 |
|---|---:|---:|
| 同步状态 | complete | complete |
| 原始事件投影实例 | 2775 | 1398 |
| 原始依赖边 | 3406 | 1711 |
| phase 覆盖记录 | 213 | 213 |
| 加入既有入口操作后的实例 | 2783 | 1406 |
| 读写版本证明 | complete | complete |

实例数和原同步依赖保持不变；CTA 124 原覆盖错误关闭。两个 CTA 的首次真实检查在最后的来源摘要拒绝检查之前；最终新增检查由定向测试及后续真实成本探针复核，不改分支执行语义。

最终五文件版本下，四个正式示例顺序重跑，均返回 complete，数值与冻结基线精确相等：

| 示例 | 预测时间（µs） |
|---|---:|
| GEMM 8192³ | 2671.755831318539 |
| WS GQA，序列 8192 | 502.6986365502127 |
| Sum 8192² | 36.62140952380952 |
| GELU 67108864 元素 | 71.23139047619047 |

## 4. 下一步的只读核查

这些探针不修改正式入口，也不作为 B2/B3 已完成的证据：

- CTA 0 显式传入完整执行计划、全部时间轴归属、官方成本后，有限 source-order DAG 返回 `89.84180144532118 µs`；1432 个有成本实例，213 个静态 phase。**这是单 CTA 候选时间，不是全 kernel latency，不是最优 II，也不是实测值。**该探针使用 B1 前 CTA 0 已通过的覆盖路径。
- 最终 B1 版本 CTA 124 同样返回 `45.09420494635529 µs`，729 个有成本实例，213 个静态 phase；同步、覆盖、数据证明再次 complete。两次探针的官方 operation cost 和 memory cost 摘要分别完全相等，但该相等仍不能替代逐实例 Work 不变性证明。正式入口和完整 CTA 枚举尚未接线。
- CTA 124 从同步到数据证明约 8.58 秒，至官方静态成本绑定完成累计约 249.67 秒，随后有限 DAG 调度约 0.015 秒。后续应在证明输入和单次 Work 相同后，于一次分析内部复用静态绑定；不能对 132 个 CTA 无意义地重复相同成本工作，也不能为省时按总次数粗略归组。
- 现有跨 CTA 地址独立性证明对完整 132 CTA 域直接返回 complete：1056 个投影点、1024 个不同矩形，两项输出访问各 512 个投影，额外矩形对检查为 0。该保守证明已足够支持当前输入，不需要预先新增一套实际 footprint 算法；它不等于已经枚举所有 CTA 的执行或成本。
- 正式 partition 目前仍拒绝 state-dependent control / persistent break，不能直接取消这些检查。B2 需要接入完整上下文执行并证明单次 Work 的不变性；B3 才能完成全 CTA 时间和正式入口验收。
- 原有 13 条旧 persistent 测试失败的职责迁移属于 C，本轮没有将其改成 skip、unsupported 或降低成功预期，也没有宣称全仓通过。

## 5. 证据与文件身份

远端目录均位于 `/home/ang.gao/tilesight-preview-20260920-r29R3c/`：

- `contextual-b1-real-20260920/summary.json` 和两个 `cta-*-data.json`。
- `contextual-b1-final-targeted.xml`；中间失败记录 `contextual-b1-targeted.xml`。
- `contextual-b-cost0-20260920/summary.json`：单 CTA 0 的官方有限候选探针。
- `contextual-b1-cost124-20260920/summary.json` 和 `cta-124-finite-candidates.json`：最终版本 CTA 124 的官方有限候选。
- `contextual-b2-static-independence-20260920/summary.json`：全 CTA 静态地址证明。
- `contextual-b1-examples-20260920/comparison.json`：四个正式示例不回退对比。

材料下载到工作区旁的 `contextual-loop-validation-20260920/`，不把大型运行产物提交进源码库。

最终 B1 五个产品文件本地和远端逐字节 SHA256 一致：

| 文件（相对 `src/tilesight_for_tilelang/`） | SHA256 |
|---|---|
| `contracts/source/iteration.py` | `6aa9b8ea24cf644df3fa8f0fe66c4a4dce59fd5420bfc715690d41fd1c940416` |
| `contracts/source/synchronization.py` | `37f20ec1b2a557f70b57c95f479ac00ff2c048d0c92929a68830723b7418a5f0` |
| `model/graph/synchronization.py` | `71b19118da0f0c196fb8f54425a6f89e1b9152ee0b1a1500c8be29f3faf2341c` |
| `model/graph/pipeline.py` | `18a4ed28a6198bc37a3f512dd30a275301355f2a61f40753451052b164eb0bd5` |
| `model/graph/pipeline_data.py` | `3fb85d3d0f6166122dceda301256371f47bf758deaae182c74e2547ab4c78c76` |
