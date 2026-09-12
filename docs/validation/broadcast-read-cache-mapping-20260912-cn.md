# 只读广播缓存映射：实现与验证

设计：[修复计划](../design/broadcast-read-cache-mapping-20260912-cn.md)。审阅：[独立审阅记录](../design/broadcast-read-cache-mapping-review-20260912-cn.md)。

## 1. 完成内容

先设计、独立审阅 DESIGN PASS，再实施；代码独立审阅 CODE PASS，最终 101 核心重放已完成。

新增集中读取区域证明，不按 PReLU/activation 名称判断。复用已有语义变量求值器，对有限 grid 逐坐标做局部区间证明；只接受不会溢出的纯整数地址和限定的只读、局部并行执行域。

缓存接口分别保留逻辑读取量与独立区域大小；使用官方 IndexMap 扩展点表达已证明的地址 key。官方 TileSight 继续计算命中率、层级流量、Timing 和完整 latency。没有手工设定命中率、修改带宽、添加定标或乘修正系数。

关键文件：

- `contracts/cache/read_region.py`：只读区域证明的共享格式。
- `model/lowering/cache_read_region.py`：复用现有求值器的证明及有限地址映射。
- `model/lowering/cache_projection.py`：仅在证明成功时使用广播区域；否则保留已有近似与原因。
- `contracts/cache/evidence.py`、`contracts/results/source_memory.py`、`model/backends/tilesight/memory_costs.py`：证明沿 binding 传递到每访问的成本证据；现有成本公式不变。

独立审阅发现并修复：未知调用/副作用不能因缺少 buffer access 而被忽略；未知 block 轴起点必须退出证明，不能让新证明异常连带破坏旧投影。局部部分重合但完整表不同的视图隔离；完整相同表才共享缓存身份。

## 2. PReLU 结果

同一 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`、TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，N=67,108,864，输入 `(1,64,1048576)`，权重 `(64,)`。256 threads；FP32 每线程4元素，FP16/BF16每线程8元素。时间单位 µs。

| dtype | 修复前模型 | 修复后模型 | 原101 CUPTI | 修复前误差 | 修复后误差 | 原测量稳定 |
|---|---:|---:|---:|---:|---:|---|
| FP32 | 213.275996 | 142.187754 | 132.178 | +61.36% | +7.57% | 是 |
| FP16 | 106.868957 | 71.253319 | 68.273 | +56.53% | +4.37% | 否，仅作对照 |
| BF16 | 106.868957 | 71.253319 | 68.081 | +56.97% | +4.66% | 否，仅作对照 |

本轮没有重新采 CUPTI；上述实测沿用原全仓台账。101 未锁频，这不是锁频精度认证。两次修复后模型重放（初版及审阅补齐后的最终版）数值相同。

FP32 TIR SHA256 前后相同：`4c3b2ba6dbf4b3c0f10f418431440161c26ecbd7f1b1d53c30eeeb51d85164ed`。

### 权重访问证据

- Work 仍保留每 CTA 4096 B 逻辑读取；证明后的独立区域为4 B。
- key(0)=key(1)=key(1023)=(0,)，key(1024)=(1,)，key(65535)=(63,)。
- 官方最小 allocation/reuse unit 由4096 B变为4 B，适用于整个 cache problem，不是只替换最终耗时。
- 官方返回权重 L1.5 hit rate 98.3398%，DDR miss rate 0.09765625%。这些是模型结果，不是 NCU 实测。
- 权重每 CTA 平均 DDR 字节0.00390625，65536 CTA 合计256 B（理想区域/事务策略下的模型值，不能当作真实事务精确值）。
- 全 kernel DDR 读由536,870,912 B降至268,435,712 B，写仍268,435,456 B。
- 语义仍为9 operations、7 accesses、9 phases、4 dependencies，无 carry 或 periodic region；逻辑输入输出及计算工作量不变。

## 3. 原路径回归

修复前与最终代码在同一独立目录、相同环境各运行一次。以下预测数值严格相同（无需使用容差），均经正式 source API → 官方 TileSight 路径：

| 测例 | 修复前后预测，µs |
|---|---:|
| 官方示例 WS GEMM，8192³ | 2671.755831 |
| 官方示例 GQA，8192 | 502.698637 |
| Sum 示例 | 36.621410 |
| GELU 示例 | 71.231390 |
| 已修复 BMM，batch=1，8192³ | 4681.238452 |
| ReLU direct，FP16 | 71.016838 |
| ReLU explicit_parallel，FP16 | 71.088356 |

前五项的 source normalization（含原/分析 TIR）、source binding context、execution region plan 和语义计数完全一致；最终 results 中的时间和 II 相同。没有更新 expected 或更改输入。

不宣称完整 JSON 字节一致：现有提取器生成的部分 `stable_id` 及 bundle digest 随独立进程变化；BMM 的 variable definitions 去除 `stable_id` 后一致，完整 execution region plan、phase Timing 一致。提取器未在本轮修改。此现象单列为已有可复现性问题，不借本次修复扩展到全局 fingerprint 重构。新增地址表 canonical/digest 自身确定性有独立测试。

## 4. 测试与分析开销

新增17项测试通过，包括：纯映射/证据、真实 TIR 广播与通道边界、只读约束、未知副作用、未知轴起点、budget、可能的中间整数溢出、轴名变更、serial/unrolled 退出、不同/相同完整表的官方 value 隔离/共享、非零局部起点、lossy cast、tensor内容地址，以及真正 `model_cache` 的端到端消费。

101 扩大合同集合共 **88 passed、3 failed**；3项均是之前 BMM 基线已存在的旧入口测试失败，未修改或跳过：

- `test_formal_profile_entry_passes_resolved_bundle_to_stage4`
- `test_formal_profile_keeps_numeric_path_when_optional_compilation_is_unavailable`
- `test_full_bundle_entry_adds_only_available_physical_occupancy`

命令（先设置该独立目录的 src 为 PYTHONPATH，以及固定 TILESIGHT_SOURCE_ROOT）：

```text
python -m pytest -q tests/test_cache_read_region.py tests/test_source_read_broadcast.py tests/test_cache_access_mapping.py tests/test_source_cache_access_views.py tests/test_cache_projection_contracts.py tests/test_source_work_counts.py tests/test_source_pipeline_cost_entry.py
```

本地纯 Python 新测试及 BMM 映射测试26项通过。第一次真实溢出测试选取的表达式已被 TIR Simplify 消除，改为确实保留中间平方/整除、且检查节点存在的例子后通过；没有放宽产品证明条件。

独立 CPU 证明开销（单次观察，不是 kernel 时间）：65536 CTA约1.422 s；262144 CTA约5.695 s。没有逐thread/元素穷举。上限固定为262144 grid坐标；跨通道或普通非均匀访问在首个不能证明的坐标退出，copy大块不进入证明。

## 5. 证据位置与范围之外

远端独立目录：

`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/broadcast-read-w9JFzgn/`

关键目录：`before-core/`、`before-reads-r3/`、`after-core/`、`after-reads/`、`final-core/`、`final-reads/`，以及`read-proof-performance.json`。初期两个读取重放启动因诊断脚本注册/参数缺失失败，保留空目录；有效读取基线为`before-reads-r3`，不混淆为模型失败。

本地证据副本位于仓库外 `../tilesight-scan-101-20260911/bitwise-diagnosis/`；有读取重放和证明开销脚本。原全仓扫描与CUPTI记录未覆盖。

仍不处理：bool/direct ReLU 实现吞吐、任意跨通道tile的分块、动态地址数据分布、别名证明、超过预算的符号化映射优化。此次证明基于独立 buffer 不别名和理想 CTA 内只读复用的明示假设，不读取 CUDA/SASS，不新增成本模型。提交与推送由用户另行授权；无关扫描工具修改不纳入本次修复。
