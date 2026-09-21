# 中间层扫描：工作量阶段的 38 项问题及第一轮修改

日期：2026-09-21。实验分支：`experiment/middle-ir-semantics`。
正式仓库未修改；本轮未提交、未推送。

后续异步提交组修改见[提交组解析与验证](middle-ir-copy-groups-20260921-cn.md)：
17 项已越过语义／工作量阶段，仍停在同步、访问范围和 CTA 组合环节，尚未新增 latency。

## 1. 范围与实际原因

原始全仓扫描共 272 个固定测例，191 个输出 latency。38 个停在
`values_work`，但这个阶段同时调用值解析和工作量投影，不能把它们都称为工作量计算错误。

| 原因 | 测例数 | 处理边界 |
|---|---:|---|
| `tirx.ptx_commit_group` 未登记，导致上游语义图不完整 | 17 | 需要同时解释编译器管理的异步 copy、提交组与等待；不能只添加名字 |
| `tirx.tvm_warp_shuffle_up` 五参数签名未登记 | 1 | 本轮补充，复用已有 shuffle-up 语义与官方成本 |
| 已有依赖顺序／阶段压缩后零距离环问题 | 1 | `attention-mla-decode-split1-k8192`，单独核对依赖，不删除边 |
| 多个不同 launch domain | 10 | 不合并成一个 CTA 图；继续明确不支持此输入形式 |
| 循环次数无法求出 | 7 | 本轮补同条件分支的状态传递；余下逐项区分表达式求值和状态合流 |
| Argmax / Argmin 工作量阶段超时 | 2 | 后续定位耗时，不通过提高时限宣布修复 |

这里的多 launch 已有真实证据，例如 `conv2d_symmetric_kernel-explicit-f16` 的中间 IR
依次包含布局转换 launch 和计算 launch，两者 grid、threads 不同。这不是简单的重复轴。

## 2. 本轮实际修改

### 2.1 集中登记 shuffle 的中间层签名

在 `model/semantics/catalog/shuffle_calls.py` 登记
`tirx.tvm_warp_shuffle_up(mask, value, delta, width, warp_size)`。
只接受已定义的全 mask、32 位数据、合法 width、显式 warp_size=32。
保留第五个参数的表达式来源，复用 `cuda.shuffle.up`，不引入新的成本模型。
原有四种 TileLang shuffle 的成本查找不变；不支持的签名仍不被识别为已知操作。

### 2.2 同条件分支间传递已确定的值

编译器可能将一个条件块拆成多个相同条件块，例如：

```python
if pid < 8:
    state[0] = 128
if pid < 8:
    for k in range(state[0]):
        ...
```

以前第二处读取因“不在第一个 branch 子树中”而被拒绝。
新增 `model/values/guards.py`，用坐标的事实 ID、常量、类型和有限集合中的纯表达式比较条件结构。
只在写入和读取处于同一个条件的同一侧时解除对应 branch 上下文限制。
循环上下文、写入先后、同一地址检查、原子写及跨轮状态检查仍由既有值解析器维护。

不按变量名比较，不把可变内存读取或未知调用认成相同条件，也不求解任意条件蕴含关系。
两处条件的 control ID 进入值解析证据。语义树不被重写。

## 3. 验证结果

相关十个测试文件运行结果：146 passed、1 skipped，13.92 秒。
跳过项是固定 TIRX 版本不提供旧 LetStmt 的测试变体，不是 GPU 测试失败。
随后补充并运行真实 TIR 的条件拆分测试，`test_split_guard_values.py` 为 9 passed，2.34 秒。
两次测试合计覆盖 147 个不同通过项、1 个跳过项；不是全仓测试验收。
新文件和 shuffle 表 Ruff 检查通过，`git diff --check` 通过。

12 个真实测例重新从 builder 取得 IR，在 `LowerTileOp` 前停止，再进入分析。
最终 5 complete、7 failed，没有修改测例、成本参数和依赖检查来放行。

| 测例 | 结果 | 预测 kernel-body 时间（µs） | 本次进程耗时（秒） |
|---|---|---:|---:|
| `gemm-ws-f16-8192` | complete，数值不变 | 2356.085920 | 15.14 |
| `gqa-ws-f16-s8192-h16-kv4-d128` | complete，数值不变 | 856.017917 | 173.73 |
| `gelu-regcopy-bf16-67108864` | complete，数值不变 | 71.231390 | 8.43 |
| `sum-simple-f16-8192x8192` | complete，数值不变 | 36.049200 | 7.38 |
| `moe-align-count` | 新增 complete | 14.050148 | 20.00 |

四个代表测例的 latency、II（如有）、phase 数和 dependency 数与原始全仓结果一致。
这不是 CUPTI 精度测试，也不能说明所有中间层提取结果均已正确。

仍未完成的七例：

| 测例 | 本轮后状态 |
|---|---|
| `shared-expert-dense-down` | 次数解析通过，依赖顺序仍不完整，Work 拒绝消费 |
| `shared-expert-dense-gate-up` | 次数解析通过，依赖顺序仍不完整，Work 拒绝消费 |
| `moe-grouped-gemm-tight` | 状态读取导致工作量次数未知 |
| `attention-mha-paged-decode-split-k8192` | 工作量次数未知 |
| `attention-paged-decode-split-k8192` | 工作量次数未知；已有输入长度可读取，内部条件状态未完整传递 |
| `unmapped-mha-decode-split-8192` | 工作量次数未知 |
| `unmapped-gqa-ws-persistent-causal-8192` | 中间 IR 的整数 `div` 已支持精确值，但缺少区间求值，导致次数上界未知 |

本轮仅新增 1 个端到端成功测例。没有重扫其余 260 例，不能把增量结果写成新版本全仓验收。

## 4. 后续修改顺序及不得越过的边界

1. **17 个编译器管理的异步 copy。** 将未提交 copy、commit group、wait(N) 分开表达。
   wait(N) 只保证足够旧的已提交组完成，不能清空所有未完成请求；提交本身不等于完成。
   地址槽复用与消费依赖仍需保留。不能将 `ptx_commit_group` 注册成无效果调用，或静默退回同步 copy。
   `no_implicit_async_commit_wait=1` 表示由外部流水管理提交／等待；还需注意 TileLang 在不满足
   cp.async 条件时可能回退普通 copy，不能仅凭这个标记宣称最终硬件指令已确定。
2. **剩余次数表达式与条件状态。** 补整数向零截断除法的区间语义，与 floor division 区分；
   再处理条件写入的多条到达状态。输入表已经给出的数值应沿事实关系传播，不增添名字猜测。
3. **依赖顺序和超时。** 状态值确定后核对实际读写版本；Argmax/Argmin 先定位耗时调用。
   不通过删边、忽略错误或重复扩大扫描来提高成功数。
4. 多 launch、GatedDeltaNet 构建入口和 NVCC 触发问题不混入这一组修改。

## 5. 可复查证据

183 根目录：`/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/`。

- 原始全仓基线：`full-middle-scan/`。
- 本轮最终 12 例：`middle-work-r2/`，含 results、summary、manifest 和每例 IR、参数、日志。
- 本地结果：仓库旁 `gemm-lowering-inspection-20260921/middle-work-r2-results.json`、
  `middle-work-r2-summary.json`、`middle-work-r2-manifest.json`。
- `middle-work-r1/` 仅为 shuffle 修改期间的初步验证；最终结果引用 r2。
- 固定 TileOps：`ec7637d9bc886aceb861a4c99782ac9b42c614cf`；
  TileSight 预览版：`7dd2179f0e8f89039cd1296b184750cde759fa5d`。

r2 使用与原始扫描相同的目标和配置，CUDA 设备不可见，未采集 NCU/CUPTI。
代码仍是实验性 middle-IR 入口；远端既有预览版兼容覆盖也未因此成为正式 wheel 发布物。
