# CLI 使用、迁移与排障

> 适用版本：adapter package `0.2.x`，public report schema `0.3`，worker protocol `1.0`。

## 1. 最小使用方式

CLI 是公开 Python `profile(...)` API 的进程隔离入口，不实现第二套分析逻辑。用户只指定文件、
factory 函数和 GPU；adapter 在 worker 中调用 TileLang 获得 PrimFunc、编译 CUDA，再构造 graph 并
调用 TileSight：

```bash
tilesight-tilelang profile examples/official_gemm_kernel.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0
```

正常 human 输出同时呈现分析完整度与 cost fidelity：

```text
status: complete
entry:  .../official_gemm_kernel.py:build_kernel -> kernel
target: h200 / sm_90a / device 0 (NVIDIA H200)
model:  model_feasible_order_envelope (physical attainability validated=false)
cost:   exact=2 mixed=1 capacity=3 unresolved=0
body:   best 99.437 us | worst 99.437 us
total:  best 101.437 us | worst 101.437 us
```

`complete` 表示所请求阶段成功形成结果，不等于所有 cost 都来自 exact calibration；上例中的
capacity 数量和 `physical_attainability_validated=false` 不可忽略。

## 2. 参数边界

```text
tilesight-tilelang profile FILE:FUNCTION --gpu GPU [options]
```

- `FILE:FUNCTION` 按最后一个冒号分隔，兼容 Windows drive letter；只加载点名的 symbol，不扫描文件；
- `--factory-args JSON|@FILE` 只传给 Python factory；
- `--specialization JSON|@FILE` 只传给 `kernel.get_tir(...)`；
- `--prim-func NAME` 用于 factory 返回多 PrimFunc IRModule 的情况；
- `--device N` 查询实际 CUDA 设备并验证 GPU profile；
- `--ir-only` 跳过编译，与 `--device` 互斥；
- `--target` 可覆盖 GPU profile 的默认 target；
- `--calibration auto|none|PACK_ID` 选择 calibration pack；
- `--fallback-policy capacity|strict` 控制缺失 cost 时能否使用显式资源上界；
- `--compile-options JSON|@FILE`、`--cache-dir`、`--artifact-dir` 控制内部编译；
- `--format human|json` 控制 stdout；
- `--output-file PATH` 额外原子写入完整 report JSON，与 stdout 格式无关；
- `--verbose` 只增加 human/stderr 信息，不改变 report schema。

三个 JSON 参数的顶层必须是 object，不接受 Python literal、YAML、NaN、Infinity 或 runtime object。
`@FILE` 是显式文件语法，不会根据“字符串碰巧是已有路径”猜测。

## 3. Capacity 与 Strict

默认 `capacity` 允许已注册的资源容量模型补足没有 workload calibration 的 phase。结果仍能是
`complete`，但 report 的 `outcome.coverage.cost` 会按实际 wave binding 统计 exact、mixed、
capacity 与 unresolved phase evaluation。

```bash
tilesight-tilelang profile kernel.py:build --gpu h200 \
  --fallback-policy strict
```

`strict` 不填默认 ns；必要 cost 缺失时 model stage 为 `partial`、不输出伪 timing、进程退出 1。
它适合 CI 中的 exact-only/coverage gate。它不表示 kernel 必须只出现一种 calibration fidelity：
calibration entry 本身若声明为 resource-capacity evidence，报告仍会如实计入 capacity。

### Cost Coverage 的精确定义

顶层统计按 unique graph phase，而不是某个 phase 在各个 full/tail wave 中出现的 instance 数：

- `exact_count`：该 phase 在所有被模型绑定的 wave context 中都使用 exact workload calibration；
- `mixed_evidence_count`：该 phase 自身使用 mixed evidence，或者不同 wave context 使用了不同 fidelity，
  例如 full wave exact、tail wave capacity；
- `capacity_bound_count`：该 phase 在所有已绑定 context 中都只使用 resource-capacity bound；
- `unresolved_count`：至少一个 context 无法解析该 phase；unresolved 优先于其他分类；
- `synthetic_contract_count`：所有 context 都使用显式 synthetic contract。

上述类别对每个 unique phase 互斥。`by_wave` 保存逐 context 计数，`evaluation_counts` 保存全部 phase
evaluation；因此既能看到用户摘要，也能审计 full/tail 差异。这里的 wave binding 是模型请求的 execution
context，可能同时服务 best/worst 搜索，不应直接当成物理 grid 中互不重复的 wave 数。

## 4. 输出与退出码

`--format json` 的 stdout 只有一个完整 `AdapterProfileReport` JSON。用户 kernel 的 `print`、
TileLang/TVM/CUDA/TileSight 日志以及非 UTF-8 native 输出都在 worker pipe 中按 bytes 有界捕获，不参与
错误分类，也不能污染 JSON。

| 退出码 | 含义 |
|---:|---|
| 0 | 得到合法 report，`overall_status=complete` |
| 1 | 得到合法 report，`overall_status=partial` |
| 2 | CLI 参数或 JSON 使用错误，worker 未启动 |
| 3 | 得到合法 report，`overall_status=failed` |
| 4 | worker、protocol、output-file 或显式 artifact-log 持久化失败 |
| 130 | 用户中断 |

若 worker 已原子写下 report 后才在 FFI teardown 中异常退出，CLI 仍输出该 report 供审计，但返回 4，
不会把异常吞成成功。若 report 缺失或 schema/后置条件不合法，stdout 不输出伪 report。

## 5. 错误模型

公开错误由 adapter-owned diagnostic code、开放 dotted `boundary` namespace、exception evidence 三部分
组成，例如：

```text
DEVICE_QUERY_FAILED @cuda.device_query
EXTERNAL_COMPONENT_FAILED @tilelang.compile
ARTIFACT_INVALID @tilesight.schedule
```

控制流只依赖 typed exception、返回状态和结构化产物验证，不匹配第三方 exception message 或日志文本。
第三方异常类型与有界 message 只进入 diagnostic details。`RESOURCE_EXHAUSTED` 只用于可确认的
`MemoryError`、CUDA OOM typed exception、`ENOSPC/ENOMEM/EDQUOT`；未知 SIGKILL 不猜成 OOM。

编译或 device query 失败时，已经验证的 semantic/physical facts 会保留，stage/overall status 则降级；
entry 或 semantic graph 失败且没有可信拓扑时，report 为 failed。

## 6. Worker 日志与安全边界

CLI worker 是 TileLang/TVM FFI 状态隔离，不是安全沙箱。用户文件会执行任意 Python 顶层代码，并继承
当前用户的文件、网络和 GPU 权限；只分析可信文件。

默认 worker 日志只在失败或 `--verbose` 时向 stderr 展示最多 16 KiB 尾部，内存中最多保留 1 MiB。
显式传入 `--artifact-dir DIR` 时，bounded raw bytes 会原子保存为 `DIR/cli-worker.log`；该文件可能包含
源码打印、绝对路径和环境信息，应按敏感诊断产物处理。

## 7. 常见问题

### 找不到文件、symbol 或 factory 参数不匹配

确认 `FILE:FUNCTION` 指向 factory 本身，不是它返回的 PrimFunc 名。factory 参数放在
`--factory-args`；`get_tir` specialization 放在 `--specialization`。入口失败会产生稳定 entry code，
不需要阅读 Python traceback 猜原因。

### IRModule 含多个 PrimFunc

使用 `--prim-func` 指定 GlobalVar/global symbol。系统不会自动挑“看起来像主 kernel”的函数。

### TileLang/CUDA/TileSight 不可用

TileLang 与 TileSight 目前不由本 wheel vendoring；先确保它们在运行 CLI 的 Python 环境可导入。
CUDA 编译由 adapter 在 worker 内调用 TileLang 完成，不要求用户预先传入 CUDA/cubin，但机器必须具备
对应工具链。需要只看 semantic graph 时使用 `--ir-only`。

### Device query 失败但仍有结果

generated CUDA 中恢复出的 block/thread-group/WGMMA facts仍可可信，因此 report 可能是 partial 而不是
failed。检查 physical stage 的 `DEVICE_QUERY_FAILED @cuda.device_query`，不要把 source-derived facts
误认为已经由 runtime device 验证。

### `complete` 但结果不代表当前实现一定可达

TileSight new API 搜索依赖与资源约束下的 model-feasible order。除非 report 明确给出 realized schedule
证据，`physical_attainability_validated=false`。请同时查看 `resource_order_status`、cost fidelity 和
best/worst envelope。

## 8. 版本关系

三个版本是独立合同，不按数值绑定：

- package `0.2.0`：Python/wheel 功能版本；
- report schema `0.3`：公开 `AdapterProfileReport` JSON 结构版本；
- worker protocol `1.0`：CLI controller 与短生命周期 worker 的 transport/request/failure 合同，第一个
  稳定版本。

当前 controller 只接受 report schema `0.3` 和 worker protocol `1.0`，不会未经验证地声称能读取旧版或
未来 schema。向 report 增加兼容字段可以保持 protocol `1.x`，但仍需升级 validator 明确接受对应 schema；
改变 worker argv、request envelope、report/failure 文件互斥关系或退出语义才需要 protocol major bump。

## 9. 从旧入口迁移

旧实验 runner：

```bash
python examples/profile_official_gemm_new_api.py ...
```

迁移到：

```bash
tilesight-tilelang profile kernels/gemm.py:build_kernel --gpu h200 ...
```

旧 Python PrimFunc 兼容入口：

```python
profile_tilelang_kernel(prim_func, ...)
```

迁移到文件级主入口：

```python
from tilesight_for_tilelang import profile

report = profile(
    file="kernels/gemm.py",
    function="build_kernel",
    factory_args={...},
    specialization={...},
    gpu="h200",
)
```

已有 PrimFunc 的库内集成使用显式低层 `profile_primfunc(...)`。CLI 不序列化 PrimFunc、custom registry
或 backend Python object；这类高级注入继续留在 Python API。
