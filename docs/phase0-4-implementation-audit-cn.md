# 用户入口重构 Phase 0–4：实现与审计交接

本文记录 `tilesight-for-tilelang` v0.2.0 的 Phase 0–4 实际实现、验证证据和明确未完成
边界，供外部审计使用。设计依据见
[`user-entry-compilation-calibration-plan-cn.md`](user-entry-compilation-calibration-plan-cn.md)。

## 1. 本轮完成范围

```text
Phase 0  contracts / diagnostics / provenance / timing / cache identity
Phase 1  profile / profile_tilelang_kernel / profile_primfunc 三层 API
Phase 2  explicit file:function loader + PrimFunc resolver
Phase 3  internal TileLang compile + source/binary metadata + physical enrichment
Phase 4  GPURegistry + manifest-backed CalibrationRegistry + exact key matching
```

本轮没有实现 Phase 5 的 cost-provider composition、Phase 6 CLI 或 Phase 7 TileOps
全仓扫描。特别是 calibration pack 已加载并验证，但还没有自动把 pack entry 绑定成整个
primitive graph 的 cost oracle；报告会记录 `bound=0`，默认模型使用明确标注的 capacity
fallback。`fallback_policy="strict"` 时 cost 缺失会得到 incomplete，不会静默 fallback。

## 2. Phase 0：横切 contract

实现文件：

- `models.py`：`StageResult`、`KernelEntry`、`EntryArtifact`、
  `CompilationArtifact`、`CalibrationSelection`、`AnalysisProvenance`；
- `contracts.py`：canonical JSON/hash、compile options 归一化、源码 commit identity；
- `instrumentation.py`：单调 one-shot stage timer；
- `serialization.py`：逐 dataclass field 序列化，不对 TVM FFI leaf 做 deepcopy。

关键不变量：

- `overall_status` 由 requested stages 确定性推导；entry/semantic 失败才是整体 failed；
- report 不保存 `JITKernel`、runtime module 或临时路径；
- `artifact_dir=None` 时 binary 不持久化，但仍可记录 hash、format 和 provenance；
- cache key 包含 PrimFunc structural hash、规范化 target、TileLang version/commit、TVM、
  CUDA toolkit 和 codegen options；driver 不进入当前 cubin key；
- diagnostic 使用稳定 code/category/stage；`KeyboardInterrupt` 不转换。

## 3. Phase 1–2：入口与选择边界

高层 API：

```python
profile(
    file=...,
    function=...,
    factory_args=...,
    specialization=...,
    prim_func=...,
    gpu="h200",
)
```

`EntryLoader` 只解析点名 symbol，不扫描模块。执行顺序固定为：

```text
import file
-> resolve dotted function symbol
-> bind/invoke factory_args
-> invoke get_tir(specialization) or read prim_func
-> select exact PrimFunc
```

IRModule 含多个 PrimFunc 且没有 `prim_func` 时产生
`ENTRY_PRIMFUNC_NAME_REQUIRED`；不按顺序、不按 `main` 名字猜。factory args 和
specialization 是独立命名空间。loader 支持显式 `source_root` 下的 package-relative
imports，并用 path+content hash 生成稳定隔离模块名。

中层 `profile_tilelang_kernel` 接收 kernel object；低层 `profile_primfunc` 接收已经确定的
PrimFunc。旧 PrimFunc 调用方式在 v0.2.x 仅保留为带 warning 的 compatibility wrapper。

## 4. Phase 3：编译、缓存和物理事实

`TileLangCompiler` 调用真实 `tilelang.compile`，直接读取 generated CUDA source；随后：

1. 导出精确 PTX；
2. 若可用，以兼容该 PTX version 的 `ptxas` 生成 analysis cubin；
3. 记录 cubin hash 和 `ptxas -v` resource metadata；
4. 从 TVM host packed-launch 读取 dynamic SMEM；
5. 把 CUDA source、static/dynamic SMEM 交给版本化 physical extractor；
6. 只在用户指定 `artifact_dir` 时保存 content-addressed `.cu/.cubin`。

`binary_provenance="ptxas_from_exported_ptx"` 明确表示该 cubin 由 TileLang 导出的 PTX
重新组装，用于静态资源审计；它不冒充某个 runtime backend 私下缓存的原始 binary。

编译 cache 是 analysis-source cache。命中前验证 metadata/key/source hash；若 report 指向
持久 binary，还会验证 binary hash。损坏条目产生 `COMPILATION_CACHE_CORRUPT` 并拒绝复用。

锁频 H200 的官方 GEMM 验证得到：

```text
target                  sm_90a
source SHA-256           7d898902ffffd4eb979892c8f510793eddc2885c3380d3a403b777ec57e85039
analysis cubin SHA-256   db771b29e41eec00d0d9dddfe6146396ec038dc9c6f31c510da4eaa54ce5aae7
physical block           (256, 1, 1)
registers/thread         240 (ptxas)
barriers                 4 (ptxas)
static SMEM              1024 B (ptxas)
dynamic SMEM             49152 B (host launch metadata)
resident CTAs/SM         1 (static physical-resource inference)
WGMMA                     shared_shared, m64n128k16
device                    NVIDIA H200, CC 9.0, 132 SM
```

同一 PrimFunc 的内部自动 source 和显式传入 source 产生逐对象相等的
`PhysicalLaunchFacts` 与 `OccupancyEstimate`。cold/warm analysis cache 都运行成功；warm
compile stage 为 `7.3 ms`、lowering 为 `0.9 ms`（单次观测，不作为性能 gate）。report
JSON 约 118 KB，可完整序列化并正常退出。cubin hash 是本次具体 build artifact 的内容
身份，不承诺跨重新组装稳定；可复用身份由 compiler cache key 和 source hash 决定。

## 5. Phase 4：两个独立 registry

`GPURegistry` 负责：稳定 GPU 名/alias、默认 compile target、TileSight architecture 名、
physical limits、device identity validation 和默认 calibration pack 名。它不保存 workload
cost。

`CalibrationRegistry` 负责：manifest/payload digest、pack identity、primitive exact key
matching。首个 pack 是 `h200-sm90a-1500mhz-v1`，自包含 8 个经过 CUPTI 定标的 payload：

- GEMM WGMMA SS ×4；
- Attention QK WGMMA SS ×8；
- Attention PV WGMMA RS ×8；
- single/dual-WG online-softmax；
- mixed/private/full-SMEM 三种 TMA stream。

匹配不看 phase ID 或 kernel family，只看 `(primitive, full key)`。改变 SS/RS、instruction
shape、dtype、WG/CTA context 等任一 exact 字段都不会误命中。当前不实现插值；因此也
不存在无 domain/uncertainty 的隐式 interpolation。

## 6. 验证结果

- 本地：`52` tests，`48` pass，`4` 个真实 TileLang case 因本机无 TileLang 明确 skip；
- 183 H200：`52/52` pass，无 skip；
- 真实高层 `profile(file=..., function=..., gpu="h200", device=0)`：complete；
- `ir_only=True`：compilation/physical 明确 skipped，semantic/model 保留；
- `fallback_policy="strict"` 且未绑定 cost provider：overall partial、model incomplete；
- generated source cache：cold miss 和 warm hit 均验证；
- cache corruption、binary path contract、manifest/payload digest、GPU alias/device mismatch、
  multi-PrimFunc failure、package-relative import 和旧 API warning 均有单元测试。

## 7. 请重点审计的问题

1. `profile_primfunc` 中 semantic/physical/model 的职责是否还应拆为更小 orchestration
   helper，以减少与 `analyze_tilelang_kernel` 的重复；
2. TVM host packed-call 的 dynamic-SMEM extractor 是否应独立成版本化 backend，并为更多
   TileLang execution backend 建 golden samples；
3. `CompilationArtifact.generated_device_source` 直接放入 JSON 导致报告约 116 KB；是否应
   改成默认只放 hash、通过 artifact store 可选展开；
4. pack manifest 当前是 repo 顶层 data-files；wheel/install 后的 share-directory discovery
   是否满足目标部署方式；
5. Phase 5 应如何从 graph phase 形成 registry full key，并组合 exact provider 与 capacity
   fallback，同时保持“不按 GEMM/Attention 分类路由”的边界；
6. `artifact_dir` 请求发生在已有 source-only cache entry 之后时，是重新 materialize binary
   还是让 cache 内部保存不对外暴露的 binary blob；当前实现会重新编译该 case。
