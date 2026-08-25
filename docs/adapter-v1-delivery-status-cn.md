# Adapter v1 交付状态

本文记录 graph-first adapter 首个纵向切片的可验证完成度。设计契约以
[`graph-first-adapter-design-cn.md`](graph-first-adapter-design-cn.md) 为准。

## 已完成

- `AnalysisPlanBundle` 分开保存 semantic graph、schedule intent、physical facts、
  realized facts、model result；节点使用结构稳定 ID，事实带 provenance。
- TileLang semantic TIR 做全树 census；已知节点 registry decode，未知 executable call
  保存为 `OpaqueOp`，并保留 buffer 引用和拓扑位置。
- semantic TIR 与 generated CUDA/cubin 的权威边界已固化；logical threads 不会被
  lowered physical threads 覆盖，partial extraction 产生 coverage/diagnostic。
- primitive graph 可表达 RAW/WAR/WAW、effect、pipeline buffer、carry、finite/periodic
  region；未识别 cost 返回 structured incomplete。
- graph 可稳定 lower 到 TileSight new API，并保存 Plan node 与 TileSight phase 的双向
  映射、best/worst witness 和 order envelope。
- 公共入口为 `profile_tilelang_kernel`；默认不要求用户指定 GEMM/Attention family，
  不输出 best/worst 中点，也不把 model-best 标作物理可达。

## 三个纵向切片

| Case | 自动链路 | 数值含义 |
| --- | --- | --- |
| GEMM | 真实 TIR、physical enrichment、校准 cost、TileSight DAG、outcome | 锁频 H200 steady slope 相对 CUPTI 低估 1.41%；固定边界差约 4.565 us，仅记录 |
| elementwise/reduction | 真实 TIR、自动 finite region、4/4 decode、TileSight outcome | 4/4 cost coverage；body 1.049 us、含默认 launch 3.049 us，均为 capacity-bound，不宣称 calibrated latency |
| softcap Attention | 真实 TIR、自动 KV periodic region、23/23 decode、TileSight outcome | 23/23 cost coverage；II 605.795 ns，物理 grid 两波 body 6.061 us，属于 capacity-bound；校准后的 H200 双-WG envelope 是独立显式审计 DAG |

可复核输出：

- [`adapter-v1-gemm-outcome-remote.json`](../artifacts/adapter-v1-gemm-outcome-remote.json)
- [`adapter-v1-elementwise-outcome-remote.json`](../artifacts/adapter-v1-elementwise-outcome-remote.json)
- [`adapter-v1-softcap-outcome-remote.json`](../artifacts/adapter-v1-softcap-outcome-remote.json)

最终回归：本地共发现 33 项，29 项通过、4 项因本机没有 TileLang 明确 skip；183 锁频
H200 服务器的真实 TileLang/TileSight 环境 33/33 通过。性能计时证据均采用 CUPTI
activity。

## v1 不声称完成的事项

- 不声称 TileOps 全仓 decoder/cost/lowering complete；
- 不声称 TileSight 搜到的 best order 在已编译 kernel 上物理可达；
- 不通过 kernel-level fit、NCU effective utilization 或 best/worst 中点补齐缺口；
- 不声称双 consumer-WG Attention 已经从 TileLang 编译产物全自动还原；
- 不把上游 TileLang 退出期的 TVM FFI 析构崩溃误判为分析结果失败。

## 下一阶段 gate

TileOps full-repo 扫描采用 concrete-specialization manifest，输出 semantic census、decoder、
cost key、physical pattern、lowering/solve 五类 coverage。新增支持按出现频率、critical-path
影响和阻断程度排序；每个修复都需要最小 reproducer、unknown preservation 和真实 TileLang
回归。只有这一轮完成后才能声明 TileOps-complete coverage。
