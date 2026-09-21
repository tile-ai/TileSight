# 中间层 IR：异步 copy 提交组的解析与验证

日期：2026-09-21。实验分支 `experiment/middle-ir-semantics`。
正式仓库未修改，尚未提交或推送。

## 1. `ptx_commit_group` 属于哪一层

本轮读取的是 `tirx.ptx_commit_group` 这个 TIR intrinsic，而不是 PTX 汇编文本。
它不是高层 tile 算子，而是 TileLang/TVM 在 IR 中表示异步提交协议的调用。
名字和语义面向 PTX，并不意味着获取它必须调用 NVCC 或读取 PTX。

固定 TileLang 源码的 `src/transform/inject_pipeline.cc` 会生成该 TIR 调用；
`src/cuda/codegen/codegen_cuda.cc` 随后才将它转成 CUDA 中的 `tl::cp_async_commit` 调用。
本轮仍在 `LowerTileOp` 前停止，没有为了这项解析下探到生成的 CUDA、PTX 或 SASS。

## 2. 本轮修改

1. 在调用表中登记显式 `commit_group` 的控制／同步语义。
2. 保留普通 `T.copy` 上的 `no_implicit_async_commit_wait` 属性。
   值为 1、且逻辑访问是 global→shared 时，表示由外部提交／等待管理的异步意图。
   它不是最终一定生成 cp.async 的物理证明；TileLang 对不适用的 copy 可能另选实现。
3. 在 `model/graph/copy_groups.py` 集中维护未提交请求、已提交组、已等待完成但未发布的请求。
4. `wait(N)` 等待较旧的组，保留最新 N 组；一个组可以有多次 copy，空 commit 也占组序号。
5. 只有显式完整 CTA storage barrier 发布已完成请求。barrier 不完成仍在等待中的请求，
   wait 也不代替跨线程发布同步。
6. 槽位使用范围复用现有矩形访问证明；不以整个 buffer 作为唯一槽，也不复制一套地址求解器。
7. copy 是工作量拥有者；commit、wait 是控制事件，不重复计算搬运量。
   完整协议进入现有有限事件图及官方 TileSight 成本路径。

本轮支持同一个完整 CTA 线程域的显式提交组。部分线程 actor、混合隐式提交与显式提交、
无法证明的访问范围，仍明确拒绝。原来的非管理型 `T.async_copy` 支持范围不变。
没有把各 kernel 名称作为路由条件，也没有删除依赖合法性检查。

## 3. 测试与真实测例

新增 `tests/test_managed_copy_groups.py`，15 项通过，覆盖：

- 同组多次 copy；按组而非按 copy 数量等待；空 commit。
- 不同槽同时在途、循环复用槽；同一槽过早复写拒绝。
- 缺 commit、缺 barrier、等待不充分、非法 wait 参数的反例。
- 真实 TIR 建图、事件端点、每次 copy 只计一次工作量。
- 完整协议通过已有官方成本绑定，不新增定标。

相关测试集合为 **162 passed、1 skipped**（14.54 秒），另一个不重叠的流水／访问集合为
**34 passed**（2.73 秒）。合计 196 项通过、1 项跳过，不是全仓测试验收。
跳过项为固定 TIRX 提供 Bind、不提供旧 LetStmt 的测试变体。

第二集合最初出现一个失败，原因是远端残留旧的 `test_source_pipeline_finite_costs.py`，
仍期待旧报告字符串。已经核对本地冻结 HEAD 中的原有测试，原样同步到远端后通过；
没有修改测试期望或实现来消除这个失败。

对受影响 17 例，加 GEMM、GQA、GELU、Sum 四个代表例，重新从 builder 截取中间 IR，
共 21 例，最终 **4 complete、17 unsupported**：

- 17 例全部达到 semantic complete，compute/access 工作量投影的 partial 数均为 0。
- 这 17 例尚未输出 latency，不能把解析推进当成端到端修复。
- 原有四例全部 complete；latency、II（如有）、phase 数、dependency 数与全仓基线一致。
- 没有重新采集 NCU/CUPTI，没有修改测试 kernel、目标或成本参数。

| 代表测例 | 预测 kernel-body 时间（µs） |
|---|---:|
| GEMM `gemm-ws-f16-8192` | 2356.085920 |
| GQA `gqa-ws-f16-s8192-h16-kv4-d128` | 856.017917 |
| GELU `gelu-regcopy-bf16-67108864` | 71.231390 |
| Sum `sum-simple-f16-8192x8192` | 36.049200 |

## 4. 新明确的缺口

完整 native 入口中，15 例停在有限同步证明，另两例为：

- `conv1d_kernel-explicit-f16`：非均匀 CTA 流水与驻留／wave 组合范围不支持。
- `grouped-gemm-nt-m8192-g8`：CTA 分区仍受状态相关控制／读取阻塞。

进一步从冻结中间 IR 重建值上下文，只检查默认 CTA 的同步，不重做 native 成本分析：

| 测例 | 已定位的直接缺口 |
|---|---|
| BMM | 提交组和 wait 已解析；shared 消费前没有当前 IR 可见的发布同步 |
| Conv2D | managed copy 属于分区线程 actor；当前新增协议只支持完整 CTA 域 |
| GLA decode | 同上，需要结合实际 actor 的同步协议，不可假装完整 CTA |
| GEMV smallbatch m1 | 后续访问图像不连续，现有矩形访问证明拒绝；不能当连续范围 |
| Mamba chunk scan | copy 已表现为并行 BufferStore，但 commit 仍在；未建立这些存储与提交组的关联 |

这些不是同一个问题，也不能把全部 15 项都归为缺少 barrier。

### 截取点的限制

固定 TileLang 源码 `src/transform/thread_storage_sync.cc` 的
`ThreadSyncAfterWaitGroupInserter` 明确会在后续为 wait_group 添加 shared storage sync。
因此“当前截取点没有 barrier”不等于“最终 kernel 没有 barrier”，更不等于 kernel 错误。

后续需要决定怎样取得这项事实：观察稍后的同步插入结果，或在明确的 pass 配置、版本和作用域合同下
表达编译器将补的同步。不能只见到 wait 就默认补 barrier，尤其不能忽略禁用同步插入的配置。
本轮没有擅自移动解析边界或实现这种推断。

后续已完成四例真实 pass 前后对照，见
[同步截取边界实证补充](middle-ir-thread-sync-inspection-20260921-cn.md)。
确认除 wait 后发布外，还存在缓冲复用相关同步；展开后的并行 copy 也保留循环 annotation，
但是否转换为 async copy 仍受 pass 配置与访问条件影响。

部分线程 actor 的 copy、展开 BufferStore 的提交归属和非连续访问，应分别沿现有线程域、
结构／操作归属和地址范围模块扩展，不按算子类型添加例外。

## 5. 证据

183 根目录：`/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/`。

- `middle-work-r3-copy-groups/`：21 例结果、manifest、参数、冻结 IR、bundle、native 结果。
- 上述五个诊断例的 `sync-diagnostic.json`：从冻结 IR 重建的默认 CTA 同步记录。
  此记录不是完整 launch 的性能结论。
- 本地仓库旁 `gemm-lowering-inspection-20260921/middle-work-r3-results.json`、
  `middle-work-r3-summary.json`、`middle-work-r3-manifest.json`。
- `inspect_copy_sync.py`：诊断复现脚本，读取冻结 IR，不重新 lowering 或读取生成代码。

继续沿用前一轮固定 TileOps 和 TileSight 预览版本。远端预览兼容覆盖仍需在正式迁移时整理，
本轮未做 wheel 发布验收或独立 session 审阅。
