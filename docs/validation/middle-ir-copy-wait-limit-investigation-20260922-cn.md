# Copy wait_group 上界：独立只读取证与 S3c 设计结论

日期：2026-09-22。审阅者：`/root/identity_test_fixture`。本次未修改产品或测例，未运行 GPU、NVCC 或 ptxas。

## 结论

当前把 `cp_async_wait_group` 限制为 `0..7` 是无充分依据的过度拒绝。允许精确非负整数 N，并保留最近 N 个已提交组的现有队列语义，具有明确依据。**对下述最小 S3c 边界给出 DESIGN PASS**；不是对任意整数在任意硬件/工具链上可汇编的认证，也不是目标 kernel 已端到端完成的结论。

## 主来源与本地证据

1. NVIDIA PTX 对 `cp.async.wait_group N` 定义为等待较老的已提交组完成，只留下最多 N 个最近的待完成组；N 是整数常量，该节没有 `0..7` 的操作数上界。完成/可见性只涉及相应 copy，不自动覆盖其他内存操作。[PTX 官方章节](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all)
2. LLVM 16 的 NVPTX `async-copy.ll` 包含 `wait_group 8`、`0`、`16` 的代码生成检查，并登记了 sm_80/PTX 7.0 下有条件执行的 ptxas-11.0 验证命令。这是上游测试源码证据，不是本次执行结果。[LLVM 固定版本测试](https://github.com/llvm/llvm-project/blob/llvmorg-16.0.0/llvm/test/CodeGen/NVPTX/async-copy.ll)
3. Apache TVM 提交 `5e49b343042335e32d61fdcba5d3916efb7d07ed` 移除了其 PTX 表中相同的 `0..7` 限制。提交记录报告 CUDA 13.4、sm_107a 对普通及 bulk wait 的 8、9、16、255 的接受情况。不能将该目标上的测量冒充本项目固定 H200 工具链验证；尤其 bulk.read 的额外取值结果不用于放宽普通 copy 的负数限制。[TVM 原始提交](https://github.com/apache/tvm/commit/5e49b343042335e32d61fdcba5d3916efb7d07ed)
4. 本地 TileLang 源码 checkout `tilelang-progressive-origin-20260921`，commit `2d63708c8ad57196051c4636a1167c5453c73a48`：`src/tl_templates/cuda/copy.h` 的 `cp_async_wait<N>` 对非零 N 直接生成 `cp.async.wait_group`；`src/cuda/codegen/codegen_cuda.cc` 的相应 builtin 将 IntImm 转为模板参数，未添加 7 上界。模板参数为 C++ int，不能据此声称 Python 任意精度整数均可原样传入硬件。此 checkout 是本地源码核查身份，不替代固定安装的身份校验。
5. 本项目上界有两处：`model/graph/copy_groups.py::CopyGroups.wait`、`model/graph/synchronization.py` 的 `cp_async_wait_group` 分支。可见 git 历史在检查点 `7172e15` 已包含限制，未发现引用规范的理由。当前 WGMMA 分支反而只检查 int/nonnegative；因此**不能确定历史原因是从 WGMMA 复制了限制**。而当前 NVIDIA 的 [WGMMA wait_group 章节](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group) 同样只将 N 描述为整数常量，不能把 7 称为该章节明确规定的上界。本轮不调整 WGMMA。

主会话已经在 `gdn-dh-recurrence-bwd-tl-s8192` 的真实 middle/device IR 中定位到 N=8/9；本独立会话未重新采集。这足以说明当前前端拒绝点，但仅有 device IR 不代表已经经过 ptxas 或硬件运行验证。

## 队列解释与批准的最小修改

当前算法在有 P 个 pending 组时完成最老的 `max(0, P-N)` 组，保留其余组。这个算法对于所有精确非负 N 都有定义，不按 N 分配额外空间；N 大于等于 P 时不会因此制造完成事件。

- 两处一致移除 `<=7`，保留严格 `type(N) is int`、非负、已解析精确值的要求；不接收 bool、浮点、未知值或负数。
- 不把 N 截成 7，不把 wait(N) 改成 wait_all；保留 implicit copy 路径只能 N=0 的既有边界。
- 空 commit 保留组序号；uncommitted、pending、completed 的职责不变。publication 只能发布已完成部分，不清除 pending/uncommitted，不增加跨 actor 可见性。
- 测试覆盖 N=8/9/16，pending 少于/等于/多于 N；恰好多出的老组完成而最近 N 组保留；未完成访问仍拒绝、后续 wait(0) 才完成其余组、空组序号与未提交组仍正确。保留非法类型/负数负例和旧 full/group publication 回归。
- 对原 GDN DH 配置重新走正式入口；若越过此点后出现新的访问、同步或折叠阻断，仍记录 unsupported，不计 complete。不修改成本、Work、kernel 配置或 WGMMA 协议。

硬件最大 outstanding 数、PTX 操作数可编码范围、源码中 wait 的语义阈值不是同一概念。本次批准的是修正中间 IR 队列的额外拒绝，不以未做的汇编/运行验证补足其他硬件结论。TileLang N=0 的 wait_all 模板分支是已有行为，本次不借机重写其隐式提交语义。
