# TileOps 显式 kernel 测试套件

状态：v0.3，独立设计审阅通过，工具实施中。按用户最终决定重新制定，取代未实施的 v0.1/v0.2。当前 CPU 合同测试通过，真实 TileLang 和 GPU 测例尚未执行，不能据此声称五例端到端完成。

## 1. 要完成什么

在 `tools` 集中维护测试清单，以 Op 组织测例，明确指定测试哪个 kernel、哪份源码、什么参数和输入。
Op 只是关联标签与测试范围，不再要求工具重现其默认 dispatch，不执行 Op.forward。
Manifest 仅帮助查找上游 Op、workload 和源码，不作为执行合同或前置覆盖门槛。

模型沿用现有两种输入方式：无需具体值即可确定工作量就直接分析；否则提供显式参数/必要输入值，仍无法解析则报告真实错误。
不按 kernel/Op 名称选模型，始终调用既有 `profile_source_primfunc`。

## 2. 一个源码根、一张清单

```text
tools/tileops_cases/
  cases.yaml                 # 唯一测试清单，不每个 Op/case 一目录
  snapshot.json              # 公共 upstream/commit/license/file hashes
  sources/
    LICENSE
    pyproject.toml           # 上游依赖声明；不从这里自动安装
    src/tileops/             # 整个原目录，保持字节与相对结构
  builders.py                # 少量外置 source 构建 shim，不能改算法
  inputs.py                  # 共享、确定性的输入生成方式
  run.py                     # list / check / model / cupti 入口
  README.md
```

上游冻结 `https://github.com/tile-ai/TileOPs.git` 的 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。
当前完整 `src/tileops` 有 315 个 tracked 文件，约 4.2 MB，包括 kernels、utils、backend、ops、manifest 等包内依赖。
保留完整源码结构，不只复制 kernels；不复制 `.git`、缓存、编译产物或历史实验。
上游是 MIT License（Copyright Tile-AI），原 LICENSE 和源码内既有版权声明保留。
静态检查未见 src/tileops 直接导入 tests/workloads/benchmarks；torch、tilelang 等外部依赖仍需正常安装，版本记录在验证报告，不能声称复制源码即可免依赖运行。

通过 git archive 从冻结 commit 提取，逐文件 SHA-256 写入 snapshot.json。验证可离线完成，不要求再访问原 clone。
导入使用 `sources/src`；新子进程中拒绝已加载的其他 TileOps 副本，避免跨 checkout 混用。
整个源树只能通过更新快照替换，不在原文件做修补；若以后需更改 import 或包装，放在外置 shim 并解释差异。

## 3. 清单记录什么

公共 snapshot 记录 id、upstream URL、commit、源码根、复制范围、license 和文件 hash。
每个 case 仅引用 snapshot id，不重复整份元数据。

```yaml
schema_version: tileops-explicit-cases/v1
snapshot: tileops-ec7637d9
cases:
  - id: gemm-ws-f16-8192
    op: GemmFwdOp
    kernel:
      path: src/tileops/kernels/gemm/dense.py
      symbol: GemmKernel
    builder:
      path: src/tileops/kernels/gemm/dense.py
      symbol: _gemm_kernel
      form: factory_to_jit
      arguments: {m: 8192, n: 8192, k: 8192, trans_a: false,
                  trans_b: true, dtype: float16, sm_count: 132}
      tir_arguments: {block_m: 128, block_n: 128, block_k: 64,
                      num_stages: 4, panel_size: 16}
    target: {architecture: sm_90a, device_class: H200}
    selection: explicit_test_configuration
    input_values: {}
    inputs: []              # 实施时逐 tensor 写 shape/dtype/strides/offset/recipe
    applicability: []       # dtype、对齐、shape 或规模限制，来源可追溯
```

kernel 名称和路径只定义测试范围及来源，不触发任何模型分支。
builder 明确指定实际工厂；一个包装 kernel 含多个实现时，case 明确选择某一个，**不宣称这是 Op 自动选择的默认实现**。
多 kernel Op 列多个独立 case，共用同一个 op 标签，必要中间输入由固定 fixture 生成，不相加成 Op latency。

需要调用前准备注册状态的代码用外置 shim。例如 GELU 的 op body 注册：调用原 `register_op_func` 绑定原 `GeluFwdKernel.op_func`，再调用原 `_make_unary_regcopy`；不手写/简化 GELU 表达式，不伪造 Kernel 实例，不调用其会编译的构造器。
shim 的源码 hash 纳入 case identity；其只允许组织明确 source factory、参数和必要注册，不实现 dispatch。

## 4. 构建、模型和实测

```text
case id → 清单与快照验证 → 明确 builder → get_tir
                                      → 现有 source profile → 模型结果

同一 case → 同一 builder/config → CUDA 编译 → 固定输入 → CUPTI Activity
```

model 模式不调用 Op.forward、Kernel.forward、JIT 编译或 CUDA launch，不读取编译产物。
source factory/JIT 的参数用真实签名绑定；缺失/多余参数报错，不按名字猜映射。
对 lru_cache 等包装沿 `__wrapped__` 找到第一个 get_tir 对象，不调用 JIT `__call__` 来获取 IR。
输入内容只通过现有 input_values 进入模型；不改现有 source-value 策略。

cupti 模式是明确的单独入口，允许编译并调用同一源 builder。复用现有 CUPTI 统计与对比组件，不使用 CUDA event。
保存 model/CUPTI 的 case identity、快照/adapter 版本、TIR hash、builder/config、输入生成与 shape/dtype/strides、设备/频率/采集条件。
实际单 kernel Activity 核对通过才比较；无法保持输入别名、布局或写入初值时明确不支持，不 silently contiguous。
本轮只提供工具和代表验证，不启动全仓 CUPTI；GPU 需主线协调。

## 5. 首轮明确测试范围

| case | 原上游 kernel / source builder | 规模及用途 |
| --- | --- | --- |
| GEMM WS | GemmKernel / `_gemm_kernel` | 8192³、fp16、指定 WS tile 配置 |
| GQA WS | GQADenseWsKernel / `_gqa_dense_ws_kernel` | B=1、Q/KV=8192、H=16/Hkv=4、D=128，动态长度显式绑定 |
| Sum | ReduceKernel / `_simple_reduce_kernel` | M=8192、N=8192、fp16，指定 simple leaf，不宣称自动策略 |
| GELU | GeluFwdKernel / 原 regcopy factory | N=67108864、bf16、指定 register_copy |
| GroupNorm | GroupNormKernel / `_group_norm_kernel` | 固定 M/D、affine 与参数，验证无 forward 懒构建 |

具体构建/运行参数全部进入清单。规模不适用就报告原因，不能为满足 8K 改坏输入约束。
这五项是显式代表测试，不表示已覆盖所有 Op 或原默认 dispatch。

## 6. 实施顺序与检查

1. **设计与快照范围审阅**：本 v0.3 独立 review；此前 v0.2 review 不作为本方案通过依据。
2. **快照和清单**：复制统一源树，生成 provenance，五条完整 case；检查原字节一致、路径/符号存在、参数和输入规格完整。无需 GPU。
3. **直接构建/模型工具**：实现轻量 runner、必要 shim、共享 inputs。合同测试覆盖 clean process、signature、显式值、TIR/config identity、多 case 不混用、错误透明；旧工具/模型不变。
4. **实际 source 验证**：可用 Linux TileLang 环境逐 case get_tir/模型；记录真实结果，不用 mock 冒充。GPU 不空闲不启动计时，只报告源模型完成范围。
5. **CUPTI 接口与独立代码审阅**：工具只接已存在采集方式，CPU 合同测试；实际单 case 采集待主线安排。独立 review 检查源码未改、shim 无算法替换、输入/身份/模型路径一致。不得将未执行的 GPU 检查标为完成。

任何一步无需重扫旧 735 点；本轮不改产品实现、不恢复旧 cost、不要求重新证明全仓 dispatch。

## 7. 保留的调查结果

新版 manifest 有 183 Op、652 workload。旧解析方向发现 public selector 不能独立描述所有默认分派，且 source 构建可能依赖配置分支和 elementwise body 注册。
这些仅作为为什么选择显式测试表的背景，不再作为本轮前置 gate，也不继续开发通用 forward/dispatch 解释器。
