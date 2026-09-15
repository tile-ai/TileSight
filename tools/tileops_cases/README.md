# 固定源码的 TileOps kernel 测例

这里维护一张明确的测试表，不重现 TileOps 的默认 Op 分派。Op 名称用于组织测例；实际分析对象始终是表中指定的 kernel 和参数。

## 目录与来源

- `cases.yaml`：唯一测例清单。记录 Op、kernel 路径与符号、builder、配置、输入 shape/dtype/strides、必要的输入值和生成方法。
- `snapshot.json`：公共来源、上游 commit、许可证和逐文件 SHA-256。
- `sources/src/tileops/`：上游整个包，保持原目录和字节不变，包括 kernel 需要的包内依赖。
- `sources/LICENSE`、`sources/pyproject.toml`：原许可证与依赖声明。
- `builders.py`：外置的构建准备代码，不修改上游算法。
- `inputs.py`：共享的确定性输入生成。
- `core.py`、`run.py`：验证清单、调用 builder、运行正式模型接口和独立采集。

上游为 `https://github.com/tile-ai/TileOPs.git`，固定版本 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`，MIT License。快照共 317 个文件，其中 315 个来自完整 `src/tileops`。不包含 Git 历史、测试输出或编译缓存。

## 当前测例

| Case | Kernel | 参数 | 选择含义 |
|---|---|---|---|
| `gemm-ws-f16-8192` | GemmKernel | M=N=K=8192，FP16，128×128×64，4 级流水 | 明确指定 WS 配置 |
| `gqa-ws-f16-s8192-h16-kv4-d128` | GQADenseWsKernel | B=1，S=8192，H=16，Hkv=4，D=128，FP16 | 明确指定 WS 配置，无 causal/softcap |
| `sum-simple-f16-8192x8192` | ReduceKernel | 8192×8192，FP16，行归约 | 明确指定 simple 叶 kernel，不声称是 Op 默认 |
| `gelu-regcopy-bf16-67108864` | GeluFwdKernel | 67108864 元素，BF16，regcopy | 使用原始静态 op_func |
| `groupnorm-affine-f16-m8192-d256` | GroupNormKernel | M=8192，D=256，FP16 | 直接分析已经展平的 kernel 输入 |

这些是初始代表性测例，不是全仓覆盖证明。没有适用大输入的 kernel 不会被强制放大。多 kernel Op 后续应逐个列入清单，并独立准备输入，不能把多个 launch 合并成一个 kernel 时间。

2026-09-15 已在 183 的 Linux 环境中隐藏 GPU，完成这五例的真实 `get_tir` 和正式模型分析（5/5 输出 latency），并通过独立结果审阅；19 项合同测试通过。此次未执行 CUPTI，不作精度结论。参数、预测值与证据位置见[验证记录](../../docs/validation/tileops-explicit-cases-20260915-cn.md)。

随后通过仓库外实验包装复用现有 runtime，完成五例的 NCU 采集、独立报告及联合分析，详见[NCU 验证记录](../../docs/validation/tileops-explicit-cases-ncu-20260915-cn.md)。该五例记录不包含 CUPTI。现在包装已固化为下述工具入口，并补充一例 GELU 的 NCU/CUPTI 定向验证，见[工具验证记录](../../docs/validation/tileops-runtime-tools-gate-20260915-cn.md)。联合结果不保证改善误差，NCU 异常比率及反馈边界在记录中单列。

## 使用

从 adapter 仓库根目录运行。`list/check` 只需要 Python 和 PyYAML，不导入 TileOps/TileLang，也不访问 GPU：

```bash
python -m tools.tileops_cases.run list
python -m tools.tileops_cases.run check
python -m unittest tests.test_explicit_tileops_cases -v
```

真实模型分析另需已安装本项目、TileLang、Torch 和正式 TileSight 依赖；依赖声明见项目根目录及快照的 pyproject。复制源码不能替代这些外部依赖。建议使用已有 Linux 分析环境：

```bash
python -m tools.tileops_cases.run model \
  --case gemm-ws-f16-8192 --output /tmp/explicit-gemm-model \
  --tilesight-source-root /path/to/TileSight
```

每个 case 启动新 Python 进程，直接走 `factory → get_tir → profile_source_primfunc`；模型进程设置 `CUDA_VISIBLE_DEVICES=''`。不调用 Op.forward、Kernel.forward、JIT 的执行入口，也不调用 CUDA 编译。GELU 外置 shim 只注册原始 `GeluFwdKernel.op_func`，以绕过原 Kernel 构造函数中的编译，不复制其算法。

`input_values` 原样传给既有正式接口：静态信息足够则直接分析，否则使用清单显式值，仍不足就报告失败。首批只有 GQA 需要绑定动态长度，来源是 Q/K 的 shape；工具检查二者一致。当前 fixture 仅实现连续浮点张量和 normal/ones/zeros 配方。需要其他 dtype、tensor 内容作为 workload 输入、非连续布局的后续测例，要先增加明确的共享 fixture 及一致性检查，不能静默生成不同输入。

## 单 case CUPTI 对比（当前未执行）

这是显式的独立命令，必须先有同一份源码及参数的完整模型结果，并确认 GPU 空闲。不会自动启动全仓测试：

```bash
python -m tools.tileops_cases.run cupti \
  --case gemm-ws-f16-8192 --model /tmp/explicit-gemm-model \
  --output /tmp/explicit-gemm-cupti --device 0 \
  --expected-uuid GPU-REPLACE-ME --expected-sm-clock 1500 \
  --expected-mem-clock 3201 --captures 20
```

设备 UUID 必须显式给出；频率参数可选，未给时只记录实际频率，不声称锁频。源树、配置、输入表、adapter commit、工具文件及高层 TIR 身份与模型结果必须一致；只有此路径才调用 JIT compile。使用固定 CPU seed 生成输入，在采集前准备互不复用地址的副本，通过 `nsys` 的 CUPTI Activity 统计 kernel 时间，不使用 CUDA Event。

采集区间只调用该编译 kernel；summary/trace 必须只有一个 kernel 身份且次数完全吻合，否则不生成成功比较。当前不通过 compiled CUDA 文本匹配名字，也不捕获 Op 的 Torch 数据准备。输出内存由 TileLang JIT 管理；若其引入额外 CUDA kernel，该严格单 kernel 检查将失败，不会混进统计。

## 输出与失败

输出目录必须为空且在套件目录外，旧证据不会覆盖。

- 模型：`kernel.tir.txt`、`profile.json`、`result.json`、`process.json`、`worker.log`。
- 采集：`capture.json`、`activity.nsys-rep`、CUPTI CSV、`comparison.json` 与进程记录。
- `result.json/capture.json` 中保留失败发生的边界、异常类型和原始信息。没有入口、参数不全、get_tir 失败、模型不完整和采集失败不能记成零时间。
- `identity` 保存完整 case、snapshot digest、TileOps/adapter commit、工具内容 hash 与高层 TIR hash，便于确认比较的是同一实例。

修改上游版本应通过 `import_snapshot.py` 从新的固定 commit 生成全新快照，并审查清单和源码差异。该工具拒绝覆盖已有 sources；不要直接修改 vendored 源码。当前所有新增代码均在 tools/tests/docs，不改变模型、解析器、cost 或 TileSight。

## NCU 独立报告、联合分析与批次测试

新增的 `ncu.py/source_entry.py` 固化已验证的外置包装，继续复用 `runtime/` 的正式 manifest、collector、standalone report 和 joint 接口，没有第二套 runtime 模型。

```bash
# 静态全仓来源清单：不导入 TileOps，也不执行 GPU。
python -m tools.tileops_cases.inventory --output /tmp/tileops-inventory.json

# 指定设备，依次运行源层模型、NCU、联合模型和 CUPTI。
# 不加 --case 表示执行 cases.yaml 全部显式测例，不代表所有上游 kernel 已有测例。
python -m tools.tileops_cases.batch \
  --output /path/to/new-batch \
  --tilesight-source-root /path/to/TileSight \
  --expected-uuid GPU-REPLACE-ME \
  --expected-sm-clock 1500 --expected-mem-clock 3201 \
  --ncu /usr/local/cuda-13.2/bin/ncu --nsys nsys \
  --case gelu-regcopy-bf16-67108864
```

先安装本项目和 `runtime/` 包，或将仓库根、`src`、`runtime/src` 加入 PYTHONPATH。批次为子进程设置这些路径；模型子进程隐藏 GPU，runtime 子进程限定显式 UUID。`--model-only` 只生成纯模型结果，不采集。输出目录必须不存在；TMPDIR 使用本次目录下 `tmp/`，不访问共享 `/tmp/nvidia`。

NCU 默认沿用五例验证条件：application replay、cache-control=none、clock-control=none、5 次预热、一次目标采集。可显式传 `--replay-mode`、`--cache-control`，条件写入请求；改变条件不应声称沿用旧测量。CUPTI 仍是固定输入配方的独立地址副本计时，两种采集缓存条件分别记录，不宣称完全相同。

底层单步入口为 `python -m tools.tileops_cases.ncu prepare|probe|capture`。prepare 可加 `--baseline` 对照已有 PrimFunc 入口结果，要求 TIR SHA 与模型 latency 一致；不提供时直接生成新的正式模型报告。probe/driver 保留原 JIT 的 out_idx、pass_configs、compile_flags，另记录实际 target/backend 和真实导出符号。actual 输入、输出和显式动态形状均核对后才出具 receipt。

每个 case 保留 `model/`（source、manifest、profile、编译记录、NCU 原始文件、独立与联合报告）、`cupti/`（原始 Activity 与比较）和 `case-result.json`。批次的 `results.json/csv` 分别列 source/model/compile/NCU/joint/CUPTI 状态、预测时间、CUPTI 中位数和误差；`selection` 保留观测采用/拒绝原因，不将 102% 命中率修正后回灌。

设备忙、设备/频率不符合、权限类进程失败、超时停止批次并保存此前阶段。collector 的失败若缺少结构化原因，也保守停止，不解析日志猜测权限；缺失指标导致 partial 或 joint 单独失败不妨碍独立 CUPTI。后续应在检查问题后用新输出目录显式选择剩余 case，不覆盖或自动重放旧结果。

全仓 inventory 分别统计 manifest Op、源码 Kernel 继承类声明（包括基类）、Op→kernel 关联和实际 case。无显式 fixture、静态来源关系不明的条目完整保留；一个共享 factory 的 case 通过不代表所有 Op/配置都通过。`coverage.json` 的分母不会把这些缺口隐藏。新增合法 case 时更新中心表与共享 fixture，不改上游算法，不执行 Op.forward 来补入口。
