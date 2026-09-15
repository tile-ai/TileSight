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
