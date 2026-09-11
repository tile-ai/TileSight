# TileOps 7435f741 扫描入口兼容性审阅

日期：2026-09-10  
审阅范围：扫描入口与测试选择，不修改 semantic、work、cost 或 TileSight 模型逻辑  
TileOps 旧基线：`95ba6cae78856ec2f610535fde3d44df198d39e8`  
TileOps 新基线：`7435f7411ec797075a9f08c3b6d08f41feb01071`

## 结论

**设计结论：DESIGN PASS，可以按本文的 B1–B6 最小方案实施。**  
**现状结论：ENTRY COMPATIBILITY CHANGES REQUIRED；修订完成前不得启动新版全仓扫描。**

新版 TileOps 仍保留了我们真正需要的两个稳定边界：

- `Kernel.__call__(*args, **kwargs) -> forward(*args, **kwargs)` 没有改变；
- 常规 kernel 仍把可分析入口保存在 `kernel`，预特化的 pointwise 仍可从 `_compiled_fn` 取得 `get_tir`/`PrimFunc`。

因此不需要重写全仓入口，也不需要改模型。但现有扫描工具现在不能启动：它把 provider 支持的旧 revision 常量当成实际 checkout revision 传入，绕过了版本拒绝；选择器又只从旧 reconciliation 的已观测测试名单选 case，会静默遗漏新版测试。二者都必须先改成显式、可核验的新版本合同。

最小方案是：保留 V1 不变，为 `7435f741` 注册一个严格的 V2 描述，继续复用已经成立的结构发现算法；driver 把实际 revision 和 source root 传给 worker，worker 独立核对后再选择 provider。首轮只以新版 GQA、GEMM、普通 pointwise 三个真实 case 证明入口合同，然后进入全仓扫描。无需在开始扫描前逐项审完 238 个静态 class。

## 1. 两版接口核对

### 1.1 仍可复用的合同

对 `git show 95ba6cae:src/tileops/kernels/kernel_base.py` 与新版本源码的比较表明：

| 边界 | 95ba6cae | 7435f741 | 判断 |
|---|---|---|---|
| kernel 执行入口 | `Kernel.__call__` 调 `forward` | 相同 | 现有 `Kernel.__call__` 拦截仍成立 |
| 常规构建结果 | 实例的 `kernel` | 仍广泛使用 | 可继续按结构找 `get_tir`/`prim_func` |
| elementwise 预特化结果 | `_compiled_fn` | `_StrategyKernel` 仍设置 `_compiled_fn` | 继续优先读取 `_compiled_fn` 正确 |
| split/no-split decode | `no_split_jit`、`split_jit` | 新版仍使用这两个 surface | 可以保留经新版本复核的选择规则 |
| Op 到 kernel | `get_or_build_kernel` 后调用 Kernel | 仍成立 | 仍在真实 kernel 边界截获，不统计 Op 前处理 |

新版 `Kernel.__init__` 新增 keyword-only `device_index`，`_check_arch` 改为实例方法；这影响 kernel 的构造环境，但不改变已经构造完成后的入口抽取。`Op.get_or_build_kernel` 现在要求显式 `inputs`，并允许 optional input 的 `None` 占位；现有 hook 把收到的 `inputs/key/build` 原样转发，因此不是入口算法变更。不过应有一条新版本 hook 测试锁住 `None` 槽位和 `device_index`，防止工具 wrapper 以后丢参。

三个代表性结构也与通用算法吻合：

- `GQADenseWsKernel` 把主 kernel 放在 `self.kernel`；未启用 RoPE 时是单一入口；
- `GemmKernel` 把 `_gemm_kernel(...)` 的结果放在 `self.kernel`，具体 tile 参数继续来自 `config`；
- elementwise `_StrategyKernel` 把由 `config` 特化后的结果放在 `self._compiled_fn`。

这说明“按实例上真实 TIR surface 找入口”的方向没有失效。

### 1.2 不能跨版本默认继承的内容

现有 `TileOpsEntryProviderV1` 不只是一个通用反射器。以下内容明确绑定 `95ba6cae`：

- `_UNMATERIALIZED_ENTRY_DISPOSITIONS` 中的 class 全名、动态 factory 名及多 launch 解释；
- split/no-split 的 runtime 选择条件；
- config 到 builder 参数的 alias；
- `source_surface_id` 中的 revision/V1；
- candidate validator 对 `SUPPORTED_TILEOPS_REVISION`、`PROVIDER_VERSION` 的硬编码。

新版已经发生模块移动和类名变化，例如新增 `attention.gqa_dense.GQADenseWsKernel`、`gemm.dense.GemmKernel` 和重组后的 elementwise 基类。即便结构算法仍适用，也不能把旧表和旧 identity 冒充为新版本结论。

## 2. 当前确定阻断

### B1. worker 伪装了实际 revision

`large_tileops_scan_worker.py` 当前执行：

```python
TileOpsEntryProviderV1(
    tileops_revision=SUPPORTED_TILEOPS_REVISION
)
```

被扫描 checkout 的 revision 没有进入 provider。这样在 `7435f741` 上也会错误通过 V1 的 revision gate。`tileops_scan_pytest_plugin.py` 与 CUPTI plugin 中还有同型的常量替代；虽然 large worker 会替换前者的 `_profile_kernel`，后续独立 CUPTI pass 仍会踩到同一问题。

### B2. V1 candidate 校验器无法表达合法 V2

`validate_encoded_entry_candidate` 直接要求旧 revision 和 `PROVIDER_VERSION == "1.0"`。只新建 provider 类但不改校验路由，生成的 V2 证据仍会在序列化/复核时被拒绝；若继续写成 V1，则身份是假的。

### B3. 新版本的版本专属规则尚未冻结

旧 `_UNMATERIALIZED_ENTRY_DISPOSITIONS` 不能沿用。首轮不必补齐新版本所有动态入口：V2 可以先只启用通用 surface 发现，以及经源码和真实 case 验证的 split/no-split 规则；找不到 surface 的 kernel 应诚实返回 `opaque`，由全仓报告形成待办。关键是 V2 不能暗中查询 V1 的 class-name 表。

### B4. case 选择会静默漏掉新测试

`select_large_tileops_cases.py` 先把 collection 限制到旧 reconciliation 的 `representative_test_ids` / `observed_test_ids` 前缀。新版已有约 4387 个测试、1514 个测试函数；仅复用旧名单不能称为新版全仓扫描。

必须提供显式的 collection-wide 模式：从本次新 collection 全集选择满足规模门槛的参数 case。旧 dispatch 只能作为“历史提示”，不能作为准入条件，也不能预填本次 `expected_kernel_classes`。实际 kernel class 必须由本轮 `Kernel.__call__` 截获。

### B5. 动态 TIR 的 workload 值没有进入正式调用

新版 dense GQA 的 `seq_len_q`、`seq_len_kv` 是 `T.dynamic`，并未保存为 `GQADenseWsKernel` 实例标量；当前 worker 又明确不把 wrapper 参数伪装成 PrimFunc ABI，这是正确的。但它调用 `profile_source_primfunc` 时没有传现成的 `input_values`，所以入口即使解析成功，work 数值也可能不闭合。

最小修复不是按 kernel 名猜 shape，而是让 case inventory 可选地携带显式 `model_input_values`，worker 原样校验并传给 `profile_source_primfunc(input_values=...)`。首个 GQA gate 使用已核实的 Q/K/V/O shape（`seq_len_q`、`seq_len_kv` 均满足本轮 8K 规则）。没有可靠映射的 case 记录为 `workload_values_unavailable`，不要把 runtime tensor 位置强行映射为 TIR 参数。

### B6. 扫描证据没有完整冻结执行入口

driver 已核对 inventory revision，并冻结 adapter `src` 与 TileOps `tests`；但它没有：

- 拒绝 dirty TileOps checkout 或冻结 TileOps `src` 内容；
- 把实际 revision/source root 显式传给 worker；
- 冻结本轮实际使用的 selector、driver、worker 和 pytest plugin。

这会允许同一 `freeze.json` 名义下使用不同入口工具或未提交的 TileOps kernel 源码。最小做法是 clean-check 加 TileOps `src` hash，并在 freeze 中记录这几个直接工具文件的 hash；无需扩成全仓 manifest 系统。

## 3. 最小版本正确接入方案

### 3.1 产品侧：只增加版本化入口描述

在 package-private `_tileops` 边界完成以下最小变化：

1. 保持 `TileOpsEntryProviderV1`、旧常量及旧测试完全不变。
2. 把已证明通用的 surface 发现/物化代码抽成私有共享实现，版本数据通过 descriptor 提供，而不是从模块全局常量读取。
3. 注册 `7435f741 -> TileOpsEntryProviderV2` 的精确映射；未知完整 SHA 继续 fail closed。
4. V2 具有自己的 `supported_revision`、`provider_version`、surface ID、rule table 和 alias 表。初始 unmaterialized 表允许为空；opaque 是有效扫描结果。
5. candidate validator 根据 payload 中的 provider id/version 找到已注册 descriptor，再核对 revision、identity schema 和 digest；不能继续拿 V1 全局常量校验所有版本。

这属于产品兼容变更，因为正式 source analysis 的入口身份必须真实。它不改变 semantic tree、phase、work 投影、cost oracle 或 TileSight assembly。

### 3.2 工具侧：传递事实，不再传支持常量

`run_large_tileops_scan.py` 已经取得真实 `git rev-parse HEAD`。它应：

1. 核对完整 SHA、clean 状态、TileOps `src/tests` hash；
2. 设置明确的 `TILESIGHT_TILEOPS_SOURCE_ROOT`，并通过 worker 参数传完整 SHA；
3. worker 从被导入的 `tileops` 文件位置反查 source root，并再次计算 checkout SHA；
4. 要求 driver SHA = inventory SHA = imported source SHA = provider supported SHA = resolution/candidate SHA；
5. 每条 observation 保存这些身份及 provider id/version。

`large_tileops_scan_worker.py` 应调用严格 provider registry，而不是直接构造 V1。用于后续 CUPTI 配对的 plugin 也必须消费同一实际 revision。不能把环境变量的值本身当成已验证事实。

### 3.3 选择侧：新 collection 是事实来源

为 selector 加一个明确、互斥的 `collection-wide` 路径：

- 遍历新 revision 的 collect 全集；
- 只按参数/显式 recipe 证明 `>= 8K`，不按旧 kernel family 路由；
- 此时 `expected_kernel_classes` 为空或标为历史提示，不参与 gate；
- 同一测试的变体可先按公开参数去重，但不能按旧 kernel class 去重；
- 执行后按真实截获 class 对账 238 个静态候选；没有可执行 8K fixture 的 class 保留 coverage gap。

静态清单的 238 是候选 class，不是 238 个可运行 kernel，也不是首轮成功率分母。`kernel-test-calls.json` 中只有少量 literal-replayable 的直接 kernel 构造；它适合发现缺口，不足以替代 pytest fixtures。

## 4. 进入全仓前的验证范围

### Gate E0：纯 CPU/合同测试

- V1 对旧 SHA 行为和 identity 不变；
- V1 拒绝新 SHA，V2 拒绝旧 SHA，registry 拒绝未知 SHA；
- V2 encoded candidate 可重算 identity，篡改 revision/provider/version/script digest 均失败；
- V2 不会读取 V1 的 unmaterialized disposition；
- 使用与新版相同的结构对象验证 split/no-split 选择；未被 V2 证明的动态 factory 保持 `opaque`，不为提高覆盖率推测入口；
- hook 完整转发新版 `get_or_build_kernel(inputs including None, key, build)`；
- driver/worker 任一 revision 或 source-root 不一致即在 profile 前失败；
- collection-wide selector 能选到一个只存在于新版、旧 reconciliation 不含的测试。

### Gate E1：H200 三个真实 case

从固定 `7435f741` checkout 的官方测试中各取一个满足本轮规模合同的 case：

1. 新版 `GQADenseWsKernel`，不启用 RoPE，显式提供经审计的动态 shape input values；
2. `GemmKernel`，保留实际 config，证明 builder kwargs 与生成 TIR 一致；
3. 普通 Add pointwise，证明优先使用预特化 `_compiled_fn`。

每个 case 必须证明：

- 截获对象正是本次 `Kernel.__call__` 将执行的对象；
- resolution 恰有一个 candidate；
- candidate 的 PrimFunc script digest 可在同一 config 下复算；
- observation 中的实际 revision/provider/source root 闭合；
- `profile_source_primfunc` 消费该 candidate，而不是重新发现另一个入口；
- GQA 的 `input_values` 来自显式 case recipe，不来自 class-name 猜测。

这里只验证入口和 source model 可到达，不以 latency 精度为 gate。

### Gate E2：复用 E1 证据后进入全仓

E1 的三个真实 case 同时就是小分片，不再重复执行。split/no-split 和预期 opaque 使用 E0 的 CPU 真实结构/反例验证；未能证明的新动态入口保持不支持，不为此增加另一轮 GPU gate。E0/E1 的状态分类、identity 和失败边界稳定后，即可启动 collection-wide model scan。扫描期间只记录新 opaque、multi-launch、work value、semantic 或 cost 缺口，不做逐 case hotfix。

后续 CUPTI pass 只配对本轮已保存且身份闭合的单 kernel case；不能复用旧 revision 的 dispatch 身份。

## 5. 变更边界

### 纯工具/测试兼容

- driver/worker 的实际 revision 与 source-root 传递；
- collection-wide selector；
- case-level `model_input_values` recipe；
- freeze 中的直接工具与 TileOps source hash；
- 三例 H200 入口 gate 和负向测试；
- 扫描结果的 coverage-gap/opaque 记录。

### 必要的产品变化

- 精确 revision 到 provider descriptor 的私有 registry；
- V2 入口描述；
- 不依赖 V1 全局常量的 encoded-candidate 校验。

### 本轮禁止变化

- semantic handler、work 分类和 phase 划分；
- cost component、microbenchmark 和 TileSight 调用逻辑；
- 为某个新版 kernel 增加 family 判断；
- 为提高成功数把 unknown revision、opaque 或 multiple 强行当 single；
- 先动态跑全仓以生成 selector 的允许名单。

## 6. 审阅判断

上述 B1–B6 是启动可信全仓扫描前的确定问题，采用的最小设计通过审阅。其中 B1–B4 会直接造成版本伪装或覆盖遗漏，B5 会让代表性动态 GQA 虽有 TIR 却无法闭合 work，B6 会使结果无法证明来自冻结源码和冻结工具。

修复范围仍然很小：一个严格 V2 descriptor/registry、一条实际 revision 传递链、一个 collection-wide 选择模式、一个已有 `input_values` 参数的工具接线，以及相应 gate。完成 E0/E1 后即可进入扫描；不应把“兼容新 revision”扩写成全库入口重构，也不应在扫描前枚举解决全部 238 个静态候选。
