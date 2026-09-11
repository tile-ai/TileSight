# TileOps 7435 入口兼容实现独立审阅

> 审阅日期：2026-09-10  
> 审阅范围：TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071` 的最小扫描入口、测例选择、模型/CUPTI 配对链路  
> 结论：**CODE PASS**

## 1. 最终结论

本轮已列出的 B1–B4 阻断项均已关闭。在本次有限范围内，未再发现会使正式扫描拿错 TIR、使用错误动态取值、串用源码，或把模型结果配给错误测例的具体缺陷。

可以在当前候选代码上重新冻结清单，执行 Add、GQA 和 GEMM 三个入口 gate，然后开始全仓扫描。这三个 gate 检验的是入口和身份链，不是延迟准确度。

## 2. B1–B4 发现与关闭证据

### B1：旧 worker 把“支持的版本常量”当成“实际导入的版本”

原风险是在新 TileOps checkout 上仍调用 V1 provider，从而让版本检查形同虚设。

现在：

- `tileops_checkout.checked_entry_provider()` 从实际导入的 `tileops` 模块反查源码根目录和 Git full SHA；
- 声明的 revision、实际 revision、导入根目录和 kernel class 源文件必须相互一致；
- provider 只按 full SHA 精确选择，未登记版本直接拒绝；
- V1 和 V2 有独立 descriptor，V2 不继承 V1 的 class disposition 表和 split 选择规则。

结论：已关闭。

### B2：捕获到的 `kernel.kernel` 不一定是 `forward()` 真正执行的入口

审阅中找到了具体反例：新 `GemmKernel` 保存的默认 builder 与 `forward()` 根据 `coop2` 等配置重建的实际入口不同。原实现会为该测例建错 TIR。

现在：

- V2 对 singleton 和 `_compiled_fn` 也要求 `forward` 的直接 surface 证据，不能仅因实例上存在属性就视为执行入口；
- V2 对已证实会重建入口的 `GemmKernel` 在 discovery 前明确拒绝，返回 `forward_rebuilds_entry`；
- V2 关闭了尚未证明可迁移的 split/no-split 推断；
- CUPTI 路径还会比对实际执行 JIT kernel 的 PrimFunc digest 与模型 PrimFunc digest。

结论：已关闭。GEMM 本轮正确的验收结果是“入口未支持，不产生 TIR/延迟”，而不是用默认 builder 伪造成功。

### B3：临时目录、外部 fixture 和 pytest nodeid 可能串源码或测例

现在：

- 正式 TileOps tests 和 adapter fixtures 是两个显式受信根；
- 清单保存 `root_kind + relative_path + sha256`，执行时在当前 checkout 重新解析并校验 digest；
- 稳定 test ID 使用 `tests/...` 或 `tools/fixtures/...`，与 pytest 的原始 nodeid 分开，不含临时 clone 绝对路径；
- worker 对实际 collect 到的 item 重算 canonical ID，再做唯一选择；
- collection、model run 和 CUPTI run 分别重查 TileOps tests/source、adapter source 和 tools source 冻结值。

结论：已关闭。

### B4：动态 TIR 取值、model record 和 CUPTI record 可能串配

现在：

- `model_input_values` 由 revision-bound、canonical-test-ID-bound 的显式表提供，不从 kernel 名字猜测；
- 非空动态取值进入 `stable-tileops-workload-identity/v3` 和 case ID，不同取值不会共用身份；
- GQA fixture 与显式表都固定 `seq_len_q=8192`、`seq_len_kv=8192`，且 fixture source 参与 digest 冻结；
- CUPTI driver 要求 progress 中的完整 observation 与独立 case JSON 结构相等，runtime 再重建同一 stable identity、semantic entry identity 和 PrimFunc digest；
- reuse 路径也比对 parameter overrides、model input values、fixture parameters 及冻结源集。

结论：已关闭。

## 3. 现有验证

独立复跑：

```text
93 passed, 1 deselected
```

其中包括 V2 provider/bridge 和 CUPTI validation 测试。被单列的测试是旧 Stage-7 manifest 对当前工作树的历史 source digest/size 校验；它反映已知的存档漂移，不是新 bridge 的功能失败，本轮没有修改历史 manifest 来“做绿”。

最新 collection-wide 清单为 695 cases，已带 exact revision、canonical ID、test source set 和 GQA 显式 input values。这是待执行清单，不应表述成已覆盖 695 个 kernel。

## 4. 正式 GPU gate 的预期

- Add：V2 应证明唯一入口，产生完整 TIR 和模型结果。
- GQA：使用 D=128、Q/KV=8192 的真实 Op fixture 和显式 dynamic input recipe，产生完整 TIR 和模型结果。
- GEMM：捕获真实 `GemmKernel`，但因 `forward_rebuilds_entry` 明确返回未支持，TIR 和 latency 必须为空。

此前的 GQA 远端成功数据是 pre-final evidence；由于 stable identity 和 source locator 后续发生了变更，正式证据必须基于最终 freeze 重跑，不得复用该旧结果。

## 5. 非阻断边界

1. V2 的 forward surface proof 故意只覆盖已证明的直接调用结构。wrapper、alias 或复杂分支暂时返回 opaque；这是 fail-closed 边界，不是扫描前需要扩充的解释器。
2. 显式 dynamic input table 是受审计的输入事实，不是对任意 fixture 参数的通用自动证明。当前 GQA 条目已由固定 fixture 内容和 source digest 绑定；以后增加新动态条目时应逐条审计。
3. `test_source` 仍保留便于本地调试的绝对 `path`，但跨 clone 身份和执行已只依赖 root kind、relative path 和 digest。如果对外发布扫描 artifact，可在发布层移除该调试路径，避免暴露本地目录。
4. 当前 source-set 冻结覆盖 Python 源码。若以后 fixture 依赖外部数据文件，需将它们显式加入输入 recipe 和 freeze；这不影响本轮三个 gate。

## 6. 裁决

**CODE PASS**

无剩余阻断项。最新 695-case 清单和 GQA 显式取值表应随候选代码一起冻结；冻结后可立即执行三例 GPU gate，并在通过后启动全仓扫描。
