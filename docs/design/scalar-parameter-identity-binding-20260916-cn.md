# 外部标量参数身份绑定

状态：独立设计及代码审阅通过，实施与验证完成；见[验证记录](../validation/scalar-parameter-identity-binding-20260916-cn.md)。基线 `37c7075`；仅处理参数绑定，不处理 GatedDeltaNet。

## 1. 事实与边界

固定 TileOps `ec7637d9bc886aceb861a4c99782ac9b42c614cf`、TileLang v0.1.12 的 get_tir 检查发现：

| 测例 | Python 输入名 | TIR 参数身份（从 0 开始） |
|---|---|---|
| mhc-pre | alpha_pre / alpha_post / alpha_res | 5 / 6 / 7；显示名都是 alpha，float32 |
| mhc-pre | sinkhorn_repeat / sinkhorn_eps | 11 / 12；显示名 sinkhorn_repeat / eps |
| unmapped-mha-decode-nosplit-8192 | real_seqlen_kv | 3；显示名 seqlen_kv，int32 |
| unmapped-mha-decode-split-8192 | real_seqlen_kv | 3；显示名 seqlen_kv，int32 |

语义表达式已经保存 parameter_index，问题在输入和下游重建采用名字。不能修改 TIR、合并同名参数、根据名称猜测别名，或者按 kernel 类别补丁。参数身份只在当前 PrimFunc/语义快照内有效，不是跨版本 ABI 保证。

## 2. 公共输入

保持已有 input_values 对象和无歧义名称输入，新增显式标量描述：

```json
{"alpha_pre": {"kind":"scalar", "parameter_index":5, "dtype":"float32", "value":0.1},
 "alpha_post":{"kind":"scalar", "parameter_index":6, "dtype":"float32", "value":0.2}}
```

外层 key 是用户标签，不用于确定参数；parameter_index 必须对应根语义元数据的 scalar_parameters，dtype 必须匹配。只接受上述四个字段，拒绝未知字段、bool/负数/非整数 index、tensor 参数、未知 index、非有限 value、整数类型的小数及超范围值。声明格式由统一解析函数验证，不能在工具和模型内各做一份选择逻辑。

不扩充 tensor/shape 身份 API，不推断 Python 名称与 TIR 名称关系。名字有歧义仍报 SOURCE_INPUT_INVALID。相同身份由名称、显式描述或 runtime_arguments 多次提供时，值必须一致，否则报错，不定义覆盖优先级。标签不得覆盖其他真实名称输入的含义：描述是显式位置选择，不额外形成名称别名。

## 3. 内部传递与审计

统一将标量解析到 `(parameter, index)`；保留标签、TIR 显示名、dtype、值和来源。现有 parse_input_values 的三元返回接口保持，身份信息存入其 records；WorkloadValueResolver 显式消费身份 records，不能重新按标签查名称。同名参数在表达式求值时先查身份；只有试图通过歧义名称提供值时才拒绝。

prepare_source_values、SourceSemanticIndex.quantity_resolver、lowering/work 的参与线程查询三处解析调用全部接入 records。根 region 的 workload_input_values 必须保存原显式描述，用于 JSON 编解码和后续查询重建，不能只保存标签→裸值。工作量证据应携带身份和用户标签，便于复算。

copy 有效访问范围的 model/work/valid_region.py 也通过统一回放入口取得 resolver，不能直接从名称参数重新创建。统一回放入口允许附加现有 bindings，但冲突必须检测。cache_read_region 的独立 resolver 目前明确只证明绑定轴，不消费外部标量，本轮不扩大其能力。

已有 WorkloadValueResolver 的名称参数用法继续兼容；参数名不能变成字符串拼接的内部位置 key。内部身份不能作为非 JSON key 泄漏到报告。

runtime_arguments 中的标量也按 PrimFunc 参数位置进入同一个绑定过程；build_source_binding_context 不再将两个同名参数即使值相同也合并成一个名称绑定。无歧义名称投影保留兼容。公共 API、文件入口、JSON 冻结后输入和直接 PrimFunc 入口必须使用相同解析合同。

## 4. 测例与运行时一致性

仅更新上述三例的 input_values：MHC 五个标量显式声明；MHA 两例的 seqlen 标量显式声明。保留 Python runtime_scalars 的名字和值，不修改 kernel 源码和测例数值。tools 的 fixture 校验比较显式描述的 value 与原 runtime scalar，并保留身份描述；描述合法性由模型统一校验。

tools/tileops_cases/fixture_values.py 的 launch_arguments 同步消费经统一校验的 label→parameter_index，值仍读取 runtime_scalars；自动 output_positions 过滤不得重编号原 PrimFunc 位置。原按名称的 runtime 输入只在参数名唯一时使用。同一个 index 的多个输入标签必须数值一致，并全部记录为已消费。补不同 alpha 值及中间输出位置的 ABI 测试；不执行 CUPTI。

## 5. 验证与退出条件

1. 单元合同：同名不同身份不同值、重命名、顺序无关、旧名称输入、名称与位置冲突、位置重复冲突、错误 dtype/index/value、冻结 Mapping/tuple、JSON 回放；使用不同 alpha 值防止三个 .1 掩盖错误。
2. 下游合同：prepare → 保存/恢复 → SourceSemanticIndex → workload/参与线程、copy predicate/index 查询保持位置身份。runtime_arguments 重复名称不丢失，并检测与 input_values 的冲突。
3. 三例真实 get_tir：禁用 GPU 可见性、不调用 compile、不用 nvcc；逐项核验 index/dtype/值。运行正式模型路径，原 SOURCE_INPUT_INVALID 必须消失；其他多 launch/动态控制等问题如实记录，不扩大本轮修改范围，不承诺三例全部得到 latency。
4. 原 GEMM、GQA、Sum、GELU 正式 source 路径回归；结构摘要与 full kernel 结果和基线比较，不改 cost、调度和硬件参数。相关输入、入口、工作量和工具测试通过。
5. 独立设计审阅通过后实施；独立代码审阅通过后交付结果。只运行受影响测试及代表性回归，不启动全仓 CUPTI/NCU。

## 6. 已知边界

同 dtype 的参数在上游版本变化后位置互换，单靠 dtype 不能发现。工具依赖固定上游 revision、源码/PrimFunc digest 和显式测例表；未来可增加整个签名约束，但本轮不自动迁移旧输入。参数清单列全和位置验证不能证明参数的业务语义，使用者对位置选择负责。
