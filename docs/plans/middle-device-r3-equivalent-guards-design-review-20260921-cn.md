# R3 等价守卫 reaching-store：独立设计审阅

2026-09-21。最终结论：**限定 DESIGN PASS**。新结构等价已明确为 call-free、有限标量 int/bool 原生运算白名单；唯一支持域澄清已关闭。可按本方案实施，不与私有 scalar_state 排除捆绑，不批准任意纯调用等价或更强谓词求解。

## 已核证与成立部分

完整读取方案，检查 `SourceAccessProofs._reaching_store/_residue`、`semantic_region_precedes`、分支祖先索引、中央 `external_scalar_id` 和表达式提取逻辑。只读读取远端 `shared-expert-proof-details.txt` 的两例关系、guard、store/load、余数及 barrier 记录；未运行模型或编译器。

现有候选 store 的 branch tuple 子集要求确实比本例所需条件强：两个独立 If 的 control/expression ID 不同，但保存的 guard 都是同一 block axis 的 `pid < int32(8)`。其他 store/load 条件可保留，增加有类型、不可变结构等价足够解决该身份差异。两侧私有标量不必同值；起点分别为 0/64 mod128、长度64的半开区间，对不对齐的动态迭代仍不相交。不同线程组的 barrier 8/9 不构成两个 global 写之间的共同顺序。

方案保留 local/local_allocation、唯一存储无别名、相同固定元素、词法先后、同 loop 上下文、其他 writers 顺序及完整效果描述，这是必要的。只能替换 reaching-store 候选处的守卫覆盖，不可把等价 guard 推广成跨 actor 顺序或 shared/global 的普通分支互斥。

## 已关闭的支持域澄清

初稿写“无副作用调用”及拒绝 unknown/effectful call，但尚未明确**已登记 exact pure call 是否可进入新结构等价**。提取器可以用 surface 的 semantic_opcode 替换 call opcode；纯度分类本身不等于完整函数身份及全部语义参数的等价合同。不能只比较 opcode/dtype/operand 就默认为任意 pure call 建立新证明。

最小处理是首版明确 **call-free**：拒绝 `result_calls` 对应节点（包括 exact/pure），仅支持有限、显式列出的原生标量 int/bool 运算、类型化 literal、合法 block/thread axis 和中央外部输入身份，以及可完整追溯的纯定义。保留现有相同 control/arm 快速路径，不要求改变它的旧合同。本例只需 lt/axis/intimm，完全不受此收窄影响。若希望同时接收 pure call，则应另写已登记调用身份/属性比较合同与反例，本轮无此必要。

已复读主 session 更新的方案第 4 节第 3 项：明确 call-free、显式原生运算白名单，并拒绝 exact 且仅 PURE_VALUE_EFFECTS 的 call。澄清关闭，结论转为限定 DESIGN PASS；未发现其他需要扩大架构的设计阻断。

## 代码审阅必查项与验收

- 新节点比较必须先验证允许域，再比较结构；不能因 expression ID 相同或“hash相同”绕过不可变/纯度检查。相同 control/arm 的旧快路径与新结构路径分开。
- 所有参与节点的 dtype 都须为支持的标量 int/bool；不能只检查最外层 bool。literal 的实际类型亦参与比较，避免 Python `True == 1`。变量依据绑定 axis 或 `external_scalar_id`，不依据 var 显示名；定义链必须检查循环和完整支持域。
- `None` 与空证据元组语义不同，调用者用 `is not None` 判断成功。证据包含新匹配双方的 control、predicate、定义和 axis/输入锚，并经 reaching-store、residue 到最终 AccessRelation；不能只传布尔值或返回空泛理由。
- 遍历预算按本次查询/紧凑 DAG 计数，超限只返回未证明；不要先展开共享表达式树再检查上限。缓存只属于该 semantic snapshot，事实变化不能复用旧证明。
- 执行原方案正反例；补充 exact pure call 也被新路径拒绝、内部浮点/向量叶子、bool/int literal 差异、共享 DAG 与定义循环。store/load 重绑定、插入 writer、atomic/unknown effect、同存储别名等拒绝不能放松。
- 两真实 bundle 必须得到可追溯的 integer_residue_rectangles，而非仅检查 complete；逐字段比对其他依赖、工作量与来源。四代表可与 scalar 子项共用回归，但两个子项分别 CODE REVIEW、分别记录结论。

本审阅不批准 scalar_state reaching-store、任意逻辑蕴含、跨迭代支配或 device 同步；实际 prepared/native/latency 恢复仍待实现后验证。
