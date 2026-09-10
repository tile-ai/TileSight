# 工作量相关值分析：实施与验证记录

日期：2026-09-10。范围依据：[实施方案 v0.2](../workload-value-analysis-implementation-plan-cn.md)。
设计先经[独立审阅](workload-value-design-review-20260910-cn.md)通过，再实施。
最终已获 **CODE PASS**，见[独立代码审阅](workload-value-code-review-20260910-cn.md)。A–E 已完成。

## 1. 这轮完成什么

正式入口 `profile_source_file()` / `profile_source_primfunc()` 增加 `input_values`。
默认只凭 Python、TIR、构造/特化参数和参数元数据求解工作量；缺少必要内容时准确列出外部输入。
补值后继续同一条数量解析、Work、缓存请求、TileSight 官方 H200 成本及 DAG 分析路径。
输入充分而所需值仍无法解释时，返回未支持错误，不用内部变量名、默认 0/1 或 tensor shape 代替内容。

本轮没有读取 generated CUDA/PTX/SASS/二进制，没有新定标、修改官方成本或重采 CUPTI。
没有执行全仓扫描，没有以预测误差达标为目标；模型入口也不运行目标 kernel。
TileOps 桥接验证会执行测试的 Python 构造和数据准备，但在捕获目标 PrimFunc 后接入模型。

## 2. 实现边界与交付

| 环节 | 实现 | 输出/消费者 |
| --- | --- | --- |
| 原始事实 | `semantic_extractor.py` 保存外部参数位置、自由 shape 参数来源、动态 min/extent/shape 表达式、primitive 访问维度引用 | 原始 SemanticProgramTree，不按 kernel family 分类 |
| 统一查询 | `workload_values.py` 按参数/定义/buffer/使用位置查询；直接前驱写入、条件入口、有限范围、不同索引分开处理 | 数值或范围、证据、所需输入、明确错误 |
| 数量投影 | `source_value_analysis.py` 同步 axis、loop、domain、buffer/access shape、launch 与已知条件 | 原始事实另存；清除旧 schedule，用原 resolver 重建模型视图 |
| 正式接线 | `source_profile.py`、`source_semantics.py`、`source_work.py`、`source_regions.py` | 下游 Work、memory/cache、执行区域和 TileSight 使用同一视图 |
| 用户接口 | `input_values`、CLI `--input-values JSON或@文件` | dense/uniform tensor 与标量；严格身份、shape、dtype 检查 |
| 报告 | `value_analysis`、`workload_values` 表与假设；明确选择的完整 scenario | 与实际 native/periodic 输入一致，不按各资源最大值拼接虚构路径 |

相关输入及使用示例见[用户说明](../workload-values-user-guide-cn.md)。
必要内容只按唯一外部参数名进入接口，然后转成参数位置或 buffer fact ID。
重复名称拒绝，输入列表复制为独立快照；同名内部变量不能从外部名称绑定中获得值。

求值保护聚焦于本链路的正确性：条件在进入分支前求值，局部定义在定义处求值，
已知不执行的写入不覆盖前驱，atomic/read_write 不当作直接赋值，后续写入使入口内容失效。
截断余数与 FloorMod 分开；不同使用位置不能共享错误的全局状态值。
动态 copy 的参与域和访问大小引用同一个维度表达式，避免 domain 变了而 bytes 没变。

## 3. 旧逻辑及测试桥接处置

正式路径取消 `_declared_uniform_buffer_value` 及 `num_input/s_min/e_max/split_length` 等名称猜测，
取消自动生成 `loop_range/n_tiles`。不再把 buffer ID 转成全函数名称值，也不把单次循环起点固定为 0。
普通有限循环的 break 保留退出事实，不再自动把它升级成 persistent 工作分派。

旧未版本化 bundle 的低层兼容求值仍保留，不参与 `workload_value_schema=1` 的正式状态查询。
这是明确保留的历史边界，不宣称所有旧求值代码已经删除。

另外修正 `tools/large_tileops_scan_worker.py` 的参数桥接：
原工具将 `kernel.forward()` 的参数直接作为 PrimFunc ABI 参数，但 wrapper 可以插入输出或调整顺序。
TopK 的 PrimFunc 中间有输出 buffer，该旧映射被新增的 shape 校验正确拒绝。
现在不传递没有映射证明的 `runtime_arguments`，保存 wrapper 参数及
`runtime_arguments_binding=wrapper_arguments_not_mapped_to_primfunc`，构造参数照常保存。
正式 API 仍支持正确 PrimFunc 顺序的 runtime 参数；没有降低其校验，也没有 TopK 特例。
这个工具修改单独列出：本轮 before 快照只含 src/tests，不声称包含此前工具版本。

## 4. 代表结果

以下均为 **模型预测的 kernel-body latency，单位 µs**，不是新实测时间。
完整输入、fixture、覆盖参数、dtype、配置、源码摘要见[机器可读结果](../manifests/workload-value-validation-20260910.json)。

| 测例 | 主要参数 | 修改前 | 修改后 | 额外内容输入 |
| --- | --- | ---: | ---: | --- |
| GEMM BF16 | M=N=K=8192；tile=128×128×64，3 stages | 2417.244441 | 2417.244441 | 无 |
| GEMM FP16 非方形 | M=16384,N=4096,K=8192；同一 tile | 2417.244441 | 2417.244441 | 无 |
| GQA prefill | B=1,Hq=8,Hkv=4,S=8192,D=64；非 causal | 563.404612 | 563.404612 | 无 |
| MHA prefill FP16 | B=1,H=16,S=16384,D=64；非 causal | 3385.087099 | 3385.087099 | 无 |
| ReLU | 67,108,864 元素；256 threads，8/thread | 75.163833 | 75.163833 | 无 |
| Reduce amax | M=128,N=8192；128 threads | 1.369394 | 1.369394 | 无 |
| TopK | B=4,S=8192,KV=1024,topk=32；block=1024，cap=4096 | 541.911276 | 3246.727717 | starts 全 0、ends 全 1024，均为 [4,8192] |

前四个捕获控制中的 GEMM/GQA/ReLU/Reduce，除默认时间外，整个官方 periodic/native 结果
与上一轮 reviewed replay 的 JSON 完全相同。非方形 GEMM 和 MHA 的默认时间也保持不变。
MHA 原有排序范围仍为 3385.087099–4170.696644 µs，不将其压成一个时间。

TopK 的变化不是调成本：先前把内部候选数根据名字绑定成外部长度，导致内循环按 1 轮计算。
现在从 `min(state,4096)` 与 block=1024 得出两处内循环最多 4 轮，外层有限迭代及提前退出保留。
这代表报告中的最大工作量策略，**不是**断言实际候选数等于 4096，也不是实际 latency 的严格上界。
未索取 score 的全部内容，未通过输入接口填写内部状态。
桥接 ABI 修复另有独立原因；修复前的一版新数量路径和修复后的最终 TopK 都为 3246.727717 µs，
因此不能将本轮时间变化归因于“换了一份 runtime metadata”，也不把 bridge 和数量修复混成一个原因。

## 5. 公开入口、重放与测试

`tools/fixtures/workload-values-20260910/` 保存固定测试输入与可运行的动态 count 样例。

| 验证 | 结果 |
| --- | --- |
| 本地相关合同矩阵 | 84 passed，28 skipped，2 subtests passed |
| 183 主合同矩阵 | 66 passed，7 skipped |
| 实际 TIR：动态 loop、动态 copy、统一外部 selector | 3 项通过；copy domain=12，read/write 各 48B |
| 公开 CLI 无 count | `SOURCE_INPUT_REQUIRED`，required_inputs=[count]，非零退出 |
| 公开 CLI count=8192 | complete；2.288558730 µs，JSON、HTML、tables 均生成 |
| 显式值后仍有未知操作 | `SOURCE_VALUE_UNSUPPORTED`，没有返回假完整结果 |
| 非法 JSON / 输入元数据冲突 / 修改调用方列表 | 对应错误及快照独立性测试通过 |
| 5 个原始 bundle 重放 | 数量记录、完整模型 bundle、periodic、native 全部严格 JSON 一致 |
| wheel 构建与隔离安装 | 成功；159 个包文件与 src 集合及字节完全一致，独立导入公开签名和 CLI help 成功 |

本地主矩阵包含 workload_values、source_work_counts、source_binding_work、source_report_rendering、
semantic_values、cache_projection_contracts、tilesight_h200_capability_contract。
本地跳过是 TileLang/官方 checkout 不可用；183 主矩阵中的一项是固定 TIRX 使用 Bind 而非 LetStmt，
另六项是旧缓存测试 helper 没有在 import 路径找到官方源码，不把这些跳过算成通过。

为补查后六项，显式设置官方源码 import 路径后单跑缓存文件：20 passed、1 failed、2 subtests。
失败是旧 `profile_primfunc()` 可选编译入口测试在第 1164 行 `assertTrue(observed)`，
用 **本轮 before-src-tests 快照、同一环境** 重跑也是相同 20 passed、1 failed、2 subtests、相同断言。
这是既有失败，两个日志均归档；本轮没有修补旧编译入口，**不宣称全仓测试全部通过**。

重放工具从保存的 `original_bundle`、根节点输入快照重做数量分析，不直接信任已经投影好的模型树。
公共 JSON 数组和 Python tuple 以相同 JSON 表示比较，不忽略字段或放宽数值容差。

## 6. 环境、可回退证据与复现

- 服务器：183，SSH alias `tileops-dev`；本轮隔离目录 `/home/ang.gao/workload-values-0gk7nt`。
- Python：`/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python`，TileLang v0.1.12。
- TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`。
- 官方 TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
- H200 GPU1：`GPU-3a3112ff-837c-3b87-38d1-cb203d656589`；观测 SM/memory clocks=1500/3201 MHz，未在本轮改频率。
- 环境：`CUDA_VISIBLE_DEVICES=1`、`TILELANG_DISABLE_CACHE=1`；显式设置 `TILESIGHT_SOURCE_ROOT`。
- 本轮 before src/tests SHA256：`c35e0c4bce88fc361db9d96a76311a004363b02cd61c256992222094e877beaa`。
- wheel SHA256：`34f6b3ed1f24f68b15713fbb1afb45581fb42928c19f3f16bba851776d9adb03`。

[验证归档](../manifests/workload-value-validation-20260910.tar.gz)保存原始/模型 bundle、实际成本调用、输入 recipe、
前后控制结果、环境与源码哈希、重放、公开报告、测试日志、before 快照、code-r5 快照和 wheel。
远端是源码解包目录，不是 git checkout；adapter git 查询失败如实保留，以文件哈希确定身份。
实际 package 内容在 code-r5 后未再改变，后续只有测试、工具和文档变更。

展开归档后可重新生成清单：

```sh
python tools/summarize_workload_value_validation.py \
  --evidence /path/to/extracted-evidence \
  --output validation.json
```

在配置好官方 TileSight 的环境重做数量和模型重放：

```sh
python tools/replay_source_count_reference.py \
  --references /path/to/extracted-evidence/final-v2 \
  --output /path/to/new-replay
```

## 7. 后续问题，不在本轮继续扩大

复杂跨迭代状态、别名、任意数据分布、完整布局传播和旧未版本化低层求值删除，留待具体测例驱动扩充。
wrapper 到 PrimFunc 的通用 ABI 映射也需要独立合同，不能恢复按位置或名称猜测。
这轮证明代表工作量可以统一解释、传入正式模型且控制结果不退化，不证明全仓所有动态 kernel 均可求解。
静态最大工作量和调度范围不保证实际运行时间精度；本轮不重新评价 TopK 的 CUPTI 误差。
用户已有未提交改动保留，未自动 commit 或 push。
