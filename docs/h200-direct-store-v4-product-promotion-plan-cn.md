# H200 普通全局写 v4.1 产品化补充计划

日期：2026-09-07  
版本：v0.2，等待独立复审  
范围：只处理普通、合并、互不依赖的全局写；不顺带修改其他访存模型

## 1. 当前事实与这轮工作的目标

普通全局写 v4 已经接入正式路径：

```text
TileLang TIR
→ 语义访问流
→ cache 模块给出物理字节数
→ TileLangWorkloadCostOracle
→ TileSight model_native
→ kernel body latency
```

正式接入提交为 `6a8bb5c`，冻结 P3 分析器提交为 `8f0f70d`。真实 H200 入口证据见
[`validation/h200-direct-store-formal-oracle-gate-20260907.json`](validation/h200-direct-store-formal-oracle-gate-20260907.json)。

随后在锁频 H200 上测量了冻结的 P3 清单：204 个 case，每个 case 20 组 zero/store 配对
CUPTI activity，共 4080 组观测。冻结报告见
[`validation/h200-transfer-formal-p3-v4-20260907.json`](validation/h200-transfer-formal-p3-v4-20260907.json)。它必须原样保留：

- v4 原声明范围内有 144 个 case；完整 kernel latency 全部低于 25% 误差，最大误差
  16.93%，中位误差 4.72%；
- 其余 60 个 case 超出 v4 当时声明的范围，所以旧 gate 的结论仍是
  `partial_calibration_coverage`，不能事后改称通过；
- 旧分析器还把短 workload 的 paired body 误差列为硬门槛，因此
  `supported_cases_within_25_percent=false` 也必须保留。

为了判断是否值得扩展支持域，我们另建了一条明确不参与验收的诊断投影：

- 分析器：`tools/analyze_h200_transfer_p3_v4_domain_diagnostic.py`；
- 产物：
  [`validation/h200-transfer-p3-v4-domain-diagnostic-20260907.json`](validation/h200-transfer-p3-v4-domain-diagnostic-20260907.json)；
- 它绑定旧报告、v4 pack、admission v2 和数值公式源码的摘要；
- 它还绑定并核对旧 P3 正式分析器源码，以及 admission capacity feature 源码；旧 P3 中冻结的
  analyzer SHA 与当前文件不一致时立即拒绝；
- 它明确记录 `calibration_domain_bypassed=true`、`used_for_acceptance=false`、
  `product_release_allowed=false`；
- 它没有在域外调用正式 TileSight 入口，只把完全相同的 v4 数值公式投影到域外，用来选择新的
  独立确认范围。

该诊断显示：60 个域外点的完整 kernel 最大误差 15.55%、中位误差 5.79%；若只作诊断地看
全部 204 点，则最大误差 16.93%、中位误差 4.93%。这些数字不能扩大旧 pack 的有效范围，
只能支持“再做一轮事先冻结的独立确认”这一决定。

本轮目标不是重拟合模型，而是产生 v4.1：数值模型和 v4 完全相同，只扩大经过新数据确认的
支持范围，并把支持范围、成本所有权和验收合同变成机器可检查的数据。

## 2. 两个需要修正的验收合同

### 2.1 完整 CUPTI kernel latency 是产品硬门槛

产品最终向用户报告的是 kernel latency，因此 v4.1 使用：

```text
admission v2 + TileSight kernel body
    对比
CUPTI kernel activity latency
```

逐 case、逐物理域和逐 payload 的完整 kernel 最大误差都必须不超过 25%。整体及逐 payload
的中位 signed error bootstrap 95% 区间必须落在 ±12.5%。

paired body 继续报告，但只用于诊断 admission 与 body 的责任边界：

```text
TileSight body
    对比
CUPTI(store kernel - zero kernel)
```

短 workload 是两个约 1–3 微秒的量相减，差值只有数百纳秒；CUPTI 时间粒度和两次活动的微小
抖动会放大相对误差。paired body 不能否决一个完整 kernel 已经通过的 case，也不能反过来用于
填补 admission。

这是新的 v4.1 验收合同。旧 P3 报告不改写，v4.1 必须依赖 fresh confirmation 才能发布。

### 2.2 支持范围是区域并集，不是放大的矩形

旧 v4 使用逐轴范围。直接把线程数改为 8–512、驻留数改为 1–32，会无意中支持许多从未验证的
组合。v4.1 改用可机读的区域并集：

```text
旧 v4 支持区域
∪ 五个完整定义的新区域
```

resolver 只有在一个输入完整匹配某个区域时才使用 v4.1。处于区域之间空洞或所有区域之外的输入：

- 自动模式继续使用原有 Work/cache 路径；
- 显式要求 v4.1 时 fail-closed，并返回逐字段的未匹配原因。

## 3. 冻结的机器可读支持域

Stage A 必须在看到 fresh confirmation 时长之前生成
`docs/manifests/h200-direct-store-v4_1-support-candidate.json`。它采用
`h200-direct-store-validity-regions/v1`。新增区域只登记完整测过的 workload 单元：一个单元是
“一组 payload × 同一轮实验中与之完整交叉的一组 grid”。不同单元之间不再做笛卡尔积，resolver
也不做区间插值或轴向外推。

候选结构如下；实际清单还要带自身 digest：

```json
{
  "schema_version": "h200-direct-store-validity-regions/v1",
  "match_policy": "any_region_matches_all_predicates",
  "predicate_language": "exact values, integer sets, closed integer intervals and workload cells only",
  "regions": [
    {
      "region_id": "baseline-v4",
      "origin": "copy_exactly_from_v4_supported_workload",
      "predicates": {
        "direction": {"kind": "exact", "value": "write"},
        "coalescing_policy": {"kind": "exact", "value": "ideal_contiguous"},
        "address_layout": {"kind": "exact", "value": "lane_major_contiguous_disjoint"},
        "dependency_chain": {"kind": "exact", "value": "independent_accesses"},
        "block_threads": {"kind": "closed_integer_interval", "min": 128, "max": 512},
        "requested_resident_ctas_per_sm": {"kind": "closed_integer_interval", "min": 1, "max": 8},
        "participating_threads": {"kind": "closed_integer_interval", "min": 8, "max": 512},
        "semantic_access_bytes": {"kind": "integer_set", "values": [4, 8, 16]},
        "max_accesses_per_thread": {"kind": "closed_integer_interval", "min": 1, "max": 512},
        "grid_ctas": {"kind": "positive_integer"}
      }
    },
    {
      "region_id": "extension-r1-t8",
      "origin": "P3 plus fresh v4.1 confirmation",
      "predicates": {
        "direction": {"kind": "exact", "value": "write"},
        "coalescing_policy": {"kind": "exact", "value": "ideal_contiguous"},
        "address_layout": {"kind": "exact", "value": "lane_major_contiguous_disjoint"},
        "dependency_chain": {"kind": "exact", "value": "independent_accesses"},
        "block_threads": {"kind": "exact_integer", "value": 8},
        "requested_resident_ctas_per_sm": {"kind": "exact_integer", "value": 1},
        "participating_threads": {"kind": "exact_integer", "value": 8},
        "semantic_access_bytes": {"kind": "exact_integer", "value": 4}
      },
      "workload_cells": [
        {
          "cell_id": "p3-measured",
          "workload_tuples": {
            "fields": ["total_logical_bytes_per_cta", "total_access_count", "max_accesses_per_thread"],
            "values": [[2048, 512, 64], [16384, 4096, 512], [65536, 16384, 2048]]
          },
          "grid_ctas": {"kind": "integer_set", "values": [44, 132, 396, 484]}
        },
        {
          "cell_id": "v4.1-confirmation",
          "workload_tuples": {
            "fields": ["total_logical_bytes_per_cta", "total_access_count", "max_accesses_per_thread"],
            "values": [[4096, 1024, 128], [32768, 8192, 1024], [98304, 24576, 3072]]
          },
          "grid_ctas": {"kind": "integer_set", "values": [45, 132, 149, 309]}
        }
      ]
    }
  ]
}
```

其余四个新增区域使用相同字段，但每个区域都必须写出具体值，不能在运行时计算公式。完整表如下：

| region | r | threads/participants | P3 `(payload, accesses, rounds)` | P3 grid | fresh `(payload, accesses, rounds)` | fresh grid |
|---|---:|---:|---|---|---|---|
| `extension-r1-t8` | 1 | 8 | `(2048,512,64)`, `(16384,4096,512)`, `(65536,16384,2048)` | `44,132,396,484` | `(4096,1024,128)`, `(32768,8192,1024)`, `(98304,24576,3072)` | `45,132,149,309` |
| `extension-r10-t128` | 10 | 128 | `(2048,512,4)`, `(16384,4096,32)`, `(65536,16384,128)` | `440,1320,3960,4840` | `(4096,1024,8)`, `(32768,8192,64)`, `(98304,24576,192)` | `441,1320,1337,3081` |
| `extension-r12-t128` | 12 | 128 | `(2048,512,4)`, `(16384,4096,32)`, `(65536,16384,128)` | `528,1584,4752,5808` | `(4096,1024,8)`, `(32768,8192,64)`, `(98304,24576,192)` | `529,1584,1601,3697` |
| `extension-r16-t128` | 16 | 128 | `(2048,512,4)`, `(16384,4096,32)`, `(65536,16384,128)` | `704,2112,6336,7744` | `(4096,1024,8)`, `(32768,8192,64)`, `(98304,24576,192)` | `705,2112,2129,4929` |
| `extension-r32-t32` | 32 | 32 | `(2048,512,16)`, `(16384,4096,128)`, `(65536,16384,512)` | `1408,4224,12672,15488` | `(4096,1024,32)`, `(32768,8192,256)`, `(98304,24576,768)` | `1409,4224,4241,9857` |

每一行中，P3 cell 的三个 tuple 与四个 P3 grid 完整交叉，fresh cell 的三个 tuple 与四个 fresh
grid 完整交叉；两个 cell 之间不交叉。因此五个新增区域最终只增加 120 个逐点有证据的组合，而
不是一个连续区间。跨 GPU sentinel 也不扩充支持范围。

只有 Stage C 的 fresh confirmation 全部通过，promotion 工具才能一次性写入五个候选区域。任一
gate 失败，本轮整份候选和 confirmation 数据集立即退役；若以后缩小范围，必须先冻结新的候选，
并使用与本轮完全不相交的新 confirmation，不能从已揭盲结果中删掉失败点后继续发布。

必须为 matcher 写以下测试：

- 新增区域 120 个已测组合全部匹配；
- 把 P3 payload 与 fresh-only grid（或反过来）组合时拒绝，证明两个 cell 不会意外做笛卡尔积；
- 每个新增区域的 threads、residency、payload、access count、rounds、width、grid 任一值不在
  冻结集合时拒绝；
- `r2.t8`、`r9.t128`、`r32.t128` 等区域间空洞拒绝；
- 任一固定语义字段变为 read、非合并访问、有依赖访问时拒绝；
- 自动模式的域外输入回到原路径；显式模式的域外输入 fail-closed。

## 4. 事先冻结的确认集

### 4.1 60 个准确性 case

只验证五个新增区域。每个区域使用三种 fresh payload：

```text
4 KiB, 32 KiB, 96 KiB per CTA
```

它们与旧 calibration、holdout 和 P3 的 2/16/64 KiB 不重合。设：

```text
C = 132 × requested_resident_ctas_per_sm
```

每个区域和每个 payload 使用四个事先冻结的 grid：

| 位置 | `grid_ctas` | 要验证的边界 |
|---|---:|---|
| underfilled | `44 × residency + 1` | 不满一轮 |
| exact one wave | `C` | 恰好一轮，必须显式覆盖 |
| just over one wave | `C + 17` | 刚进入第二轮 |
| non-integer multi-wave | `2 × C + 44 × residency + 1` | 非整数多轮 |

共 `5 × 3 × 4 = 60` 个准确性 case。每个 case 采集 20 组 counterbalanced zero/store
CUPTI activity；不用 CUDA Event。清单必须在第一次测量前冻结 stimulus identity、runner、CUDA
source、SASS verifier、候选 pack、分析器和统计方法的摘要。

仓库内 Python、CUDA、Markdown 与 JSON 等文本证据使用统一的文本摘要：先把 `CRLF` 和裸 `CR`
规范成 `LF`，再计算 SHA-256。这样 Windows 上冻结的清单与 Linux H200 checkout 指向同一份 Git
文本内容；运行生成的二进制、SASS 和结果文件仍按原始字节计算 SHA-256。
编译证据同时保存 nvcc 实际读取的 CUDA 源文件副本、其原始字节 SHA-256 和规范化文本 SHA-256：
前两项证明真实编译输入没有漂移，后一项证明 Windows/ Linux 换行不同的 checkout 仍对应同一份预注册源码。

60 个 case 的 GPU 分配也在清单中冻结：四个 grid 位置按上述表的序号编号 0–3；位置 0、2 放在
GPU A，位置 1、3 放在 GPU B。这样每张卡都覆盖全部五个 domain 和全部三个 payload，且每卡恰好
30 个准确性 case。GPU 身份只决定执行位置，不进入 stimulus identity。

### 4.2 跨 GPU 环境哨兵

payload 交错分配不能证明两张 GPU 的环境一致，因此额外预注册五个 sentinel stimulus；它们不计入
上述 60 个准确性 case，也不参与拟合或产品误差统计：

| domain | payload | grid |
|---|---:|---:|
| r1.t8 | 8 KiB | 293 |
| r10.t128 | 48 KiB | 2669 |
| r12.t128 | 80 KiB | 3197 |
| r16.t128 | 8 KiB | 4253 |
| r32.t32 | 48 KiB | 8477 |

每个 sentinel 在两张锁频 H200 上各运行 20 组。两张卡必须具有相同型号、架构、SM 数、SM 锁频和
显存锁频；同一 stimulus 的 zero kernel median 和 store kernel median 分别使用
`abs(gpu_a-gpu_b) / ((gpu_a+gpu_b)/2)`，结果都不得超过 10%。paired body 仍只记录，不作跨卡 gate。

若 sentinel gate 失败，该轮所有跨卡数据作废，不能靠调整某张卡的 case 权重补救。

## 5. 成本所有权合同

确认清单必须包含下面的机器可读矩阵，正式分析器逐项检查“一个量只有一个 owner”：

| quantity | 唯一 owner | CUPTI kernel gate 中的值 |
|---|---|---|
| device admission | `h200-admission-capacity-wave/v2` | admission v2 预测值 |
| CTA-local completion | `h200.direct-store.local-completion.v4` | TileSight body 的组成部分 |
| DDR resource service | `h200.direct-store.resource-service.v4` | TileSight body 的组成部分 |
| scalar store instruction issue | `pointwise.cuda.operation-mix.v1` | 按 store 数量增长的 scalar-CUDA 发射 latency/service |
| host dispatch | `constant.zero.for-cupti-kernel-gate` | `0` |
| TileSight kernel launch | `constant.zero.for-cupti-kernel-gate` | `0` |

`pointwise.cuda.operation-mix.v1` 与 direct-store local completion 不是同一物理量：前者描述普通
store 指令占用 scalar CUDA 发射资源的需求，后者描述一个 CTA 从启动、执行各线程访问轮次到完成
的 elapsed latency。二者允许重叠，因此 phase composer 以 `max` 组合，绝不相加：

```text
phase local completion
= max(scalar store issue latency, direct-store CTA-local completion)

phase latency
= max(phase local completion, blocking DDR resource service)
```

完整 kernel 的组合关系唯一为：

```text
predicted CUPTI kernel latency
= admission v2
+ TileSight model_native(kernel_launch_s=0, host_dispatch_s=0).kernel_body_s
```

除检查 owner 数量外，还要测试：

- 关闭 admission 后，完整预测严格恢复为 TileSight body；
- 正式 evidence 中 scalar store issue、direct local completion、DDR resource service 各出现一次；
- composer 明确记录 `base_compute_and_direct_store_overlap`，并验证 local completion 等于两者最大值；
- host dispatch 与 TileSight launch 始终为零；
- 自动入口遇到域外输入时不用 v4.1，但仍可走原路径；
- 显式要求 v4.1 的域外输入稳定报错。

## 6. 数值模型不变的机械证明

“数值模型不变”只比较下面四个命名子树，不把 validity 中的范围数字混进比较：

```text
finite_acceptance
local_completion
resource_service
phase_composition
```

promotion 工具从旧 v4 取出这四棵子树，按稳定 JSON 排序计算 `numeric_model_digest`；v4.1 中的
对应 digest 必须完全相同，同时逐子树做深度相等检查。`numeric_model_digest` 写入
`/source/numeric_model_digest`。新 pack 相对 v4 只允许以下 JSON pointer 发生变化：

- `/schema_version`：改为 `h200-direct-global-store-model/v4.1`；
- `/supported_workload`：改为已确认区域并集；
- `/source`：增加数值模型、P3、域外诊断、fresh confirmation 和 sentinel 的摘要；
- `/validity` 与 `/status`：记录新 gate 的结果；
- `/pack_digest`：只允许作为派生字段变化。

`pack_digest` 必须从移除 `/pack_digest` 后的完整、稳定排序 JSON 重新计算；loader 必须重算并核对，
promotion 工具和人工都不能直接指定它。除上述六个 pointer 外的所有根字段保持深度相等。

任何数值子树变化都意味着它不是 v4.1 范围发布，而是一个必须重新设计 calibration/holdout 的新
模型版本。

## 7. 实施阶段与 gate

### Stage A：保存旧事实并冻结候选合同

交付：

- 提交旧 P3 正式报告；
- 提交域外诊断分析器和 non-gating 产物；
- 生成候选区域并集、60 个确认 case、5 个跨卡 sentinel、cost-owner matrix；
- 冻结所有清单与程序摘要。

Gate：

- 204 个 P3 case 和 4080 个 observation 身份唯一；
- 域外诊断只能消费冻结输入，并明确不能发布产品；
- 60 个确认 stimulus 与 calibration、所有旧 holdout、P3、sentinel 两两不相交；
- 区域 matcher 的正边界、负边界和空洞测试通过；
- cost-owner matrix 完整且每项 owner 唯一；
- 所有清单在读取新时长前冻结。

### Stage B：独立设计复审

独立会话只审查清单和 gate，不读取 fresh duration。未得到 `DESIGN PASS` 前不运行 H200。

### Stage C：锁频 H200 一次性确认

在 1500 MHz SM、3201 MHz memory 的 H200 上执行：

1. 先运行跨 GPU sentinel，一致性 gate 失败则停止；
2. 再运行 60 个确认 case；
3. 使用外部 CUPTI activity 记录完整 kernel 时间；
4. 不现场修改候选 pack、公式、清单或门槛。

Gate：

- 60 个 case 的完整 kernel 逐点误差全部 ≤25%；
- 每个新增物理域和每个 payload 的最大误差 ≤25%；
- 整体及逐 payload signed-error median bootstrap 95% 区间位于 ±12.5%；
- paired body 单独报告但不否决产品 gate；
- 失败时只提交失败报告，停止 promotion。

### Stage D：生成并审计 v4.1 pack

promotion 工具只能在 Stage C 全部通过后运行。它复制四个数值子树，写入已确认的区域并集和完整
provenance。

Gate：

- 四个数值子树逐项相等，`numeric_model_digest` 与 v4 相同；
- 新支持域不大于已冻结且已通过的候选域；
- 除 `/pack_digest`、`/schema_version`、`/supported_workload`、`/source`、`/validity`、
  `/status` 外，`/target` 等所有 pack 根字段必须与 v4 深度相等；
- `/pack_digest` 从其余完整内容重算且 loader 认证通过；
- 旧 v4 pack、旧 P3 FAIL/partial 报告继续保留；
- 独立会话审计 pack、报告、程序摘要和 owner 合同。

### Stage E：正式 resolver 使用区域并集

修改 schema reader 和 `direct_store_v4_domain_issues`，不修改 semantic access stream、cache
字节数、TileSight graph 或 admission 模型。

Gate：

- 正式 `TileLangWorkloadCostOracle → TileSight model_native` 重放 204 个 P3 case；
- 204 个 case 均进入正式支持域，完整 kernel 误差全部 ≤25%；
- fresh TileLang TIR 的 H200 gate 继续通过；
- owner、关闭 admission、自动 fallback、显式 fail-closed 测试通过；
- 完整本地测试通过。

### Stage F：回到 TileOps 全仓

只有 Stage E 通过后，才把普通 global store 的产品结论带回 TileOps 全仓大、中、小参数扫描。
扫描仍坚持“先记录、后系统修改”，并把读取、TMA、shared memory、CUDA/SFU 等其他成本缺口与
本次 store 模型分别归因。

## 8. 明确不做的事情

- 不用 P3 或 fresh confirmation 重拟合 v4 系数；
- 不把五个新增域包成 `threads=8..512, residency=1..32` 的大矩形；
- 不给特定 kernel、算子或 case 加误差修正；
- 不用 paired body 的短差值填补 admission；
- 不调整 25%、±12.5% 或跨卡 10% 门槛；
- 不改写旧失败记录；
- 不在这一轮顺带修复其他访存类型。
