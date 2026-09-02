# TileOps latency coverage Stage F 实施报告

> 日期：2026-09-02  
> 状态：独立审阅 `CODE PASS`；Stage F gate 关闭  
> 上游 Stage 0 payload：`a8dc2289a0d495add340e19645af1b0f85e1cc9c6b73f26e0925593cdeb2c418`  
> Stage F payload：`0b34da8f490d5cbd0d93270809f1b8569988e6b22ce805134f50932112a7c503`

## 1. 阶段边界

Stage F 只关闭 Stage 0 冻结的 13 个 adapter-local hard-failure occurrence：

1. 9 个 entry failure 经正式 `TileOpsEntryProviderV1` 得到唯一 concrete PrimFunc；
2. 4 个 already-concrete semantic failure 越过原 codec、callee 或 policy failure boundary；
3. 新增 compiled/request/call/access/effect/launch 事实以 typed delta 进入后续 Stage B；
4. 新 product request 明确保留为 `UNRESOLVED`，不提前宣称 Work、service、topology、cost 或 numeric artifact 完整。

`BmmFp8Kernel` 的 TileLang external lowering failure 不属于这 13 项，未被重分类或隐藏。

## 2. 系统修复

| 原因 | 系统修复 | 数量 |
|---|---|---:|
| builder 参数名或陈旧 config key | 统一使用 signature-aware `TileOpsEntryProviderV1`；`threads → threads_arg` 走 versioned alias，签名外 `tile_n` 由通用投影剔除 | 9 |
| `float8_e4m3fn` literal | 增加 E4M3FN finite/NaN 位级 codec 与 schema 校验；不虚构 infinity | 2 |
| 缺 call effect | 在中心 call-surface registry 登记 `tirx.reinterpret`、`tirx.bitwise_not`、`tl.access_ptr` | 1 |
| 非正 MMA warp tile | 仅在 partition 与 M/N/K tile 均可证明为正值时产生 exact policy；否则保留 unresolved evidence | 1 |

没有按 kernel class/name 注册修复分支。

## 3. 独立审阅整改

首轮独立审阅结论为 `CODE CHANGES REQUIRED`，指出原 delta 只守恒 compiled/request/call/access/effect，尚未充分证明入口修复与 launch ownership。整改后增加以下正式合同。

二审仍为 `CODE CHANGES REQUIRED`：它进一步证明第一轮加入的 embedded capture、catalog candidate 与 typed delta 之间仍可能各自正确、彼此不一致。第 4 节记录的中心 projector、authority replay 和正式 launch/subject projection 是针对这一根因的第二轮结构整改。

三审仍为 `CODE CHANGES REQUIRED`：live resolution envelope 的 schema/provider/revision 尚未精确校验；readiness 与 diagnostic 文本被保留在 identity projection，却没有 Stage F 语义；builder 也仍手写一份最终会被中心 projector 复核的重复构造。当前版本已分别通过 exact envelope postcondition、raw/contract 双层证据和删除重复 builder 路径关闭。

四审仍为 `CODE CHANGES REQUIRED`：builder 已检查 capture exit/count，但 decoder 尚未共享这一后置条件；records/stages 的非语义顺序也仍污染 contract identity。当前 `_validate_capture_contract_projection` 同时服务 build/decode，精确要求 exit=0、count=records=13；raw projector 按 kernel class 和冻结 pipeline 顺序规范化，decoder 也拒绝非 canonical 顺序。

五审只剩一项 `CODE CHANGES REQUIRED`：versioned contract projection 虽校验所有必需字段，却仍允许额外顶层字段绕过解释。当前共享 validator 精确冻结六个顶层字段；测试会协调篡改 projection payload 与 digest，证明未知字段仍被 decoder 拒绝。

六审结论为 `CODE PASS`：确认 versioned contract 顶层 envelope、builder/decoder 共享 projector、13 项 repair 守恒、527 项 semantic fact ownership 与所有协调 mutation gate 均已闭合。

### 3.1 冻结失败到 live candidate 的可重放关系

每个 repair 现在同时绑定：

- Stage 0 冻结 specialization payload/digest；
- Stage 0 entry-provider catalog candidate payload/digest；
- live capture 的 entry-resolution payload/digest；
- alias/drop projection evidence；
- concrete semantic universe 与 access-audit payload/digest。

验证器会从冻结 config 重放参数绑定，并证明 live candidate 与 catalog candidate 的 identity projection 相同。篡改 `threads_arg`、替换 repair kind、换用无关但能编译的 candidate 均失败。

### 3.2 launch、request subject 与 fact ownership 守恒

新增 typed 产品：

- 9 个 `LaunchCardinalityRecord`；
- 9 个 `RequestSubjectResolution(status=unresolved)`；
- 536 个 `LaunchProjectionRecord`，覆盖 9 个新增 product request 和所有新增 call/access/effect occurrence；
- 13 份 `StageFRequestSemanticMembership`，显式记录 request 对 call/access/effect 的成员关系与 `awaiting_stage_b` 支持状态。

删除任何 launch、subject resolution 或 owner projection 均由 contract gate 拒绝。

### 3.3 manifest 完整性

Manifest 现在冻结：

- 13 个精确 producer source path 及 byte digest；
- 完整 normalized capture projection，而非仅一个外部 digest；
- occurrence projector 与 call-registry projector 的 ID/version；
- call-surface registry snapshot digest；
- Stage 0 baseline 和 entry-provider observation 身份。

producer path 缺失、projector 身份漂移、registry 漂移、capture projection 伪造都会失败。

## 4. Fresh capture 与 delta

二审指出 embedded capture 虽已保存，却没有完整 replay 到 typed delta。当前 v2 manifest 以一个中心化 `compact capture row → repair/compiled/status/launch/subject/projections` projector 同时服务构建与解码后置条件：

- 完整嵌入并校验 Stage 0 entry-provider observation authority；
- 按 provider 的 canonical payload 重算 `tks1` 和 catalog/live `tke1`；
- 将每个完整 capture row 的 digest 绑定到 repair，并解释 profile identity、stage status、semantic evidence 与 overall status；
- 复用 Stage 0 `tilelang.tirx.repeated-block-binding-domain.v1` projector，从 ordered block axes 重建 launch domains；
- 按 `native_root_region_ids` 的 0/1/>1 数量机械产生 unresolved/resolved/ambiguous subject resolution；当前 9 个新 request 的实际 root 均为 0，因此结果均为 unresolved；
- producer closure 从 11 个直接文件补齐到 13 个，新增 `contracts.py` 与 `coverage_contracts.py`。

三审后，capture 被明确分成两层：

- raw capture v3：保留 readiness 全量内容和 diagnostic 文本，只作为外部 provenance；
- contract projection v3：只保留 Stage F 实际解释的 identity、semantic universe/access audit、stage name/status 等字段，并冻结精确顶层 envelope。

live entry-resolution envelope 必须精确匹配 `tileops-entry-resolution/v1`、正式 provider ID/version 与 Stage 0 TileOps revision。builder 不再复制构造逻辑，直接消费 `_project_capture_record`。

两次未固定 Python hash seed 的复现实验再次发现 TopK 在 57/58 个 call occurrence 间波动，差异仍是一条 `tirx.bitwise_or`。没有把它从 semantic universe 投影掉；capture harness 改为要求解释器启动前设置 `PYTHONHASHSEED=0`，raw capture v3 和 contract projection 都记录该值。固定后两份独立进程的完整 contract projection 相等。

锁频 H200（SM 1500 MHz，HBM 3201 MHz）上，用当前最终源码运行两次独立 pytest 进程。每个测试在第一处目标 `Kernel.__call__` 边界截断，不执行 kernel，只消费真实 runtime 参数、正式 entry provider 和生产 semantic 路径。

- primary raw：`bc0399d199b6c20d79873a410d03ef3a7ba8458094b098a993b50f2502fed82e`
- repeat raw：`f912131a9645c1a043c34dd8e95b7a1166f839f938efdd6e4f0a4f90b130267f`
- shared contract projection：`47ff17b214bd804cca1ea000e605cb3e3f91bed481d51ac39d41c3cad41c6b87`

两份 raw byte digest 不同，是因为 TVM free Var 的 process-local `stable_id` 不同；只移除 Stage 0 已明确排除出跨进程合同的 `stable_id` 后，完整 capture 相等。

一次在错误 TileOps import root 下失败的预运行之后，首份正确 source-root 重跑 evidence 的 TopK 曾比后两份多出一条 `tirx.bitwise_or`；目前没有把该差异归因于前一次失败、编译缓存或 TileOps 构建非确定性。该 outlier 未进入 manifest，也没有通过放宽 projection 隐藏；随后两个独立、正确 source-root 的进程得到上述完全一致的 primary/repeat evidence。后续若再次出现相同语义漂移，双 capture gate 会 fail closed。

最终 delta：

| 项目 | 数量 |
|---|---:|
| repair occurrence | 13 |
| entry replacement | 9 |
| retained compiled identity | 4 |
| added/retained product request | 9 / 4 |
| added call/access/effect occurrence | 108 / 243 / 176 |
| added launch | 9 |
| added unresolved subject resolution | 9 |
| added launch projection | 536 |

Manifest：[tileops-latency-stagef-delta.json](../manifests/tileops-latency-stagef-delta.json)

## 5. 验证结果

本地：

- Ruff format/check：通过；
- manifest rebuild/verify：通过；
- 全量：`618 passed, 72 skipped, 245 subtests passed`。

183 锁频 H200：

- fresh capture primary：`13 passed`；
- fresh capture repeat：`13 passed`；
- manifest raw replay/verify：通过，payload digest 与本地一致；
- Stage F + Stage 0 + entry provider + semantic R2：`72 passed, 16 subtests passed`。
- 最终 contract-envelope 定向回归：本地 `17 passed, 14 subtests passed`；183 组合 gate 仍为 `72 passed, 16 subtests passed`。

首轮审阅前额外运行过不属于 Stage F narrow gate 的 dependency-enabled H200 测试树，结果为 `667 passed, 1 skipped, 303 subtests passed, 12 failed`。失败来自既有测试/Stage-4/calibration/legacy 清理不一致，首轮审阅确认不存在 Stage F 因果回归；这些问题保留在 repo-wide ledger，未通过修改 expected count 或增加 skip 隐藏。

## 6. 复审重点

1. builder 与 decoder 是否都只通过 `_project_capture_record` 产生 typed delta；
2. resolution envelope 的 schema/provider/version/revision 是否均为精确后置条件；
3. readiness/diagnostic 是否确实只存在 raw provenance，不再冒充 Stage F contract 字段；
4. 固定 `PYTHONHASHSEED=0` 是否形成可复现实验合同，同时未掩盖 semantic universe 差异；
5. 前三轮通过的 authority、launch/subject、producer closure 与 mutation gate 是否保持成立。
