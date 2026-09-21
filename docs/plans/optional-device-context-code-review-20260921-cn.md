# 可选 device 执行环境：独立代码审阅

日期：2026-09-21。依据 [v0.2 方案](optional-device-context-plan-20260921-cn.md) 和[设计审阅](optional-device-context-design-review-20260921-cn.md)。审阅同工作树的 optional device 方案 A；保留 manifest、R1/R3/R4 和并行 copy 改动，不替其他审阅者终审 copy/同步/报告语义。本轮不修改产品、不运行 GPU/NVCC/全仓 gate、不 commit/push。

## 当前结论

**限定 CODE PASS，等待主会话合并集成验收。** 主干方向与方案 A 一致：五 IR 完整模块、可选结构选择、中间范围准入、独立选择合同、prepared 与直接成本证明、V4 生产前 eligibility 已接线。OC-1 至 OC-3 均已按下文复核关闭；保留最初发现，避免混淆历史与当前状态。本结论不替四模型、完整测试套件、wheel 或真实 GPU/runtime joint 验收背书。

## OC-1 / P1：一个 host 调用位置不等于一次实际 launch

位置：`model/frontend/capture_selection.py::optional_device_selection`。

选择器仅统计 exact-symbol `tvm_call_packed` 的语法出现次数。若一个匹配 Call 被最终 host 的 For/While/IfThenElse 控制，仍会被选为唯一 launch；函数也忽略了其他尚未理解的调用形式，不能证明没有额外设备执行。原始 middle 单范围不证明后续 host 始终无条件执行一次。

这会让 `select_device_execution` 采用该环境，继而使 `require_runtime_eligibility` 仅凭 adopted 状态生产可关联 V4，与单次执行协议不一致。模型仍可继续，但 device 应 not_applied、runtime 应 not_eligible。最低修复复用位置祖先和已理解 host ABI 形式检查，不要求构造通用 host 解释器。正常参数拆包/assert 与真正控制 kernel 调用的分支需区分。

最低反例：将真实 captured.host_launch 放入两次循环、条件分支；只有一个语法 Call 也不得采用。另覆盖额外未知 launch 形式，不能只数选中符号；现有重复同 Call 两次的测试不足以替代这些反例。

## OC-2 / P1：source live 函数与模块 root 仍可各自自证

位置：`model/frontend/capture.py::CapturedKernelIR.verify`。

host/device 函数已经从模块选择位置派生，但 source_prim_func 仍独立保存。verify 只检查其 `object_snapshots['source_prim_func']`，未重核它属于保存的 source_module 唯一 root。组合替换 source_prim_func 与该独立快照，不改变 source module、五 artifact hash、selection 或 request proof，可让 Prepared 验证依然接受，而 driver 编译读取替换的源函数。

这不是要求抵抗修改私有注册表的任意恶意 Python，而是已约定的 live/模块一致性：快照不能分别正确却互不对应。应从 source module/global key 派生源函数，或 verify 明确核对 root 与 source_prim_func；不使用 map_free_vars 放宽。原始 middle 与 normalized 对应关系也需保留，不能把两个独立快照本身当作变换关系证明。

最低反例：替换 source_prim_func 并同步更新其独立快照，保留全部 module artifact 和 request，不应通过；仅换一个对象或一个 hash 的已有反例不能证明这一组合路径关闭。

## OC-3 / P2：多阶段工具尚未区分模型成功与 runtime 不合格

位置：`examples/run.py`、`tools/capture/validate_ncu_joint.py` 及 selection/report 状态投影。

目前模型路径能成功并返回 device None，runtime manifest 也会拒绝，符合能力分离。但 examples 的 runtime 子步骤非零仍把整个 case 覆盖为 failed；runtime 编排尚未识别 RUNTIME_ASSOCIATION_UNPROVED 为 not_eligible，prepared/scan 也只有 selection 而没有独立的 runtime 资格状态。方案第 8 节明确要求 model complete 与 runtime/joint not_eligible 分列，不能把未运行阶段叫 complete 或用下游资格失败覆盖已完成模型。

要求是最小状态适配及测试，不重写 runtime 或扫描器。报告可与 copy 报告 owner 协调，但设备选择状态不能借 copy 层补写另一份规则。真实 runtime 调用仍须在编译/采集前拒绝。

## 已核对的非阻断路径

- 中间范围在 normalization 前按 R1 typed occurrence 计数；同一语句对象出现两处计两次，外层循环/条件及范围外 call/load 不被默认为无害。
- `_require_equal` 已分相等、可证不等、未知三种情况；未知不再直接归为真实数学冲突。lowering 原异常仍抛出，附带实际 checkpoint 只供诊断，不构成 fallback。
- `KernelExecutionSelection` 不重复 grid/shared 等执行值；bundle 检查 adopted 与 context 存在性，历史 bundle 解码为 None 不自动注册信任。
- prepared proof 包括 selection/context、snapshot 身份、完整 request 与已审 manifest 输入字段；选择重算先于登记。`_VERIFIED_SOURCES` 保留 snapshot 并按 `is` 核对，未使用 IRSnapshot 的值相等。
- native、periodic、finite costs、residency 的统一入口能发现正常 replace 路径删选择记录；not_applied source 附 observed_inputs 被拒绝。现有 None 分支保留 middle shared/launch、1024 字节独立模型余量与原 WGMMA 策略，没有制造候选 device 资源值。
- `prepared_manifest_snapshot` 先调用 live eligibility gate；中央 V4 codec 与纯 JSON select_inputs 没有反向导入 model。context digest 纳入 selection，避免不同未采用理由静默复用。
- scan 已能保存实际异常产物并对 None 序列化，middle unsupported 与编译失败分开；F02 的完整分类证据仍待核。

## 验证状态

实施会话报告本地入口合同 80 passed / 7 skipped；远端初轮 capture 5 passed；第二轮 34 passed / 1 failed，唯一失败为测试使用过时 TIRX LetStmt，已改 Bind + SeqStmt 待重跑。以上尚未由审阅者读取原始 XML，不将其算作独立验证，也不宣称末版 gate 已通过。

OC-1 至 OC-3 修正、真实 CPU 反例和 F02 14 行分类完成后再复审。四代表、本地全套及 wheel 由主会话统一合并执行；真实 GPU/runtime joint 仍未验收，capture v2 与旧观测身份不匹配不得隐式迁移。

## 第一轮修正复核

**OC-1 关闭。** 选择器新增固定 ABI intrinsic 与三类显式 setup helper 的窄白名单；未知调用整层未采用。检查选中调用是直接 Evaluate，并拒绝 For/While/IfThenElse 祖先及可能在 launch 前返回的路径。真实 typed 测试分别变换 final host 为循环、条件和未知额外调用，验证 middle 模型 complete、device None、runtime eligibility 拒绝。此处仅采用已理解固定 ABI，不声称通用 host 程序推理。

**OC-2 关闭。** verify 新增完整 source_module 唯一 root 与 source_prim_func 快照的精确序列化比对；重新 normalize_threads(raw middle) 并与 normalized live 快照核对。组合替换源函数/快照以及 normalized 函数/快照/产物的反例已增加。未使用 map_free_vars 近似证明。

**OC-3 部分关闭，仍有阻断。** Prepared.payload 已独立投影 runtime_eligibility；examples all 在 model complete 后遇 not_eligible 保留模型状态并跳过 GPU 查询；采集编排在 manifest 资格拒绝时记录 capture not_started。run_joint 新增携带 baseline 的 not_eligible 返回。然而该新返回未接 runtime report 消费者：

- `runtime/report.py::build_report` 无条件读取 observed_model_inputs.observation_digest；新 not_eligible 返回没有该字段，CLI joint 输出再交 CLI report 会报“joint result belongs to a different observation”。
- 即便绕过该检查，numerical_comparison 与 export_report 仍假设 source_manifest/joint 预测结构，不能将未联合分析的 baseline 当 joint 预测。
- `tools/capture/validate_ncu_joint.py` 的 run_joint 返回路径也直接读取 joint.selection/joint.memory_cost，未处理该状态。

最低修复是该状态的独立 observation 摘要关联、无数值联合比较的报告分支和 baseline 展示，export 不调用 joint_source_payload；工具保留已到达阶段状态。需一个 not_eligible 结果→build_report/export 的非 GPU 正例，不能只测试 run_joint 返回字典。此项属于已承诺消费者合同，不扩报告平台。

实施会话报告 `/home/ang.gao/optional-device-20260921-T35Ln9/optional-review-fixes.xml` 为 40/40，以及四份本地测试 44/44；审阅者已只读检查远端 XML 首部。四代表尚在运行，不纳入本次结论。此处没有运行模型 gate。

## 最终限定复审：OC-3 关闭

已复读最终修正：run_joint 的 not_eligible 返回独立 observation_digest，保留 baseline/model_status/joint_status 及原因。build_report 验证该摘要，但不进行 numerical_comparison、不把 baseline 注入观测需求诊断；export_report 两处排除联合模型渲染与观测分配导出。既有 HTML detail 明示 model/joint 状态与 reason，不再要求缺失的 joint 预测字段。工具的 post-joint 路径也在访问 selection/memory_cost 前处理 not_eligible，保留真实已到达的采集状态。

`test_optional_runtime_status.py` 已从 import_csv 生成的观测 fixture 经 run_joint 返回走到 build_report/export_report，断言 baseline 保留、无数值比较、无 joint-model 目录、HTML 包含原因，错误 observation digest 仍拒绝。NCU 前资格拒绝的反例保留。这是实际合同导入/报告代码加 mock 模型边界的非 GPU 测试，不是实采观测或真实 joint 执行证明。

独立读取 `C:/Users/AG/AppData/Local/Temp/optional-runtime-status-final.xml`：**65 testcase、65 passed、0 skipped、0 failures/errors，3.009 秒**。没有重跑 gate。结合前述远端 40 项记录和源码复核，当前有限范围没有遗留阻断项。

实施会话另报告四代表仅 prepare 阶段均 adopted，F02 实际 14/14 为 middle 多 launch unsupported；本次最终复审只核 OC-3，未独立重读这两项原始产物，不将其升级为模型成本/数值验收。主会话仍须统一完成合并四模型、全套与 wheel；F02 不得被记为 14 项模型成功。capture v2 旧 runtime 身份不匹配和真实 GPU/joint 未验收限制继续保留。
