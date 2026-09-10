# TileOps 大参数扫描：证据与复现资料索引

状态：扫描进行中。本索引列出已经保存的资料，不表示 217 个测例全部执行完成。
目标设备占用导致主批中断，详见[中断记录](tileops-large-only-device-interruption-20260909-cn.md)。
中断时已有的 CUPTI 原始资料已完整归档；全仓最终结果仍待剩余部分完成。

## 1. 测例与覆盖范围

- [217 项测例](../manifests/tileops-large-only-all-concrete-cases-20260909.json)：测试入口、参数覆盖、预期 kernel、8K 规模依据。
- [全仓范围说明](../manifests/tileops-large-only-scope-notes-20260909.json)：共享基类、包装类和多 kernel 范围限制。
- [历史 Python/TIR 扫描](../manifests/tileops-source-only-latency-stage6-summary.json)：191 个代表入口，172 个取得时间、19 个入口不可用。
- [本轮进度](tileops-large-only-reviewed-progress-20260909-cn.md)：实际触达与计划触达分开；固定全仓类数为 226。
- 新增测例源码在 `tools/fixtures/`，部署到 TileOps 的独立测试文件；上游已跟踪源码不修改。

每个模型 case 的 `.json` 保存实际 kernel 参数、config、输入 shape/dtype/stride、
原测试 ID、覆盖参数、测试文件 SHA、随机种子、Torch 版本和实际捕获的 PrimFunc SHA。
`.tir.txt` 与 `.profile.json` 分别保存分析输入及完整模型输出。
输入采用固定测试生成方法，不保存所有大 tensor 的逐字节副本；复现需要匹配所记录的软件版本及生成过程。

## 2. 实际源码快照

| 资料 | 范围 | SHA-256 |
| --- | --- | --- |
| [adapter 源码](../manifests/tileops-large-only-adapter-source-20260909.tar.gz) | 服务器实际 `src/`、`tools/`、`pyproject.toml`，含扫描桥接和新增测例；不是只归档 HEAD | `160f545c5a782cc4531b11c96fe4955e520c5a2b1622dfdebdbe58758e9b691e` |
| [TileOps 上游源码](../manifests/tileops-large-only-upstream-source-95ba6cae.tar.gz) | 固定版本的 LICENSE、src、tests、workloads 及依赖约束；不含本轮新增 fixture | `c35cdc8cc284a21850a140242e6ed63bee68a1b758a26003016b676c1558792c` |
| [TileSight 模型源码](../manifests/tileops-large-only-tilesight-source-48e4158.tar.gz) | 固定版本的 tilesight 包、README、setup/pyproject/requirements；不是整个上游仓库或外部数据集归档 | `2caac3330c4c7750fb512f7429a17547da5d59ad0375542f877eb60fb6c29d90` |

TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`。
TileSight revision：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
本轮 adapter 工作树有扫描前的未提交修改，所以 commit 不能单独表示实际实现；
以源码快照及每批 `source_sha256` / `source_unchanged` 记录核对。
源码包用于复现此次 source-path 实验，不宣称是通过 wheel 发布验收的独立分发包。

恢复阶段另存[续跑版源码](../manifests/tileops-large-only-adapter-resume-source-20260909.tar.gz)，
SHA-256 `919c851df33b50c525f165fd8260030a0d3dbb098f0bf37abede317525f2f874`。
模型 src 不变；工具新增指定 session 续跑和事后排除记录汇总，已经独立审阅并通过 62 项测试。
运行时 runner SHA 为 `867e057ec11ae19833e107c78b73d7592c67d1e8b60f711cf379f6c5eea1b136`，
汇总器 SHA 为 `b1a5b63531a875e55f267d85ea2093468ddb4f6f46abb39c36aff19aa169a316`，
部署后已核对本地/服务器一致。原源码包保留，不以续跑版覆盖历史版本。

## 3. 模型与环境

- [173 项完整模型记录](../manifests/tileops-large-only-extended-model-20260909.tar.gz)，
  SHA-256 `b8b3e55a05d08c62cbe4ec735e6da18c3fc12288a99367d3e5d5d0db3384dd72`。
  包含成功与失败项、TIR、完整预测、入口记录、日志和源文件摘要，没有删除失败测例。
- [环境记录](../manifests/tileops-large-only-environment-observed-20260909.json)：Python、已安装包、仓库状态、GPU 和源文件摘要。
- [r6 中途逐 case 结果](../manifests/tileops-large-only-progress-r6-20260909.json)：
  含原始 Activity、各进程条件与资格判断；不是全仓最终结果。

模型只使用 Python/TIR 和官方 TileSight H200 cost/访存/流水接口，不读生成的 CUDA、PTX 或二进制资源元数据。
CUPTI 测量当然需要实际编译执行 kernel，这些编译输出不反向输入预测模型。

硬件为 183 的 H200，UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，
SM 锁定 1500 MHz、显存 3201 MHz。完整环境及每次测量的监控记录优先于摘要文字。
官方能力表自己的频率/吞吐来源与实测锁频条件分别保留，没有为了匹配实测而修改官方表。

## 4. CUPTI 条件与有效比较

每 case 三个独立进程；每进程先预热 5 次，再捕获最多 20 次，独立输入副本预算 16 GiB，至少 5 次。
采集范围只包围目标 JIT 调用，不包括上层 Torch 数据准备和数值检查。
独立输入地址不等于逐次清空 L2；本轮没有测量 L2 hit rate，也没有宣称真实流量全来自 DDR。

保留两份元数据：原始 `.json` 是捕获记录，`.test.json` 附加原测试断言结果并引用捕获记录。
每个 session 还有 `.nsys-rep`、SQLite 导出、监控和测试日志。
有效比较要求实际设备/频率正确、同一 PrimFunc、一次目标调用只有一个 GPU Activity、原数值检查通过，
且进程内 `(p90-p10)/median ≤ 5%`；三个有效进程的中位数范围相对总体中位数也不得超过 5%。
不删除慢样本，不将多 GPU kernel 的时间相加冒充单 kernel 时间。
10% 是调查阈值，不是扫描成功或失败的判定。

完整 `.nsys-rep`、SQLite 和日志仍保存在服务器，主批中断快照另有本地副本：

```text
/home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/
  extended-cupti/
  supplement-cupti/       # 后续批次，尚未宣称完成
  leaf-cupti/
  final-leaf-cupti/
```

当前中断主批的完整包为 `artifacts/tileops-large-only-20260909/extended-cupti-interrupted.tar.gz`，
129,467,310 bytes，SHA-256 `76a60f076794d80fa89df71423a6c7ae5470eac28ba9b754042fcfd0e6f045c6`。
包含 399 个 session 的现有记录、nsys/SQLite/监控/日志，以及主批进度和停止日志。
服务器副本是 `large-only-scan/extended-cupti-interrupted.tar.gz`。
这个大包放在已忽略的 artifacts 目录，不作为普通 Git 文件提交；正式移交时需连同文件交付，不能只有摘要。
后续批次完成后还需追加各自全量原始包，本索引不会以少量代表证据替代全量记录。

## 5. 已完成的原因核对

- [模型误差记录](tileops-large-only-early-diagnosis-20260909-cn.md)：按 case 引用实际 TIR、Timing 和 CUPTI，确定事实与候选原因分开。
- [失败分类](tileops-large-only-failure-analysis-20260909-cn.md)：入口、动态参数、语义/依赖、预算、数值、多 Activity、稳定性分别记录。
- 各专题的小证据包及其 SHA 在对应章节中；部分包只包含元数据，不包含 nsys/SQLite，已明确标注。

本轮没有修改模型、kernel、容差或采集条件以消除误差。扫描完成后的修复另行形成方案。

## 6. 第二次中断的续跑原始证据

本地 `artifacts/tileops-large-only-20260909/extended-cupti-resumed-interrupted.tar.gz`
保存续跑全部 15 个 session 的已有 nsys、SQLite、监控、测试和日志，以及进度及停止日志。
SHA-256 `62d67dd9538610c3605f95942ecdc1072129800aca8242ca339cdc1111fe92c6`，已与服务器副本核对一致。
原批和续跑分开归档，任何一项不能替代另一项。

r7 汇总同时消费原排除清单和
[续跑排除清单](../manifests/tileops-large-only-resumed-measurement-exclusions-20260909.json)，
保留所有原始数值，但不使用四条无法确认设备独占的记录计算正式误差。
此时补充批次仍未执行，不能宣称该包包含全仓全部预定测例。

r7 的 JSON/CSV/Markdown 汇总另存为
[阶段汇总包](../manifests/tileops-large-only-progress-r7-20260909.tar.gz)，
SHA-256 `1a81821cf9de8e0ddfbb96b72694aca84c56c1163774328ab254a629d84d3143`。
它包括 case 参数、历史入口对照、实际 kernel 身份、测量 session 和排除说明，
但不能替代上面的原始 nsys/SQLite 包及完整模型源码/TIR。

主批剩余 6 case、18 session 的[第二次续跑清单](../manifests/tileops-large-only-resume2-session-plan-20260909.json)
已经与 r7 有效尝试逐项核对，无重复项；清单已准备不代表已执行。

## 7. 9 月 10 日主批余项

第二次续跑现已完成，全部 18 个 session 的原始证据归档为
`artifacts/tileops-large-only-20260909/extended-cupti-resumed2-complete.tar.gz`，
SHA-256 `94510e7b3e82c17181a7798743f341e936910d8d07a056c422c1e59477c0bb14`，
已核对本地和服务器副本一致。该包与前两份主批 CUPTI 包一起保留，不能单独代表完整主批。

[当日环境记录](../manifests/tileops-large-only-environment-resume2-20260910.json)
确认同一 GPU/频率、同一 156 文件模型源码和相同软件版本；未更换设备或成本表。
后续补充批次仍在执行，其完成后的原始包另行追加。

## 8. 第一批补充模型的完整证据

[27 个补充模型测例](../manifests/tileops-large-only-supplement-model-20260910.tar.gz)，
SHA-256 `5a68c96add0553c7b85d76e132cb35c084b403d641ff4a79eb74a3a446f76e33`。
包含 freeze、progress、逐项 JSON/TIR/日志和整批日志；25 个返回模型时间，2 个未成功入口均保留。
对应 CUPTI 队列已经启动，原始测量包需等批次结束再归档，当前不宣称已完成。

该补充 CUPTI 批次现已全部尝试结束，完整原始包为
`artifacts/tileops-large-only-20260909/supplement-cupti-complete.tar.gz`，
SHA-256 `929fa0b7927dbffbcf074ca212b715cfc0a35ea9dfb2a03cab61cb52f3263798`，本地与服务器已核对一致。
包内含所有该批实际采集的 nsys/SQLite/监控/测试/日志、progress 和整批日志，失败和不稳定项不删除。
模型包与原始测量包共同覆盖这 27 个 case；它们不包含后面的 17 个待测 case。

## 9. 最后两批和最终完整汇总（2026-09-10）

所有测量批次已结束。下表新增包均已与服务器 SHA256 核对一致。
`docs/manifests/` 保存模型和汇总包，`artifacts/tileops-large-only-20260909/` 保存大体积原始采集包。

| 文件 | SHA256 |
| --- | --- |
| tileops-large-only-leaf-model-20260910.tar.gz | 90154fa7e393a75b0a52bc7d27d7db0481976b8656556a16c6e8efbf4c69d72b |
| leaf-cupti-complete.tar.gz | 1af017126b0a17c80f2ac660c78e1fb7fa4f2c52c0767f36385852d673f7920a |
| tileops-large-only-final-leaf-model-20260910.tar.gz | 438f6465bf72ae5c1d7a94769222ab9d871c448e311818a43bc2c4ea0343fe35 |
| final-leaf-cupti-complete.tar.gz | 3903ed883e4a17b4485b32830e00f394daac64bcb112e910fd9ae56553dc09d4 |
| tileops-large-only-progress-r9-20260910.tar.gz（中间快照） | c8d76ec279b8642b4f9da6b1e344d31e151287c89657bb868170a5c347b9ecec |
| tileops-large-only-final-report-20260910.tar.gz（最终） | d0b812000c5aa0b3ba303bb67d4c6118647cf270e42b6ded9f7fb1bab97104f3 |

最终四份模型包分别覆盖 173、27、9、8 项，共 217 个唯一 case。
六份 CUPTI 原始包分别为原主批、第一次中断续跑、第二次完成续跑、supplement、leaf、final-leaf。
保留全部 513 条 session 及已有原始文件；四条排除记录仍在原包内，不改写原始 valid 标记。

最终汇总命令的参数（在已记录 adapter 部署目录执行）：

```bash
python tools/summarize_large_tileops_scan.py \
  --inventory large-only-scan/selection-all-concrete.json \
  --runs large-only-scan/extended-model large-only-scan/supplement-model \
    large-only-scan/leaf-model large-only-scan/final-leaf-model \
  --runtime large-only-scan/extended-cupti large-only-scan/extended-cupti-resumed \
    large-only-scan/extended-cupti-resumed2 large-only-scan/supplement-cupti \
    large-only-scan/leaf-cupti large-only-scan/final-leaf-cupti \
  --measurement-exclusions large-only-scan/tileops-large-only-measurement-exclusions-20260909.json \
    large-only-scan/tileops-large-only-resumed-measurement-exclusions-20260909.json \
  --static-inventory large-only-scan/tileops-kernel-static-inventory-stage7.json \
  --scope-notes large-only-scan/tileops-large-only-scope-notes-20260909.json \
  --baseline large-only-scan/tileops-source-only-latency-stage6-summary.json \
  --output large-only-scan/final-report-20260910
```

本地 CSV 与汇总包中的 CSV 字节一致。源码冻结在生成 HTML 报告之前；
本地另行授权的展示修改不回写服务器实验源码。
结束后[环境快照](../manifests/tileops-large-only-environment-final-20260910.json)
确认 156 个模型文件、工具、上游测试/workload 与运行前一致。
快照是在结束后的新 SSH shell 中采集，运行环境变量为空；实际采集环境见各批 freeze/监控。

[最终报告](tileops-large-only-final-report-20260910-cn.md)替代本文此前“仍在执行”的中间状态。
归档完成不等于全部测量有效，失败和范围限制均保留。
