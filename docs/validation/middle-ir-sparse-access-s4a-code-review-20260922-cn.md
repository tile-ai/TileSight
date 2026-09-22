# S4a 精确稀疏条带：独立代码审阅

日期：2026-09-22。对象：`tilesight-middle-coverage-20260922` 工作树，基础提交 `cc51c9f4ee47b0099ffff1bcf3b5ae201e7424ed` 上已冻结、未提交的 S4a 差异。审阅者与实施者分离。

## 1. 结论

**限定 CODE PASS：未发现本批差异内应阻断整合的产品问题。**

通过范围仅为已批准的同 view、shared/dynamic_shared、单变化维精确条带表示，以及 synchronization/frontier 的一致消费。不是通用稀疏、多维关联、跨 view、private/global sparse 支持，不代表两个 GEMV 或固定 54 项完成端到端验收。

两个原 GEMV 配置仍为 **unsupported**，`kernel_body_seconds` 和 `ii_seconds` 都是 null。它们越过原 `sparse_access_image` 同步首阻断，但后续访问版本证明尚未完成。不得将该进展记为模型完整通过或取得 latency。

本次只新增本审阅记录，没有修改产品、kernel、成本、参数、测试期望或其他工作树；未提交、推送、执行 GPU/NCU/CUPTI、重新 lowering 或重跑远程扫描。

## 2. 范围与冻结核对

已完整阅读：

- `docs/plans/middle-ir-sparse-access-images-design-20260922-cn.md`
- `docs/plans/middle-ir-sparse-access-images-design-review-20260922-cn.md`
- `docs/validation/middle-ir-sparse-access-s4a-validation-20260922-cn.md`

检查工作树及上级适用位置，未发现 `AGENTS.md`。核对了全部六个产品文件和两个测试文件；并读取所依赖的 resolver、原 CopyGroups 协议、frontier 分区/读版本合并和后端 complete 门槛代码。

| 产品文件（相对 `src/tilesight_for_tilelang/`） | 核对重点 |
|---|---|
| `contracts/source/access.py` | 条带合同、规范化、旧矩形与 rank-0 区分 |
| `model/queries/access_images.py` | 有限联合枚举、精确整数/域/guard/view 边界 |
| `model/graph/pipeline_data.py` | 共用查询、原访问身份、稀疏禁止 dense 回退 |
| `model/graph/synchronization.py` | 相同精确集合展开，单 completion 及发布协议不变 |
| `model/graph/access_frontier.py` | piece membership、读版本聚合、预算和原访问回调 |
| `model/graph/ordered_async.py` | 明确拒绝稀疏记录进入旧单矩形 WGMMA 合同 |

测试文件：`tests/test_sparse_access_images.py`、`tests/test_source_pipeline_contracts.py`。未发现 kernel 名称分支、替代配置、成本/吞吐修改或高级 IR 回退。

审阅者独立计算上述八个文件的本地 SHA256，并通过 `ssh tileops-dev` 只读计算部署 `/home/ang.gao/middle-coverage-s4a-20260922-Ks48bp` 中对应文件的 SHA256；八项均与实施验证记录逐字匹配。因此本次审阅、独立本地测试和已存远端定向结果对应同一产品/测试快照。

## 3. 逐项审阅

| 要求 | 实现及反例保护 | 结果 |
|---|---|---|
| 空洞不被包围盒填满 | 原矩形证明先行，仅明确 `sparse_access_image` 拒绝时进入新查询；所有根联合求值，只有一个维度可变化。只合并相交/相邻区间，输出仍保留空洞。 | 通过 |
| 不混合时间实例 | 查询使用当前 CTA/serial 坐标及 finite-state；不合并不同实例。尚未绑定的非线程轴只接纳 parallel/vectorized，未绑定 temporal 拒绝。 | 通过 |
| 不采用代表线程猜测 | 相关线程轴必须由有效 actor 域覆盖，枚举其全部参与坐标；检查坐标长度、轴身份、整数、范围和空域。原代表坐标会被完整 actor 枚举覆盖。 | 通过 |
| guard 与来源保持 | 显式 predicate 和 enclosing branch 都进入检查；guard-only 相关轴进入联合预算。部分/未知 guard 不作过滤猜测，而是拒绝。索引引用使用 axis fact ID，不按显示名或 kernel 名判断。 | 通过 |
| 中间值和完整 view 边界 | 复用现有 resolver，逐个表达式检查整数 dtype 范围；抵消后看似合法的中间溢出仍拒绝。有限状态 definition 使用当前保存值；非现有有限状态合同的表读地址拒绝。每维检查负起点、完整 region 宽度和 view 上界；未知 shape 不视作无界。 | 通过 |
| 范围与枚举预算 | 仅 shared/dynamic_shared；地址与 guard 的空间因子使用联合笛卡尔积 4096 上限，不是每维单独放大。多变化维及原其他拒绝原因不转成条带猜测。 | 通过 |
| 合同不冒充 rank-0 | 多条带用 `intervals=()` 配合非空 `interval_pieces`；集中 helper 区分旧 scalar，拒绝冲突、混 rank、非正/负区间、未排序、相交或相邻未合并条带。新字段自然进入 dataclass 内容摘要，未引入冷解码授予 live 资格的路径。 | 通过 |
| synchronization 与 data 一致 | 两者调用同一 `_access_rectangles`；同一次 copy 的 pieces 仅展开 destinations/footprints，仍属于一个原 request/completion。CopyGroups 的 commit、wait、publication 状态机未改。hole 不相交可通过，任一真实相交 piece 仍阻断；wait 后未 publication 仍拒绝。 | 通过 |
| 读版本不丢失 | frontier 每个 piece 保留原 `(position, access)`；分区继续使用原 endpoint DAG。不同 writer 可覆盖不同 pieces，但按原 position 合并来源，缺任一 piece 的 writer 仍 unresolved；原回调收到原访问对象。 | 通过 |
| budget 不通过回退绕开 | 稀疏 memberships 和实际分区 cells/memberships 受原预算控制；未增加默认上限。稀疏 buffer 不进入旧 dense；`_overlap/_covers` 主动拒绝稀疏误用。WGMMA 关系构建及查询均拒绝稀疏。 | 通过 |
| 原计量和通过门槛不放宽 | 未由集合 cardinality 重写 Work、流量次数、phase、source HB 或成本。旧 stride-hole 测试仍要求 incomplete，只把原因从无法表示集合改为缺覆盖写入者。后端完整 data proof 门槛不变。 | 通过 |

上述是本批审阅结论，不声称所有后续访问版本、同步或硬件问题均已解决。

## 4. 独立 CPU 回归

审阅者在当前工作树执行：

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -m pytest -q tests/test_sparse_access_images.py tests/test_source_pipeline_contracts.py tests/test_aligned_access_images.py tests/test_pipeline_access_frontier.py tests/test_ordered_async_access.py tests/test_managed_copy_groups.py tests/test_partitioned_copy_publication.py tests/test_source_synchronization.py
```

结果：**218 passed、27 skipped、1 warning，8.80 秒**。本地依赖跳过不作为真实 TileLang 通过证据；warning 为已有 `test_aligned_access_images` 向 pytest parametrize 传入迭代器的弃用提示，不是测试失败。

覆盖了新增精确集合/边界/guard/有限状态反例及既有 aligned、frontier、ordered_async、copy publication、synchronization 回归。`git diff --check` 无错误，只有工作树既有 LF/CRLF 提示。

实施者记录的远端最终结果为 **245 passed、0 skipped、13.88 秒**。本审阅没有重新执行该远端批次；在指定部署可见位置未找到对应 JUnit/测试日志，因此此数字明确引用实施验证记录，不冒充审阅者逐项复验。下述真实 GEMV 则已直接核对保存的原始结果。

## 5. 两个原 GEMV：直接核对已有产物

只读证据根：

`/home/ang.gao/middle-coverage-s4a-20260922-Ks48bp/artifacts/gemv-r1`

审阅者读取 `results.json`、两例 `profile.json.gz`，检查各 case 产物列表，并核对：

- `manifest.json` SHA256：`83a8b9d7e83f10d4b7e8ba55dd4c50d1e8af0f9a6812db2e6cd1df08d7d59046`
- `results.json` SHA256：`47cf384e2ab4674e0f7026f9a5379fc0725874a4810cc700d498860b1ec2e028`

| 原配置 | 最终状态 | 中间 assessment | Work partial compute/access | 最终 kernel/II 秒 | 进程墙钟 |
|---|---|---|---|---|---:|
| `gemv-smallbatch-m1-n2048-k8192` | unsupported | complete；23 phases / 46 dependencies | 0 / 0 | null / null | 12.232783 秒 |
| `gemv-smallbatch-m2-n2048-k8192` | unsupported | complete；23 phases / 65 dependencies | 0 / 0 | null / null | 14.135722 秒 |

两份 profile 的 `tilesight_periodic.source_pipeline_error` 均为：

```text
finite execution class requires complete access-version proof
```

已核对该异常在实际 `prove_source_pipeline_data` 返回之后、`data.status != complete` 或存在 unresolved 时触发。这证明本轮没有为得到预测结果而绕过后续证明门槛；不据此推断具体 unresolved 原因为几何、版本冲突或预算，因为这批 profile 未保存内部细目。

原 `sparse_access_image` 已不再是这两项首阻断，可以记为有限进展；建树 complete 和 Work 无 partial 不等于完整模型通过。没有最终 latency，也没有独立 sync/data/solver 时钟可另行填报。两个 worker 并行，不能相加进程墙钟当作批次耗时。

## 6. 交接限制

允许主会话按已批准范围整合本批组件；后续 GEMV 访问版本问题应先取证再单独设计，不在本审阅中要求临时扩大集合、伪造依赖或放宽预算。

原固定 54 检查点仍是历史 **31 complete / 18 unsupported / 4 failed / 1 timeout**，本批没有全量重跑，不更新该统计。容量问题和非法 kernel/config 继续保留原身份，未以新 case 代替。本限定 CODE PASS 不等于整体验收批准。
