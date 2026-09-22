# S4a 精确稀疏条带：实施与定向验收交接

2026-09-22。状态：IMPLEMENTED / TARGETED VALIDATION DONE / CODE REVIEW PENDING。
不是全覆盖通过报告，也不是原固定 54 的新统计。

## 结果先行

- 独立设计审阅限定 PASS 后实施；只改 6 个产品文件与测试。
- 183 CPU-only 相关回归最终 **245 passed，0 skipped，13.88 s**，含 31 个新增专用测试。
- 两个原 GEMV 配置均越过原 `sparse_access_image` 有限同步首阻断，
  但均在后续有限执行类的访问版本证明门槛停止，仍 **unsupported**，没有 latency。
- 两项中间 SourceDAG assessment 都 complete，Work 的 partial_compute、partial_access 都是 0。
  不把建树/Work 完成当成端到端完成；没有修改下一阻断，也没有把未知错误归为 kernel 错误。
- 固定 54 历史 **31 complete / 18 unsupported / 4 failed / 1 timeout** 不改。
  原容量两项仍保留原失败身份；没有新建补充或替代配置。

## 身份、隔离与冻结

工作区 `C:/Users/AG/新建文件夹/tilesight-middle-coverage-20260922`，
分支 `feat/middle-ir-coverage-20260922`，HEAD 仍为
`cc51c9f4ee47b0099ffff1bcf3b5ae201e7424ed`；产品起点 bd19a9e。
当前待审实现是该提交之上的未提交 diff，不冒充 clean commit。
旧 recovery 工作区未动；未引入高级 IR 回退；未 push。

独立部署：`/home/ang.gao/middle-coverage-s4a-20260922-Ks48bp`。
原两项完整产物：`artifacts/gemv-r1`；测试和扫描都已结束，此部署现在保持不变。
如 code review 需要修补，另建部署目录后验证，不覆盖本轮证据。

环境：`CUDA_VISIBLE_DEVICES=`、`V2P_NUM_SMS=132`、`PYTHONDONTWRITEBYTECODE=1`、
`PYTHONPATH=src:.:runtime/src`；Python
`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`；固定 TileSight root
`/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`。
无 GPU 执行、NCU、CUPTI；不修改其他任务部署或运行中的扫描代码。

完整 scan manifest SHA256：
`83a8b9d7e83f10d4b7e8ba55dd4c50d1e8af0f9a6812db2e6cd1df08d7d59046`。
完整 results.json SHA256：
`47cf384e2ab4674e0f7026f9a5379fc0725874a4810cc700d498860b1ec2e028`。
base.tar SHA256：`9d337ff15af9ccf7a31958bd27d7610bbb82adda39e2e9ce5ff97faa1c9972ba`。
扫描 manifest 记录了全部实现文件/测例参数摘要；产品和测试的本地/远端字节摘要已逐项核对：

| 相对文件（src/tilesight_for_tilelang/ 下除 tests 外） | SHA256 |
|---|---|
| contracts/source/access.py | `f86b8ffaecfa955fc6916a0ed261ecc1217864421d7cb791fadbac25e9da7737` |
| model/graph/access_frontier.py | `74a9fc018cf318a397446b2773ec5069aa76e256ffb5e97875fcb3daf7a2fca9` |
| model/graph/ordered_async.py | `51cee0a74b3fba87cb9ebf54aac31286a528ac0192075fdfe3e297f010b1d87e` |
| model/graph/pipeline_data.py | `76bc177c8efec0c362400b628ca26e87b2d95a5775e05778de694327b4e96f0b` |
| model/graph/synchronization.py | `875477484b55cfe48317c09863d41c03222c54be2633e66f831f7b0449bab3e3` |
| model/queries/access_images.py | `bf707ea346cd417571e8307c1cea8721fd0254eca826752047beda39101ccdd6` |
| tests/test_sparse_access_images.py | `57af94887fe1203131877a3eb4e5c36eaa7b41edff6d8f447d1f80c025a5ef22` |
| tests/test_source_pipeline_contracts.py | `2d5090e3e9eb84c52e96941f329e28f5eaf9d70e689dfcea4351caf4559da02b` |

## 实施边界

`PipelineAccessInstance.interval_pieces` 是排序、互不相交、单变化维的精确条带；
旧 intervals/rank-0 含义保留，sparse 不伪装成 bounding box。
数据证明摘要自然包含新 dataclass 字段；没有新增 JSON 冷解码路径或 live proof 权限。

原单矩形解析先行，仅 `sparse_access_image` 拒绝进入新增 shared/dynamic_shared 查询。
联合域上限 4096；全部 actor lanes、固定 temporal 坐标、finite-state 当前值、guard、
表达式中间 dtype 溢出、每个 piece 全宽及 view 边界均检查。
多变化维、private/global sparse、任意表读地址、部分/未知 guard、未知 shape 继续拒绝。
有限 actor-local scalar state 仍由现有状态解释器负责，不推测被覆盖的旧值。

同一查询供 synchronization 和 pipeline data 使用。CopyGroups 只接收展开的矩形序列，
原 request 仍只有一个 completion；commit/wait/publication 状态机没有产品改动。
frontier 的每个 piece 保留原 `(position, access)`，读来源按原访问合并；
piece/cell/membership 预算不绕过。sparse 不进入旧 dense fallback 或单矩形 WGMMA 合同。
没有增加 phase、Work、访问次数或 source HB，没有改 cost/吞吐。

## 新验证记录

最终远端命令的测试文件：
`test_sparse_access_images.py`、`test_source_pipeline_contracts.py`、
`test_aligned_access_images.py`、`test_pipeline_access_frontier.py`、
`test_ordered_async_access.py`、`test_managed_copy_groups.py`、
`test_partitioned_copy_publication.py`、`test_source_synchronization.py`。

专用测试覆盖：精确 128 点及时间实例不合并、不规则 actor 域、相交宽度精确归并；
全宽越界/负地址/未知 shape/代表 lane/空 actor 域/未知及部分 guard/中间溢出；
guard-only 空间轴的联合预算、enclosing branch、definition 保存的实例值；
缺 writer、不同 writer 覆盖不同 pieces、partial overwrite、原 callback 身份；
真实冲突、单 completion、wait 未 publish 不放行、cell/membership 预算、
sparse 与 rank-0/dense/WGMMA 区分。

已有真实 TileLang copy pipeline 测试也运行，包含明确 commit/wait/发布正反例，
`test_managed_intent_enters_official_finite_cost_with_same_selection` 验证中间意图、
完整 data proof 和原 transfer cost consumption 合同，未改测试 kernel 参数。

中途本地集合回归 215 passed/27 skipped，以及远端未指定 TileSight root 的
240 passed/5 skipped，均非最终全通过依据。开发中曾有 frozenset/update 编码错误，
已修正后用同一最终产品快照重跑得到上述 245/245；不把失败开发轮算成验收。

## 两个原配置端到端

正式入口：`prepare_source_primfunc/profile_prepared_source`；
`tools/scan_middle_ir.py --case gemv-smallbatch-m1-n2048-k8192
--case gemv-smallbatch-m2-n2048-k8192 --workers 2 --timeout 360`。
原中央 cases 参数与源码未变，没有构造替代配置或冷 bundle 代替正式解析。

| 实测阶段（秒） | m1-n2048-k8192 | m2-n2048-k8192 |
|---|---:|---:|
| get_tir | 2.880249 | 2.726587 |
| prepare | 0.208722 | 0.209020 |
| lowering | 0.267466 | 0.255589 |
| semantic_graph | 0.797297 | 0.733738 |
| values_work | 0.926914 | 0.868873 |
| work_report | 0.237835 | 0.227225 |
| tilesight_native（含同步/数据证明尝试） | 5.599532 | 7.903761 |
| worker 内 elapsed | 11.536792 | 13.539795 |
| 整个进程墙钟 | 12.232783 | 14.135722 |

两个 worker 并行；进程墙钟不能相加当作批次墙钟。
同步、data proof 和 native solver 没有独立时钟字段，单独耗时 unavailable，
不能把 tilesight_native 聚合时钟冒充 solver 执行时间。

m1 assessment：23 phases / 46 dependencies；m2：23 phases / 65 dependencies，
均 complete。两项 Work partial_compute=0、partial_access=0。
最终 profile 的 `source_pipeline_error` 均为：
`finite execution class requires complete access-version proof`。
该错误位于实际 `prove_source_pipeline_data` 返回后的 finite-candidate 门槛；
证明代码没有因集合增强跳过这一门槛。原稀疏同步拒绝已不再是首阻断。
本轮 profile 不保存内部 data.unresolved 细目；尚不能据此推断缺口是其它几何、
真正版本冲突或预算。后续应取证后另设计，不在本轮 hotfix。
最终 kernel_body_seconds/II 均 null，完整 latency 未取得。

## 独立代码审阅交接

请审阅上述 6 个产品文件、新测试及原 stride-hole 测试断言调整。
后者仍要求 incomplete，但原因从“稀疏不能表示”变为“读 hole 缺写入者”，没有弱化保护。
特别检查几何域完整性、全宽边界、原访问身份、原 completion、guard/finite state、
预算与 fallback 隔离，及旧矩形路径是否保持。
代码审阅尚未执行/通过；当前 diff 冻结等待独立会话。下一阶段不提前立项或开反例组。
