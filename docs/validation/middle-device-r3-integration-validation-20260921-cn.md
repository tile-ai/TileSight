# R3 两项访问证明修复：合并回归

2026-09-21。范围仅为私有标量相反分支排除、等价守卫下的 reaching-store 证明。两项各有独立设计/代码审阅；本文件为共用验证，不宣称整个 R3 或全仓完成。

## 执行身份

- 主代码：middle-ir experiment checkout，未提交改动叠加于 fe5630959b1709dcad626c25d211b08c81f2b731。
- 唯一新增产品修改文件 `model/graph/dependency_proofs.py` SHA256：`0956c573d98459ff14a2b9d53c5f449bd66f7e75cfbc68b90ef0941b98b37272`。
- 183 独立目录：`/home/ang.gao/r3-dependency-20260921-gm3eBN`，来自已核证 R1/R4/manifest 快照，加上述产品文件及测试。
- TileSight preview 7dd2179f0e8f89039cd1296b184750cde759fa5d；TileLang 0.1.12；仍使用 DAG/model_native，不切换 Program/analyze。
- CUDA_VISIBLE_DEVICES 为空；正式 source→middle/device capture→prepare→profile 路径。未新增 GPU/NVCC/NCU/CUPTI 执行。设备 IR 来源与 kernel 级接线不变。

## 定向集成测试

覆盖 private scalar、equivalent guards、source dependency closure、access relations、sibling/nested thread partitions 六模块：本地123 passed/1依赖skip（4.27秒）；183 **124 passed/0skip（5.15秒）**。远端 `r3-integration-unit.xml`；本地 Temp/r3-integration-unit.xml。单独模块反复运行次数不相加。

前一批 manifest/R1/R4 的全套1533 passed/272 skipped仍作为此前基线，本次不冒称已重跑全套，也不重复扫描272项。

## 正式模型回归（两worker，每例240秒上限）

| 测例 | 状态 | latency（微秒） | 总进程时间（秒） |
|---|---|---:|---:|
| GEMM 8192³ | complete | 2356.0859203220186 | 15.44 |
| GQA 8192 | complete | 856.0179174004867 | 187.78 |
| GELU 67108864元素 | complete | 71.23139047619047 | 8.23 |
| Sum 8192×8192 | complete | 36.04919999999999 | 6.27 |
| shared-expert-dense-gate-up | complete | 5.064383924932942 | 51.99 |
| shared-expert-dense-down | native unsupported | 无 | 20.20 |

两目标均已通过原依赖阻断，assessment complete，135 phases/76 dependencies，工作量partial项均0。gate-up恢复完整latency；down在后续跨CTA写范围证明遇到 `cta_memory_unknown_or_out_of_bounds_buffer_extent:access:0067`，需另查有效范围裁剪，不在本轮放宽检查。

四代表对照 R1 的相同配置正式结果：source/middle/normalized/host/device五份IR逐字段相同，latency精确相同。完整profile差异保存在 `r3-representative-comparison.json`，未过滤叶子后再声称“完全一致”：跨进程stable_id及派生digest/signature/schedule_id、采集时间有差异；审阅者需核证其边界。比较脚本明确列出四个固定case，缺一或非complete即失败，未从六项中静默选成功项。

原始结果、每例输入case、IR、bundle、profile和worker日志均在远端 `r3-integration/`。本地Temp保存 `r3-integration-results.json` 与完整比较JSON。没有覆盖或修改R1基线。

## 保留问题

- FP8 indexer：原22依赖误判已关闭，但正式入口停在两个私有循环状态决定工作次数的求值；没有latency。
- shared-expert down：有效访问范围与跨CTA隔离证明未闭合；不能按gate-up结果放行。
- MLA：同步完整不等于数据版本完整；详见独立调查记录，未修改实现。
- 272项完整覆盖数字仍沿用冻结扫描，不根据本次部分重放生成新的全仓成功率。

最终批准范围见两份R3独立代码审阅。不在本记录中提前批准下一类修改；未commit/push。
