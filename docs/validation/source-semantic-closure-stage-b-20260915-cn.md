# 第二组：显式 async-copy / wait 接线

状态：设计与修改后实现独立审阅均通过（`semantic_closure_design_review`，CODE PASS），四代表例回归完成。

## 实现边界

源级 `tl.tileop.async_copy` 使用现有 Copy builder，保留 global→shared 范围和 `cp_async` transport。固定 TileLang 对非 pipeline 管理的显式 copy 自动提交 group，但不自动 wait。同步解释器新增 submit/wait 协议，使用原有事件、访问版本证明、官方 Timing 和有限 DAG 组装。

普通完整 CTA 使用实际 thread-binding 域，不伪造 warp-specialized 分区。原来的分区执行和新的完整域共用 `execute_actor`。`wait_group(0)` 等各线程自己的提交；独立的 full-CTA `sync_threads("shared")` 负责发布，issue/wait-entry/release/completion 均保留。等待前独立计算只依赖 submit issue，不被强行放到拷贝完成后。

本轮限制：显式非零 wait、缺 wait/barrier、跨分区 cp_async、pipeline-managed 提交、尚未发布就重用/消费同 shared buffer，均明确不支持。不为这些情况新增成本模型或删边。对不同切片但同 buffer 的未发布复用，目前保守拒绝，尚未做区间级扩展。

完整 CTA copy/wait 图选择已有有限 source-order DAG 路径，不依赖 mbarrier 周期折叠；记录选择原因 `explicit_full_cta_copy_wait_finite_graph`，不声称最短周期 II。真实访问版本证明仍必须完整。

## 验证

环境与隔离副本同[第一组](source-semantic-closure-stage-a-20260915-cn.md)，GPU 隐藏，不读取编译产物，不运行 NCU/CUPTI。

- 新增 `tests/test_source_async_copy.py`：单/双提交、3 轮复用、等待前独立计算、wait 与 CTA barrier 分离、配置拒绝、官方成本按次绑定。32 个 float32 的每次拷贝 read/write 各 128 bytes，循环 3 次不在单次 Work 中重复计数。
- 第一组及相关依赖/同步/驻留/流水/catalog 合同合计 **161 passed**（包含新增 11 项）。最后一次汇总用时 13.23 秒。
- 原始 `gdn-prefill-recompute-w-u-from-A-bthd-tl-s8192` 正式源入口完整：17 operations、30 accesses、23 phases、33 dependencies，kernel-body latency **58.200003685 µs**。
- 结果目录：183 `/home/ang.gao/semantic-closure-20260915-525Nzu/stage-b-one/`。测试条件、源码与参数沿固定 `tools/tileops_cases/cases.yaml`，未改变测例。

开发中普通 barrier 的 scope 最初错误走数值求值器，后改为核对已有字符串 literal；测试最初误用私有 Timing 容器字段名，已修正。这两次测试失败没有被隐藏为通过。

独立实现审阅进一步发现 `no_implicit_async_commit_wait` 注解也能禁止自动提交，不能只检查 loop stages。已在创建访问事实之前拒绝非零/无法解释的该注解，并补非零拒绝、零接受以及 `T.Pipelined` 拒绝的三项真实 TIR 测试，修改后复审通过。

四代表正式回归在 `stage-b-regression/`：GEMM 2191.467054 µs、GQA 817.974222 µs、Sum 36.049200 µs、GELU 71.231390 µs。semantic 统计与全部最终结果字段均与基线相同；GEMM/GQA 中间记录只变来源及派生摘要，事件、资源和数值不变。没有重新运行 GPU 采集。

本组只证明接线与回归，不代表性能预测误差已经验证。剩余控制/依赖和资源投影问题继续按实施计划处理。
