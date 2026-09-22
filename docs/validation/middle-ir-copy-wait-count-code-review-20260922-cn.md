# S3c 非负 copy wait 计数：独立代码审阅

日期：2026-09-22。审阅者：`/root/identity_test_fixture`。结论：**限定 CODE PASS，无阻断项。**

依据：[独立取证与已批准设计边界](middle-ir-copy-wait-limit-investigation-20260922-cn.md)。只审阅本批两处范围变化与 `tests/test_managed_copy_groups.py` 增量；工作树中其他已审阅批次不重新计为本次修改。未改产品/测例，未运行 GPU、NVCC 或远端采集。

## 核查结果

- `CopyGroups.wait` 与同步构造器的 `cp_async_wait_group` 分支同时删除 7 上界，仍严格要求 int 且非负；bool 不被当整数接收。
- 同步入口的参与域、参数数量、已解析精确值，以及 implicit-copy 情形只支持 N=0 的约束原样保留。WGMMA 未改。
- 队列完成算法未修改：只完成最老的 `max(0, pending_count-N)` 组。不按 N 新建队列空间，不夹取 N，不将 wait(N) 改为 wait_all。
- 新测试覆盖 8、9、16 的少于/等于/多于 N 个组、重复等待及空提交组序号；1000000 只测试远大于实际队列的情形，不实际创建百万组。尚未提交的 copy 不被 wait(0) 完成，publication 也不能发布 pending/uncommitted copy。
- 旧测试继续验证完成不等于发布、一个组含多个 copy、等待后仍在途的尾组不能读取。新增三个真实 TIR 用例用 N+1 次提交证明最老组可完成，但其本地执行因缺 TileLang 跳过。

## 独立执行

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_managed_copy_groups.py tests/test_partitioned_copy_publication.py tests/test_compiler_wait_publication.py tests/test_partition_empty_commit.py --tb=short -rs
34 passed, 29 skipped in 1.81s
```

29 项跳过来自缺 TileLang/固定官方 TileSight，不算已通过。另执行三个不写入仓库的 CPU 探针：N=8/9/16，各提交 N+2 个非空、互不重叠的 copy 组；wait(N) 仅完成前两个，发布后尾 N 组仍拒绝读取；重复 wait(N) 无新增完成；wait(0) 完成尾组，但正式 publication 前仍拒绝读取。三个探针均通过。

主会话将在冻结扫描结束后同步并补固定环境真实 TIR、两个 native 和四个 example 回归。本记录不预先登记其结果，不将 GDN DH 越过参数拒绝等同于端到端 complete，不宣称硬件汇编/运行已验证任意 N。
