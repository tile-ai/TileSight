# 固定54项：同版本端到端检查点

2026-09-22。不是全部通过报告，也不是全仓272项的新覆盖率。

## 结果与条件

原54项全部执行到明确结果：31 complete、18 unsupported、4 failed、1 timeout。
逐项预测、首个阻断及进程耗时见 [结果台账](middle-ir-fixed54-s3b-checkpoint-20260922.json)。
固定参数、源版本、全部实现文件SHA256及每项中间产物保留在台账指向的远端目录。
实现基于e4f6097的未提交工作树；远端没有Git身份，按文件摘要取证，不冒充clean commit。

正式入口为 `prepare_source_primfunc/profile_prepared_source`，中间IR主路径、可选device执行环境，
TileSight预览版本DAG/native接口；183 CPU-only、CUDA_VISIBLE_DEVICES为空，无GPU/CUPTI/NCU。
两个worker、每项360秒上限；原测例与54项分母未改。
各进程墙钟累加1632.484917秒；因并行，这不是批次墙钟。

扫描期间未替换代码。本批是S3b生成路径，尚不包含最后的publication记录校验修补和S3c
wait计数修正；后续验证单列，不覆写本检查点。

## 剩余23项的首个阻断

| 类别 | 数目 | 解释与下一步 |
|---|---:|---|
| 访问集合/版本顺序 | 7 | attention backward两项、二维/三维卷积与分组二维卷积、W4A16两项。前者无序读写不能靠几何修复自动放行；后者继续精确集合/上下文投影。 |
| 有限同步证明 | 5 | GEMV两项、group conv3d、decode RoPE、GDN DH。已定位GEMV稀疏集合、group conv3d空间轴谓词、GDN DH额外7上界；分别处理。 |
| 同storage的不同view | 1 | conv2d 1x1，需要有布局依据的统一地址域，不能把buffer ID不同当独立存储。 |
| CTA上下文/状态/越界证明 | 3 | grouped GEMM、GDN group transition、shared expert down；分别保留具体表达式和输入值依赖。 |
| 真实容量 | 1 | 原carry stages2需要288KiB动态shared；保留失败，批准的stages1补充独立统计。 |
| 逐实例工作量 | 1 | NSA topk，空间copy extent随上下文变化，不能用规范化上界当每次相同工作量。 |
| 工作量阶段失败 | 2 | FP8 lightning indexer、MoE tight，required workload count未确定。 |
| 完整语义/依赖未成立 | 2 | dense FP8存在未解释外部调用等；MLA split1仍有未确定依赖顺序。 |
| 超时 | 1 | persistent causal GQA，在native阶段达到360秒；没有提高预算或登记成功。 |

以上为首个失败点，不承诺消除它就自动得到latency。修复后按同一原测例继续追踪。
31个成功项中也包含此前未计入分批30项的 `gdn-prefill-h-recurrence-bthd-tl-s8192`，
以本次正式结果为准，不将分批累加当最终数字。

## 已核实的两个具体访问例

- GEMV `access:0013` 的shared索引为 `(bk%4,0,tk*8+_k)`。tk是128线程，_k为已绑定的
  内层serial迭代。单次访问确实是间隔8的集合，不能填成1024元素稠密矩形。
- group conv3d `control:0006` 条件为 `i_j_fused < 2048`，该parallel轴extent4096。
  这是空间元素过滤，不是需要所有线程取得同一个真值的标量同步条件；修复需同时保持访问与Work计量一致。

## 补充配置

用户批准 `deltanet-bwd-carry-s8192-stages1`，只将原配置num_stages从2改1，源码不变。
动态shared180224bytes，正式kernel body460.049508微秒（见S0d回归记录）。
该项不在原54分母，不替换原carry失败，也不计为原54第32项。
