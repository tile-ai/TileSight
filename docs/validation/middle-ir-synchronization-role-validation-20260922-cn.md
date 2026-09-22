# S4c 同步参数分类：正式验收

2026-09-22。DESIGN/CODE PASS；没有修改copy数量、属性取值或同步状态机。

183 `s4c-contracts-r1.xml` 70/70通过，12.83秒；独立本地46/46通过。
正式 CPU-only `s4c-three-r1`，参数不变，均为有限CTA代表加官方grid组合，II不适用：

| 原测例 | kernel body 微秒 | 墙钟秒 |
|---|---:|---:|
| attention-sliding-f16-s8192 | 288.031677 | 49.641503 |
| attention-sliding-varlen-s8192 | 328.835353 | 62.613220 |
| unmapped-gqa-general-prefill-8192 | 1480.193967 | 37.472598 |

此前两项sliding的Layout及假容量拒绝已通过S0d修复；不得再引用旧结果说其配置不可执行。
固定54项分批累计28项complete，另1项用户批准的carry stages1补充成功单列。
尚需最终同版本54项验收；不等同于GPU/CUPTI精度验证。
