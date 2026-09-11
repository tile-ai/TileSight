# 历史示例回归输入

这些文件从提交1e12c10的examples目录移入，保留当时的kernel写法和配置。不作为用户演示，也不随wheel安装。

- kernels/gemm.py：普通T.Pipelined GEMM，区别于当前examples的显式WS GEMM。
- kernels/softcap_attention.py：旧softcap Attention，区别于GQADenseWsKernel。
- kernels/elementwise_reduction.py：旧混合示例。
- configs/：原有配置，保留历史复现信息。

迁移时只更换测试和工具的路径，不改变原始kernel内容或模型预期。历史复现脚本的`--examples`参数应指向本目录下的kernels。
