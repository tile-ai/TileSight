# 四个用户示例的来源与验证

本轮只整理examples，不修改adapter的模型、语义解释或成本公式。用户示例限定为显式warp-specialized GEMM、GQADenseWsKernel、Sum和GELU；参数及命令见[示例说明](../../examples/README.md)。

## 与既有测试的关系

源码从固定TileOps版本抽出，移除外部Op/Kernel包装、调优与关闭状态的trace包装；保留原有同步、访存与计算表达式。GQA保留双consumer流水，GELU保留原erf多项式。源码与MIT许可一起存储，不需要导入TileOps。

旧普通GEMM、softcap Attention及混合elementwise/reduction不再放在examples，原样移入tests/fixtures/source_examples，旧测试和复现工具同步更新引用。历史配置也在该目录保留，没有删除回归证据。

## 验证方式

- 本地：四个文件及演示程序可在不导入TileLang/TileOps/torch时加载；配置与函数签名匹配；examples只有四类kernel及其所需配置；旧源文件摘要不变。
- 183：执行examples/python_api.py使用的正式profile_source_file入口，再生成JSON、HTML和CSV。禁止JIT compile，禁止TileOps导入，CUDA_VISIBLE_DEVICES为空，TileLang缓存关闭。
- 对比此前同配置的最新实验预测值，不使用CUPTI测量值作为模型输入，不新增GPU实测。

环境：TileLang v0.1.12源码环境，Python 3.12，正式TileSight提交48e4158459bee5df830ae4ab7dda541edaa3dc4d。远端本轮目录：/home/ang.gao/four-examples-20260911-uAod7w。

本地相关测试：60 passed、4个真实依赖测试默认跳过、6 subtests passed。183首次四项真实模型验证通过；核对旧记录后将GELU配置从FP16改为原测例的BF16，单独重测通过。最终四个示例的TIR摘要均与既有TileOps测例完全一致：

| Kernel | TIR SHA256 | 预测时间（µs） |
|---|---|---:|
| WS GEMM | 942ed47f4712589fdf8e26c50909482b8abf2755eec11750ffcbb86037bd6371 | 2671.755831 |
| WS GQA | b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474 | 502.698637 |
| Sum | ac1a78e6b3214495963e91f6a88cd4b129a546923132e70ed991a0478f672eac | 36.621410 |
| GELU（BF16） | f16846804d13d11fa1558a4c507a7246010ae7165c8aa3cc1732a0b2cad6a87b | 71.231390 |

四个示例均生成完整模型JSON、HTML和CSV。日志为远端validation.log及gelu-bf16.log；最终GELU产物位于results-bf16，其余位于results。本地归集在artifacts/four-public-examples-20260911。FP16初测保留为历史记录，不当作最终BF16测例。

重放真实模型测试：设置TILESIGHT_SOURCE_ROOT和TILESIGHT_TEST_EXAMPLE_MODELS=1，再运行：

```bash
CUDA_VISIBLE_DEVICES= TILELANG_DISABLE_CACHE=1 \
  python -m pytest -q -s tests/test_example_kernel_contracts.py -k test_example_public_entry
```

该验证不要求已安装TileOps；预计运行数分钟。预测值一致只证明示例迁移未改变本轮模型输出，不代表已经解决与CUPTI的剩余差异。
