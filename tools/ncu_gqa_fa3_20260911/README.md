# 183：GQA 与官方 FA3 的 NCU 对照

这是一次独立测量，不修改 adapter、模型、系统 profiling 设置、锁频或重启计划。
实验目录已准备：`/home/ang.gao/gqa-fa3-ncu-183-20260911-rOsF14`。

在 183 的 ang.gao 交互终端运行（不要在最前面加 sudo）：

```bash
cd /home/ang.gao/gqa-fa3-ncu-183-20260911-rOsF14
/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python run_comparison.py
```

启动器会请求一次 sudo 密码。NCU 及它启动的 Python 测量进程以 root 运行；
结果整理以普通用户运行。测量进程会再次进行正确性检查和预热，GQA 可能重新编译，
这些均在 NCU 采集窗口之外。sudo 还用于把本轮生成的报告文件归还当前用户，
不递归修改其他目录的权限。不提供密码到脚本、命令行或聊天中。

## 固定条件

- GPU 0，UUID `GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274`；已有 SM 1500 / memory 3201 MHz 设置。
- 开始前检查此 GPU 没有 compute process；有任务或频率不符则停止，不改动其他任务。
- 输入 B1、Sq=Skv=8192、Hq16、Hkv4、D64、FP16、非 causal、scale 0.125、softcap 0。
- 两个 kernel 各 3 个独立进程，每轮预热 10 次、另一个输入地址采集 1 次，随机种子 20260910。
- 按 GQA1/FA3_1/GQA2/FA3_2/GQA3/FA3_3 顺序采集。
- NCU 2026.1.1，`clock-control=none`、`cache-control=none`、不使用 CUDA event。
- 目标 kernel 名称过滤分别为 main_kernel 和 FlashAttnFwdSm90；不报告框架初始化或辅助 kernel 的时间。
- 收集 Tensor active/elapsed、SM active、SM 平均频率、kernel duration、warp occupancy，以及 LaunchStats/Occupancy。

## 已完成的普通用户预检

GQA 与 FA3 均通过抽样正确性测试，结果在远端 `precheck/gqa.json`、`precheck/fa3.json`。
GQA 使用 101 同一冻结 TileOps 源码包；不使用 183 扫描目录中已经变化的源码。
FA3 使用 101 同一扩展二进制及 Python wrapper，本地中转后放入独立 fa3 目录。
未替换 183 的旧 FA3 安装。固定 revision 和 SHA256 见 prepared-files.json。
该 manifest 是复现实验的检查清单，不是对恶意修改的安全防护。

权限尚待用户交互验证，因此预检不代表已经成功采到 183 的 NCU 数据。

## 输出

每次启动创建新的 `results-日期-时间/`，不覆盖上次结果。
每一轮保存 `.ncu-rep`、`.csv`、`.json`（driver）、`.log`；GQA 另有 `.tir.txt`。
`summary.json` 记录命令、原始指标及单位、设备状态、软件身份、输入条件和结果状态。
发生错误即停止，保留已有文件与错误信息。

NCU 是实际采集器。复用的 GQA driver 中 timing_source 仍描述其旧 nsys 用法；
summary.json 明确声明本实验使用 NCU，不能将其误称为新的 Nsight Systems CUPTI Activity 测量。

这份目录和启动器仅用于本次 183 环境，不是跨机器通用安装工具。
