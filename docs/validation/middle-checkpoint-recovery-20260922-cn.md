# 中间快照与后段编译失败分离：验证记录

基线 `19d4437`，分支 `fix/middle-ir-main-0921-20260922`。主 session 实施；
没有合入已取消 session 的高层入口，未 commit/push。

## 边界

唯一 pre-LowerTileOp 快照已取得、后续编译发生普通异常时保留中间候选；
仍执行原单 launch 校验、规范化及正式求解。早失败、捕获完整性失败及
必要语义/同步/Work 错误不转为成功。

部分捕获是 kernel-ir-capture/v3，不存在的 host/device 为 None；证据包含
source、middle、normalized、lowering_failure。执行选择使用限定 v2，
必须 not_applied，runtime 关联拒绝。完整捕获和选择的原版本不变。
错误记录含异常类型、消息、pass、中间摘要，并进入 Prepared/report payload。
模型成功不代表 kernel 能编译或运行；未实现超时回收。

## 验证

183隔离目录：`/home/ang.gao/middle-main-20260922-RX6Blh`。
Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`。
环境：CUDA_VISIBLE_DEVICES为空、V2P_NUM_SMS=132、PYTHONDONTWRITEBYTECODE=1、
PYTHONPATH=src:.:runtime/src。TileSight源码为
`/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`。
使用原TileLang 0.1.12开发库，未部署origin实验补丁，无GPU/codegen/nvcc。

- 首轮17 passed、1 failed，8.72秒，checkpoint-recovery-first.xml。
  TVM FFI将CaptureError变成RuntimeError且无cause；已用本次capture的
  ContextVar保留原类型错误，不解析错误文本，内部吞错仍拒绝并恢复上下文。
- 扩展轮131 passed、1 failed，17.74秒，checkpoint-recovery-final.xml。
  旧测试要求所有后段失败退出；改为验证只使用捕获的middle PrimFunc建树，
  不能退回原高级TIR，保留原测试而非删除。
- 最终 **132 passed、0 skipped、0 failed，18.23秒**，
  checkpoint-recovery-final2.xml。覆盖capture、device选择、copy机制假设/
  完成协议、managed copy、manifest及部分证据编解码。
- 本地此前78 passed、42 skipped，6.46秒；依赖skip不当通过。各批重复不相加。

新增正例在真实CPU TileLang管线的LowerTileOp中受控注入异常，正式profile
完成且runtime被拒绝；这是故障边界验证，不是声称真实失败kernel已恢复。
反例覆盖错误记录篡改、伪造最终模块、中间多launch、FFI完整性异常及吞错。

## GEMM回归

examples/run.py gemm --mode model --output-dir representative-gemm 成功。
产物 representative-gemm/gemm/model/model.json：complete，capture v2，
device adopted，kernel body **3302.427094456787微秒**，与冻结版文档的
同配置GEMM example完全一致。不要与不同配置的2356.0859微秒固定代表混用。
运行时已有模型修复，随后末次修改仅处理完整性异常重复抛出的cause关系，
不改变该正常路径。末版五个代码/测试文件本地与远端SHA256逐项一致。

尚未重跑全仓，不声明23项原失败集合新增成功。后续继续中间层同步、
访问版本、执行次数缺口；本记录不是独立审阅或全部工作通过声明。
