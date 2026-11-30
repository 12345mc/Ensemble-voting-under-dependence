# RL2 阶段进展

## R00 资源冻结

2026-11-30，第二次审计于 20:56:02 至 20:56:40 UTC 执行。独立 Python 3.12.13 环境从现存 wheel 缓存安装，PyTorch 为 2.12.1+cu132。主任务库 1,536 个训练任务及 384 个验证任务均用原 ID 重建并验证，两个分割的完整矩等价类无交叉。四个预留库只核对文件哈希。五个原模型按完整 SHA-256 导入，分别完成合法动作检查。两轮旧目录内容树哈希相同，覆盖 57,306 个扩展文件和 232 个数学目录文件。

首次运行在旧目录哈希期间撤销。第二次使用六线程读取文件并按路径排序汇总。复核命令为 `task_RL/.venv/Scripts/python.exe -B -u task_RL/tools/audit_inputs.py --report <第三版 PDF 路径>`。原仓库 ZIP 与第三版 PDF 的附件哈希一致。另一个本地扩展 ZIP 与预设的 ZIP 字节有差异，来源锚点及差异已登记。原 G07 到 G09 的证据和状态沿用资源清单。

R00 通过后进入 R01，在共同训练样本上实测 CPU 与 CUDA 路径。[RG00](gates/RG00.json) · [资源清单](source_manifest.json) · [审计日志](../artifacts/verification/RG00/attempt-002.txt)
