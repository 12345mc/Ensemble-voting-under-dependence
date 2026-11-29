# 本机 GPU 使用调查

本机为 Windows x64，Python 3.12.13。RTX 5070 的算力等级是 12.0，驱动为 621.01，WDDM 模式，显存 12,227 MiB。已安装 CUDA Toolkit 12.4 和 13.3，当前 `nvcc` 为 13.3.73。用已安装的 CUDA Runtime 和 cuBLAS 在设备 0 上执行了 FP32 矩阵乘法，返回 `[[19,22],[43,50]]`。当前扩展环境中的 PyTorch 是 `2.12.1+cpu`，`torch.version.cuda` 为 `None`，`torch.cuda.is_available()` 为 `False`。[GPU 架构表](https://developer.nvidia.com/cuda/gpus) · [Windows CUDA 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/) · [cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html)

## GPU 能加速的部分

`DoubleDQNTrainer` 会把 online/target 网络、输入张量、反向传播和 AdamW 更新放到指定设备。环境中的 Moment LP、HiGHS `highs-ds`、有理数证书校验和 `lookahead2` 仍由 CPU 执行。本机抽测一个验证任务的 `lookahead2` 耗时 924.4 秒，包含 5,062 个假想后继。独立的五模型 CPU 小测试中，128 条 Replay 的单线程 DQN 更新中位数约为 14.6 ms。这两个测试测量不同环节，GPU 对完整 episode 的加速比仍需要同条件实测。[SciPy 线性规划](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html) · [PyTorch CUDA 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html)

当前 G07 正式配置固定为 CPU。训练 checkpoint 的恢复会检查设备和 PyTorch 版本，CPU 训练恢复应沿用原环境。CUDA 对比使用隔离环境和独立运行，记录证书耗时、张量拷贝、更新耗时、峰值显存及完整 episode 耗时。首次 GPU 对照宜使用同样的 5 节点、10 动作、批次 128、同一组验证输入和预热次数。

## 核验与配置

从仓库根目录执行本机硬件探针。探针使用当前 `CUDA_PATH`，不需要 PyTorch CUDA wheel。

```powershell
& task_extention/.venv/Scripts/python.exe -B task_extention/tools/check_local_gpu.py
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv
```

项目锁定的 GPU wheel 是 PyTorch 官方的 `2.12.1+cu132`，适用于 CPython 3.12、Windows x64。此前直接下载发生截断，文件未通过官方 SHA-256 校验。已从官方索引读取完整校验值，并实测相同下载地址对 64 KiB 请求返回 `HTTP 206`。因此可以保留部分文件，重复同一条下载命令续传，再校验完整文件。以下步骤在单独环境执行。[PyTorch 官方 wheel 索引](https://download.pytorch.org/whl/cu132/torch/) · [CUDA 13.2 发布说明](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

```powershell
$WheelDir = 'task_extention/.cache/wheels'
New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null
$Wheel = Join-Path $WheelDir 'torch-2.12.1+cu132-cp312-cp312-win_amd64.whl'
$Url = 'https://download-r2.pytorch.org/whl/cu132/torch-2.12.1%2Bcu132-cp312-cp312-win_amd64.whl'
curl.exe --fail --location --continue-at - --output $Wheel $Url
if ($LASTEXITCODE -ne 0) { throw 'Download incomplete. Re-run the curl command to resume.' }
$Expected = '5c6c00824a460bfc970d81fc869924b2510cc42e8857c4e87156b8b282e1f5c3'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $Wheel).Hash -ne $Expected) { throw 'Wheel SHA-256 mismatch' }

& task_extention/.venv/Scripts/python.exe -m venv task_extention/.cache/venv-cuda
$GpuPy = 'task_extention/.cache/venv-cuda/Scripts/python.exe'
& $GpuPy -m pip install $Wheel -r task_extention/requirements.lock
& $GpuPy -m pip install --no-deps -e ./task_extention
& $GpuPy -m pip check
```

验收应执行实际 CUDA 运算和反向传播。用 `torch.cuda.synchronize()` 等 GPU 完成后再读取耗时和结果。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
@'
import torch
assert torch.version.cuda == "13.2" and torch.cuda.is_available()
x = torch.tensor([[1., 2.], [3., 4.]], device="cuda", requires_grad=True)
y = x @ x
y.sum().backward()
torch.cuda.synchronize()
assert y.tolist() == [[7., 10.], [15., 22.]]
assert torch.isfinite(x.grad).all().item()
print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
'@ | & $GpuPy -B -
if ($LASTEXITCODE -ne 0) { throw 'CUDA tensor smoke failed' }
& $GpuPy -B -m rl_query.cli train --config task_extention/configs/r3.json --seed 11 --device cuda --interactions 1200 --validation-every 1000
```

本次完成的是原生 CUDA 和下载路径核验，未将 CUDA wheel 装入任何工作区环境。
