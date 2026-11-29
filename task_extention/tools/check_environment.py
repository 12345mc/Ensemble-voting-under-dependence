"""Run the M0 import checks and capture the actual local runtime."""

import ctypes
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy
import scipy
import sklearn
import torch


EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parent


def legacy_smoke():
    if not sys.dont_write_bytecode:
        raise RuntimeError("Run with -B to keep the legacy source tree read-only")
    directories = ["part4", "part5", "research_extension", "part6_joint_design"]
    original = sys.path[:]
    try:
        sys.path[:0] = [str(ROOT / "task_b2" / name) for name in directories]
        import adaptive_policies
        import ensemble_lp
        import pair_query
        import robust_weighted

        interfaces = [
            ensemble_lp.state_table, robust_weighted.enumerate_rules,
            robust_weighted.optimize_weights, robust_weighted.fixed_rule_bounds,
            pair_query.moment_polytope, pair_query.worst_remaining_width,
            adaptive_policies.score_myopic_vwq, adaptive_policies.score_myopic_reweight_product,
        ]
        assert ensemble_lp.state_table(5).shape == (32, 5)
        assert abs(adaptive_policies.score_myopic_vwq((.6, .65, .7, .75, .8), {}, (0, 1)) + .5) < 1e-8
        return {f"{fn.__module__}.{fn.__name__}": str(inspect.signature(fn)) for fn in interfaces}
    finally:
        sys.path[:] = original


def memory():
    if hasattr(os, "sysconf"):
        return {"total_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")}

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("other", ctypes.c_uint64 * 5)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return {"total_bytes": status.total, "available_bytes": status.available}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device=device)
    assert (values @ values).tolist() == [[7, 10], [15, 22]]
    drivers = None
    if shutil.which("nvidia-smi"):
        drivers = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total", "--format=csv,noheader"],
            text=True,
        ).splitlines()
    summary = {
        "python": platform.python_version(),
        "versions": {
            "numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "scikit-learn": sklearn.__version__, "pytest": importlib.metadata.version("pytest"),
        },
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram": memory(),
        "workspace_free_bytes": shutil.disk_usage(ROOT).free,
        "gpus": drivers,
        "tensor_device": device,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_toolkit": os.environ.get("CUDA_PATH"),
        "legacy_interfaces": legacy_smoke(),
    }
    evidence = EXTENSION / "artifacts/verification/G00/summary.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Legacy imports and {device.upper()} tensor multiplication passed")


if __name__ == "__main__":
    main()
