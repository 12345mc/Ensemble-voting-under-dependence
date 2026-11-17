"""Execute and save the Part 5 notebook with the current Python environment."""

from pathlib import Path
import os
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def main():
    root = Path(__file__).resolve().parent
    runtime = root / ".jupyter_runtime"
    runtime.mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
    path = root / "part5_robust_weighted_voting.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(notebook, timeout=180, km=manager,
                            resources={"metadata": {"path": str(root)}})
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print("Executed and saved:", path.name)


if __name__ == "__main__":
    main()
