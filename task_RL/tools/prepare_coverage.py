"""Export the local R02 training capability and a cost-only validation index."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_inputs import save
from rl_stage2.adapters.legacy import digest, load_bank, local_path, read_json


def main():
    if read_json(local_path("docs/gates/RG01.json"))["status"] != "PASS":
        raise ValueError("R02 requires RG01=PASS")
    source = read_json(local_path("docs/source_manifest.json"))
    validation = load_bank("validation")
    rows = [{"id": task.task_id, "weight": str(probability)}
            for task, probability in zip(validation.tasks, validation.probabilities, strict=True)]
    summary = {"schema_version": 1, "old_roots": source["old_roots"],
               "legacy_source_sha256": source["legacy_source_sha256"],
               "architecture_sha256": digest(local_path("ARCHITECTURE.md")),
               "validation_index": {"dataset_id": validation.dataset_id, "tasks": rows}}
    save("configs/n5/frozen_resources.json", summary)
    print(f"Bound {len(rows)} validation IDs and weights; train and validation use separate workers", flush=True)


if __name__ == "__main__":
    main()
