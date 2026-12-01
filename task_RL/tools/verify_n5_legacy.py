"""Confirm both legacy roots remain byte-identical to the accepted R00 resource audit."""

from audit_inputs import save, tree
from train_ablation import local_path, read_json
from rl_stage2.adapters.legacy import REPO


def main():
    expected = read_json(local_path("docs/source_manifest.json"))["old_roots"]
    actual = {name: tree(REPO / name) for name in expected}
    if actual != expected:
        raise ValueError("A legacy root differs from the R00 freeze")
    save("artifacts/verification/RG05/legacy-roots.json", {"matches_r00": True, "roots": actual})
    print("Both legacy resource roots match the R00 content hashes", flush=True)


if __name__ == "__main__":
    main()
