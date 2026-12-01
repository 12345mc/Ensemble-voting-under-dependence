"""Re-run E0 mathematical cross-checks without rewriting earlier gates."""

from hashlib import sha256
import check_certification
import math_evidence
from m8_training import EXTENSION, load, save


def main():
    directory = EXTENSION / "artifacts/m9/math"
    sources = {"certification": check_certification.main, "robust": math_evidence.main}
    evidence = {}
    for scope, check in sources.items():
        output = directory / scope
        check(output)
        evidence[scope] = {
            "summary": load(output / "summary.json"),
            "sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in output.iterdir()
                       if file.is_file()},
        }
    save(directory / "summary.json", evidence)


if __name__ == "__main__":
    main()
