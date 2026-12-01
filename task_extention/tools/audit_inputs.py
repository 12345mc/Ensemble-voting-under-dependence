"""Capture the M0 source inventory and the read-only B2 baseline."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parent
DOCS = EXTENSION / "docs"

SOURCES = {
    "task_extention/IMPLEMENTATION_PLAN.md": ("Local implementation plan", "§§0–4, M0–M4 gates and write boundary"),
    "task_extention/ARCHITECTURE.md": ("Local architecture", "§§3–9 and 11–14, engineering and benchmark contracts"),
    "task_extention/docs/RL_query_design_v1.md": ("Local V1 design", "§§4–7 and 9, mathematics, tasks and policy protocol"),
    "task_extention/docs/RL_query_research_progress.md": ("Local research record", "§§4.2 and 5.1.2, exact stopping formulas and R3 table"),
    "task_b2/part4/ensemble_lp.py": ("B2 source", "state_table"),
    "task_b2/part5/robust_weighted.py": ("B2 source", "enumerate_rules, optimize_weights, fixed_rule_bounds"),
    "task_b2/research_extension/pair_query.py": ("B2 source", "moment_polytope, worst_remaining_width"),
    "task_b2/part6_joint_design/adaptive_policies.py": ("B2 source", "score_myopic_vwq, score_myopic_reweight_product"),
    "task_b2/part5_validation/independent_verification.py": ("B2 source", "direct_bounds, independent validation"),
    "task_b2/part5/search_example.json": ("B2 fixture", "star counts"),
    "task_b2/part5/results/star_saddle_certificate.json": ("B2 fixture", "exact star saddle"),
    "task_b2/part6_joint_design/results/pipeline_exact_witnesses.json": ("B2 fixture", "triangle path verification"),
    "output/pdf/B2_Robust_Voting_and_Information_Acquisition.pdf": ("B2 local report", "star and robust weighting"),
    "submission/dist/report_09_taskB-project2.pdf": ("B2 course submission", "§4, robust rules and star; §5, queries"),
    "references/README.md": ("B2 bibliography", "related work and provenance"),
    "task_extention/docs/sources/report_09_taskB-project2_zh(1).pdf": (
        "User-provided Chinese report, part 1",
        "§4 (p. 5–6), robust weighting and star; §5 (p. 6–7), triangle and path",
    ),
    "task_extention/docs/sources/report_09_taskB-project2_zh(2).pdf": (
        "User-provided Chinese report, part 2",
        "§4.1–4.3 (p. 5–7), three-model stopping, Table 1 and Hidden Triple; Appendices A/B (p. 9–10)",
    ),
    "Ensemble-voting-under-dependence.zip": ("Optional original archive; local Git checkout is the source", ""),
}

REFERENCE_HASHES = {
    "task_extention/ARCHITECTURE.md": "713929ab180d77681410435a3d9af157fb54e02ae75f9e8f2d8833f1908ef39e",
    "task_extention/docs/RL_query_design_v1.md": "e64f9624dd5a2f1acf9170a86a0282cfb9d15351c21e7f719d8c2caf7b5654c2",
    "task_extention/docs/RL_query_research_progress.md": "9ea04bc46a4e6a7a0972994bc8443bd500737f4c55d76d8d0e490018078fab02",
    "task_extention/docs/sources/report_09_taskB-project2_zh(1).pdf": "de672db5cabc8db1c6229509b6470daac0d74e4256ede3869da5dbdfc6a9cbca",
    "task_extention/docs/sources/report_09_taskB-project2_zh(2).pdf": "1e072d1319bc928a4329e86072a3f0a1aaaca57e7764ac7e33679210536bd99f",
    "Ensemble-voting-under-dependence.zip": "526311c3fde0d879bfb731aad889fd2b8a284cd78a889f8477a37b71ff763590",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8")


def digest(path):
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def outside(extension_pathspec):
    paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", ".", extension_pathspec)
    return {path: digest(ROOT / path) for path in sorted(set(paths.rstrip("\0").split("\0")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-directory", type=Path)
    parser.add_argument("--sources-only", action="store_true")
    options = parser.parse_args()
    revision = git("rev-parse", "HEAD").strip()
    sources = []
    for path, (origin, usage) in SOURCES.items():
        actual = ROOT / path
        if options.report_directory is not None and origin.startswith("User-provided Chinese report"):
            actual = options.report_directory.resolve() / Path(path).name
        observed = digest(actual)
        expected = REFERENCE_HASHES.get(path)
        sources.append({
            "path": path, "origin": origin, "exists": observed is not None,
            "sha256": observed, "reference_sha256": expected,
            "matches_plan_reference": observed == expected if observed and expected else None,
            "usage": usage,
            **({"actual_path": str(actual)} if actual != ROOT / path else {}),
        })
    write_json(DOCS / "source_manifest.json", {"git_revision": revision, "sources": sources})
    if options.sources_only:
        return
    status = git("status", "--short", "--untracked-files=all")
    pathspec = ":(exclude)task_extention/**"
    write_json(DOCS / "b2_baseline.json", {
        "git_revision": revision,
        "scope": "All tracked and non-ignored workspace files outside task_extention",
        "git_status": status.splitlines(),
        "outside_status": git("status", "--short", "--untracked-files=all", "--", ".", pathspec).splitlines(),
        "files": outside(pathspec),
    })


if __name__ == "__main__":
    main()
