"""Sign RG09 using the completed replay, resources, tests, and reporting evidence."""

import re

from record_gate import record
from rl_stage2.adapters.legacy import local_path, read_json
from summarize_final import RG09, SUMMARY, evidence

PY = "task_RL/.venv/Scripts/python.exe -B -u"
REPORT = "docs/project_report_RL2.md"


def main():
    report = read_json(local_path(SUMMARY))
    history, legacy, cuda = (evidence(f"RG09/{name}") for name in ("history", "legacy", "cuda"))
    a5, structural = report["a5"], report["structural"]
    batched = a5["sample_replay"]["splits"]
    reruns = sum(row["certified"] for results in structural["replay_final"].values()
                 for runs in results.values() for row in runs)
    if (len(history["stages"]) != 9 or not history["tracked_changes_within_task_rl"] or not legacy["matches_r00"]
            or a5["certified"] != 10440 or sum(x["matched_episodes"] for x in batched.values()) != 640
            or a5["singleton_primary_sensitivity"]["episodes"] != 3840 or reruns != 1208
            or len(cuda["a5_recovery"]) != 5 or not all(row["bitwise"] for row in cuda["a5_recovery"])
            or len(cuda["mixed"]["windows"]) != 3):
        raise ValueError("R09 evidence is incomplete")
    tests_path = f"{RG09}/tests.log"
    tests = local_path(tests_path).read_text(encoding="utf-8-sig")
    if not re.search(r"\b18 passed\b", tests) or not tests.rstrip().endswith("with exit 0"):
        raise ValueError("R09 requires a complete test run in the isolated environment")
    start = re.search(r"^Started (\S+)", tests, re.MULTILINE)[1]
    end = re.search(r"^Finished (\S+)", tests, re.MULTILINE)[1]
    doc = local_path(REPORT)
    for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
        if not (doc.parent / target).is_file():
            raise ValueError(f"Final report has a missing evidence link: {target}")

    checks = []
    for case, command, actual in (
            ("legacy", "audit_final_legacy.py --restore-legacy-checkout", "Both byte trees match R00"),
            ("replay-a5", "replay_final.py a5", "640 batched queries, costs and proofs matched"),
            ("replay-a5-singleton", "replay_final.py a5-singleton", "3840 independently certified rows"),
            ("replay-structural", "replay_final.py structural", "1208 final structural episodes matched"),
            ("cuda", "profile_final_cuda.py", "Five identical next-update restores and three mixed CUDA windows"),
            ("history", "summarize_final.py", "Nine accepted stages in order, all final exports present")):
        path = f"{RG09}/{case}.json"
        details = read_json(local_path(path))
        check = {"id": case, "command": f"{PY} task_RL/tools/{command}", "exit_code": 0,
                 "actual": actual, "log_path": path}
        for clock in ("started_utc", "finished_utc"):
            if clock in details:
                check[clock] = details[clock]
        checks.append(check)
    checks.append({"id": "tests", "command": f"{PY} -m pytest -c task_RL/pyproject.toml -p no:cacheprovider task_RL/tests",
                   "exit_code": 0, "actual": "18 passed", "log_path": tests_path,
                   "started_utc": start, "finished_utc": end})
    record("RG09", scope="RL-only final evidence, resource isolation, reproduction and reporting",
           checks=checks, inputs=("docs/gates/RG08.json",),
           outputs=(REPORT, "docs/progress.md", "docs/gpu_profile.md", SUMMARY, *report["deliverables"].values()),
           research_outcome=a5["outcome"], subgates=report["optional"], next_action="RL2 plan complete")


if __name__ == "__main__":
    main()
