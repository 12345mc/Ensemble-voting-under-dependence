"""Append short run records to EXPERIMENT_LOG.md and results/run_history.jsonl."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_MD = ROOT / "EXPERIMENT_LOG.md"
HISTORY = ROOT / "results" / "run_history.jsonl"


def _now():
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def record_run(stage: str, command: str, summary: dict, note: str = ""):
    """Call at the end of each pipeline stage/main."""
    ROOT.joinpath("results").mkdir(parents=True, exist_ok=True)
    entry = {
        "time": _now(),
        "stage": stage,
        "command": command,
        "note": note,
        "summary": summary,
    }
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Append a compact block to the markdown log
    lines = [
        "",
        f"### 自动运行记录 · {entry['time']} · `{stage}`",
        "",
        f"- 命令: `{command}`",
    ]
    if note:
        lines.append(f"- 备注: {note}")
    # keep summary short
    brief = json.dumps(summary, ensure_ascii=False)
    if len(brief) > 800:
        brief = brief[:800] + "…"
    lines.append(f"- 摘要: `{brief}`")
    lines.append("")
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
