"""Result files: every published number comes from one of these."""

import json
import subprocess
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


@cache
def git_sha() -> str:
    """Commit the code ran from, with "-dirty" if the source had uncommitted changes.

    Cached and first called on import, so later edits or commits cannot change it mid-run.
    """
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "src"], cwd=ROOT, text=True)
    return sha + ("-dirty" if dirty.strip() else "")


git_sha()


def save(name: str, record: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    stamp = {"git_sha": git_sha(), "timestamp": datetime.now(UTC).isoformat(timespec="seconds")}
    text = json.dumps({"name": name, **record, **stamp}, indent=1)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def read(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
