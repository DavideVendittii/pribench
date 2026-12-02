"""Layout of one execution on disk:

results/<timestamp>_<model>_<tools>/
    meta.json            what was run and the summary of each setting
    E1.json E2.json E3.json   summary + light entry per run (what the viewer loads)
    runs/<id>.json       full detail of each run (loaded only when the run is opened)
    vllm.log             server output, for self-hosted models
results/executions.json  list of all executions' meta (for the viewer's dropdown)
"""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Any


class RunStore:
    def __init__(self, root: Path, model: str, tools: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{model}_{tools}"
        while True:
            try:
                (root / name).mkdir()
                break
            except FileExistsError:  # two executions started in the same second
                name = f"{time.strftime('%Y%m%d-%H%M%S')}_{model}_{tools}-{secrets.token_hex(2)}"
        self.dir = root / name
        (self.dir / "runs").mkdir()
        self.meta: dict[str, Any] = {"id": name, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": None,
                                      "status": "running", "model": model, "tools": tools, "settings": {}}

    def write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, ensure_ascii=False))
        write_executions(self.root)

    def write_run(self, run_id: str, detail: dict[str, Any]) -> None:
        (self.dir / "runs" / f"{run_id}.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False, default=str))

    def write_index(self, setting: str, index: dict[str, Any]) -> None:
        (self.dir / f"{setting}.json").write_text(json.dumps(index, ensure_ascii=False, default=str))

    def finish(self, status: str) -> None:
        self.meta.update(status=status, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.write_meta()


def write_executions(root: Path) -> None:
    """Rebuilds results/executions.json from the meta.json files (newest first)."""
    metas = []
    for p in root.glob("*/meta.json"):
        try:
            metas.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    metas.sort(key=lambda m: m["id"], reverse=True)
    (root / "executions.json").write_text(json.dumps({"executions": metas}, ensure_ascii=False))
