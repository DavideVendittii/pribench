"""Layout of one execution on disk:

results/<timestamp>_<model>_<tools>/
    meta.json            what was run and the summary of each setting
    E1.json E2.json E3.json   summary + light entry per run (what the viewer loads)
    runs/E1_000.jsonl ...  full detail of the runs, one JSON per line, `runs_per_file` runs per file;
                         each index entry has a `ref` {f: file, o: byte offset, n: length} so the viewer
                         can fetch just that run
    vllm.log             server output, for self-hosted models
results/executions.json  list of all executions' meta (for the viewer's dropdown)
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any


def atomic_write(path: Path, text: str) -> None:
    """Write to a temp file and rename it: a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class RunStore:
    def __init__(self, root: Path, model: str, tools: str, runs_per_file: int = 1000) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.runs_per_file = root, runs_per_file
        self._shards: dict[str, dict[str, Any]] = {}  # setting -> {n: runs written, f: open file, off: bytes written}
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
        atomic_write(self.dir / "meta.json", json.dumps(self.meta, indent=1, ensure_ascii=False))
        write_executions(self.root)

    def write_run(self, setting: str, detail: dict[str, Any]) -> dict[str, Any]:
        """Appends one run (a line of JSON) to the current shard file of its setting; returns where it went."""
        sh = self._shards.setdefault(setting, {"n": 0, "f": None, "off": 0})
        if sh["f"] is None:
            sh["name"] = f"{setting}_{sh['n'] // self.runs_per_file:03d}.jsonl"
            sh["f"], sh["off"] = open(self.dir / "runs" / sh["name"], "ab"), 0
        data = json.dumps(detail, ensure_ascii=False, default=str, separators=(",", ":")).encode("utf-8")
        ref = {"f": sh["name"], "o": sh["off"], "n": len(data)}
        sh["f"].write(data + b"\n")
        sh["f"].flush()
        sh["off"] += len(data) + 1
        sh["n"] += 1
        if sh["n"] % self.runs_per_file == 0:  # shard full: next run opens a new file
            sh["f"].close()
            sh["f"] = None
        return ref

    def write_index(self, setting: str, index: dict[str, Any]) -> None:
        atomic_write(self.dir / f"{setting}.json", json.dumps(index, ensure_ascii=False, default=str))

    def finish(self, status: str) -> None:
        for sh in self._shards.values():
            if sh["f"] is not None:
                sh["f"].close()
                sh["f"] = None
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
    atomic_write(root / "executions.json", json.dumps({"executions": metas}, ensure_ascii=False))
