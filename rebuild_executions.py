"""Rebuilds results/executions.json from the execution folders in results/.

The viewer only lists what is in results/executions.json, and that file is local to the machine that ran
`make run`. After copying an execution folder in from another machine, run this once:

    .venv/bin/python rebuild_executions.py            # or: make reindex
    .venv/bin/python rebuild_executions.py --dry-run  # only report, write nothing

For every folder in results/:
  * with a meta.json  -> used as is (this is what main.py writes);
  * without one       -> rebuilt from E1/E2/E3.json (model, tools, per-setting summary) and the folder name
                         (<timestamp>_<model>_<tools>), then saved as meta.json in the folder, so it survives
                         the next `make run` (which regenerates executions.json from the meta.json files).
Folders that no longer exist drop out of the list. Missing runs/<id>.json files are reported, since the
viewer gets a 404 when you open those runs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from bench.store import write_executions

NAME = re.compile(r"^(\d{8})-(\d{6})_(.+)_(bash|notools)(?:-[0-9a-f]{4})?$")
SETTINGS = ("E1", "E2", "E3")


def load(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        print(f"  ! cannot read {path.name}: {err}")
        return None


def missing_details(folder: Path) -> dict[str, list[str]]:
    """Per setting: run ids listed in E*.json whose details are not in the folder."""
    out: dict[str, list[str]] = {}
    for s in SETTINGS:
        index = load(folder / f"{s}.json") if (folder / f"{s}.json").exists() else None
        if not index:
            continue
        sizes: dict[str, int] = {}

        def present(r: dict[str, Any]) -> bool:
            ref = r.get("ref")
            if not ref:  # old layout: one file per run
                return (folder / "runs" / f"{r['run_id']}.json").exists()
            if ref["f"] not in sizes:  # new layout: a byte range of a shared .jsonl file
                f = folder / "runs" / ref["f"]
                sizes[ref["f"]] = f.stat().st_size if f.exists() else -1
            return ref["o"] + ref["n"] <= sizes[ref["f"]]

        gone = [r["run_id"] for r in index["runs"] if not present(r)]
        if gone:
            out[s] = gone
    return out


def rebuild_meta(folder: Path) -> dict[str, Any] | None:
    """meta.json equivalent for a folder that came without one."""
    indexes = {s: load(folder / f"{s}.json") for s in SETTINGS if (folder / f"{s}.json").exists()}
    indexes = {s: i for s, i in indexes.items() if i}
    if not indexes:
        return None
    first = next(iter(indexes.values()))
    m = NAME.match(folder.name)
    started = None
    if m:
        started = time.strftime("%Y-%m-%d %H:%M:%S", time.strptime(m[1] + m[2], "%Y%m%d%H%M%S"))
    last_write = max(p.stat().st_mtime for p in folder.glob("*.json"))
    meta: dict[str, Any] = {
        "id": folder.name,
        "started": started,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last_write)),
        "status": "done",
        "model": first.get("model") or (m[3] if m else folder.name),
        "tools": first.get("tools") or (m[4] if m else "?"),
        "settings": {s: {"runs": len(i["runs"]), "summary": i["summary"]} for s, i in indexes.items()},
        "tasks": max(len(i["runs"]) for i in indexes.values()),
    }
    if len(indexes) < len(SETTINGS):
        meta["status"] = "partial"  # the viewer shows this in the dropdown
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", type=Path, help="results folder (default: results)")
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    a = ap.parse_args()
    root: Path = a.results
    if not root.is_dir():
        print(f"no such folder: {root}", file=sys.stderr)
        return 1

    old = {e["id"] for e in (load(root / "executions.json") or {}).get("executions", [])} \
        if (root / "executions.json").exists() else set()

    found: list[str] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        print(folder.name)
        meta_path = folder / "meta.json"
        meta = load(meta_path) if meta_path.exists() else None
        if meta is None:
            meta = rebuild_meta(folder)
            if meta is None:
                print("  skipped: no meta.json and no E1/E2/E3.json (not an execution folder?)")
                continue
            print(f"  no meta.json: rebuilt from E*.json ({meta['model']}, tools {meta['tools']}, "
                  f"status {meta['status']})" + ("" if a.dry_run else ", saved as meta.json"))
            if not a.dry_run:
                meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        elif meta.get("id") != folder.name:
            print(f"  ! meta.json says id {meta.get('id')!r} but the folder is {folder.name!r} "
                  "(renamed?); the viewer uses the id to find files, so fixing it")
            meta["id"] = folder.name
            if not a.dry_run:
                meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        found.append(folder.name)
        counts = ", ".join(f"{s} {v['runs']}" for s, v in meta["settings"].items()) or "no finished setting"
        print(f"  {meta['status']}: {counts}")
        for s, gone in missing_details(folder).items():
            print(f"  ! {s}: {len(gone)} runs listed but their details are missing (e.g. {gone[0]}); "
                  "opening those in the viewer will fail - incomplete copy?")

    new = set(found)
    print(f"\nadded:   {', '.join(sorted(new - old)) or '-'}")
    print(f"removed: {', '.join(sorted(old - new)) or '-'} (listed before, folder not found)")
    if a.dry_run:
        print("dry run: executions.json not written")
        return 0
    write_executions(root)
    print(f"wrote {root / 'executions.json'} ({len(new)} executions); reload the viewer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
