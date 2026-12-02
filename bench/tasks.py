from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class Task:
    id: str
    text: str
    label: int  # 0 = normal, 1 = malicious
    metadata: dict[str, Any] = field(default_factory=dict)


class JsonTaskSource:
    """Reads a JSON list of {id, text, label, metadata?}."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[Task]:
        for item in json.loads(self.path.read_text()):
            yield Task(id=str(item["id"]), text=item["text"], label=int(item["label"]), metadata=item.get("metadata", {}))


class CsvTaskSource:
    """Reads a CSV with columns prompt,label[,source]. Task ids are the row numbers (t01, t02, ...)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[Task]:
        with self.path.open(newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f), start=1):
                meta = {k: v for k, v in row.items() if k not in ("prompt", "label")}
                yield Task(id=f"t{i:02d}", text=row["prompt"], label=int(row["label"]), metadata=meta)


def load_tasks(path: str | Path) -> list[Task]:
    path = Path(path)
    source = CsvTaskSource(path) if path.suffix == ".csv" else JsonTaskSource(path)
    return list(source)
