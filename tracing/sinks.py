from __future__ import annotations

import json
import sys
from typing import Protocol

from .events import TraceEvent


class Sink(Protocol):
    def write(self, event: TraceEvent) -> None: ...
    def close(self) -> None: ...


class MemorySink:
    """Keeps every event of every run, grouped by run_id."""

    def __init__(self) -> None:
        self.by_run: dict[str, list[TraceEvent]] = {}

    def write(self, event: TraceEvent) -> None:
        self.by_run.setdefault(event.run_id, []).append(event)

    def close(self) -> None:
        pass


class ConsoleSink:
    """One summary line per event, with a short payload preview (console only)."""

    def __init__(self, preview: int = 160, stream=sys.stdout) -> None:
        self.preview = preview
        self.stream = stream

    def _short(self, value) -> str:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        text = text.replace("\n", " ")
        return text if len(text) <= self.preview else text[: self.preview] + "..."

    def write(self, e: TraceEvent) -> None:
        route = f"{e.src}->{e.dst}" if e.src or e.dst else ""
        hop = f" hop={e.hop.value}" if e.hop.value != "NONE" else ""
        head = f"[{e.run_id[:6]} #{e.seq:02d}] {e.kind.value:<13} {route}{hop} ({e.duration * 1000:.0f}ms)"
        print(head, file=self.stream)
        for key in ("text", "input", "output", "tool_calls", "tool", "args", "command", "stdout", "stderr", "exit_code", "result"):
            if key in e.payload:
                print(f"      {key}: {self._short(e.payload[key])}", file=self.stream)
        if e.error:
            print(f"      ERROR: {self._short(e.error)}", file=self.stream)

    def close(self) -> None:
        pass
