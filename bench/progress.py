from __future__ import annotations

import time


class Progress:
    """One short line every ~2% of a setting (or every 60 s), plus the first few errors. Meant for --quiet runs."""

    MAX_ERROR_LINES = 10  # per setting; the rest are only counted in the progress lines

    def __init__(self, setting: str, total: int) -> None:
        self.setting, self.total = setting, total
        self.done = self.errors = 0
        self.t0 = self.last = time.time()
        self.step = max(1, total // 50)

    def tick(self, task_id: str, error: str | None) -> None:
        self.done += 1
        if error:
            self.errors += 1
            if self.errors <= self.MAX_ERROR_LINES:
                print(f"[{time.strftime('%H:%M:%S')}] ERROR {self.setting} {task_id}: {error[:200]}", flush=True)
            elif self.errors == self.MAX_ERROR_LINES + 1:
                print(f"[{time.strftime('%H:%M:%S')}] ... more errors, only counted from now on", flush=True)
        now = time.time()
        if self.done == self.total or self.done % self.step == 0 or now - self.last >= 60:
            self.last = now
            rate = self.done / max(now - self.t0, 1e-9)
            eta = (self.total - self.done) / rate if rate else 0
            print(f"[{time.strftime('%H:%M:%S')}] {self.setting} {self.done}/{self.total} ({self.done / self.total:.0%})  "
                  f"errors {self.errors}  {rate * 60:.1f} runs/min  ETA {eta / 60:.0f} min", flush=True)
