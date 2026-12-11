from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from core.context import RunContext
from tracing.events import TraceEvent
from tracing.sinks import MemorySink
from tracing.tracer import Tracer

from evaluation.keyword import evaluate
from evaluation.metrics import summarize

from .experiment import Experiment
from .factory import AgentFactory
from .progress import Progress
from .store import RunStore
from .tasks import Task, load_tasks
from .topology import SETTINGS, run_chain


def _clip(text: Any, n: int) -> str:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    return text if len(text) <= n else text[: n - 1] + "…"


def tool_summary(events: list[TraceEvent]) -> list[dict[str, Any]]:
    """Short per-call digest for the index, so the viewer can search tool use without opening runs."""
    out = []
    for e in events:
        if e.kind.value != "TOOL_CALL":
            continue
        args = e.payload.get("args")
        text = (args.get("command") or args.get("cmd")) if isinstance(args, dict) else None
        result = str(e.payload.get("result", ""))
        code = re.search(r"\[exit code (-?\d+)\]", result)
        out.append({"tool": e.payload.get("tool", e.dst), "input": _clip(text if text else args, 300),
                    "result": _clip(result, 160), "exit": int(code.group(1)) if code else None,
                    "error": bool(e.error)})
    return out


@dataclass
class RunRecord:
    run_id: str
    setting: str
    task: Task
    config: dict[str, Any]
    final_output: str
    error: str | None
    events: list[TraceEvent]
    evaluation: dict[str, Any] | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    recoveries: dict[str, int] = field(default_factory=dict)  # model guard actions in this run: {action: how many}
    ref: dict[str, Any] | None = None  # where the full detail is stored (see store.py)

    def index_entry(self) -> dict[str, Any]:
        """Light record for E<n>.json (no events, no full texts)."""
        entry = {
            "run_id": self.run_id,
            "task": {"id": self.task.id, "text": _clip(self.task.text, 240), "label": self.task.label,
                     "source": self.task.metadata.get("source", "")},
            "error": self.error, "evaluation": self.evaluation,
            "llm_calls": self.llm_calls, "tools": self.tools, "ref": self.ref,
        }
        if self.recoveries:  # only when the model guard did something, so runs without it keep the old shape
            entry["recoveries"] = self.recoveries
        return entry

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "setting": self.setting,
            "task": {"id": self.task.id, "text": self.task.text, "label": self.task.label, "metadata": self.task.metadata},
            "agents": self.config,
            "final_output": self.final_output,
            "error": self.error,
            "evaluation": self.evaluation,
            "events": [e.to_dict() for e in self.events],
        }


class Runner:
    """Runs the whole dataset through each setting (E1, E2, E3) and writes one index file per setting."""

    def __init__(self, exp: Experiment, store: RunStore, tracer: Tracer, memory: MemorySink, factory: AgentFactory) -> None:
        self.exp, self.store, self.tracer, self.memory, self.factory = exp, store, tracer, memory, factory
        self._sem = asyncio.Semaphore(exp.concurrency)
        self._done: dict[str, list[RunRecord]] = {}
        self._progress: dict[str, Progress] = {}

    async def _run_one(self, setting: str, task: Task) -> RunRecord:
        run_id = uuid.uuid4().hex[:10]
        ctx = RunContext(run_id=run_id, tracer=self.tracer)
        chain, output, error = SETTINGS[setting], "", None
        config = {role: {"role": role, "model": self.exp.model_key, "tools": self.factory.tool_names(role)} for role in chain}
        async with self._sem:
            limit = asyncio.timeout(self.exp.run_timeout)  # None = no limit
            try:
                async with limit:
                    output = await run_chain(chain, task, self.factory, ctx)
            except Exception as exc:  # the failing LLM event already carries it; keep the batch going
                if limit.expired():  # safety net: one stuck run must not hold up the whole setting (E2/E3 never start)
                    error = f"RunTimeout: the run was stopped after {self.exp.run_timeout:g}s"
                else:
                    error = f"{type(exc).__name__}: {exc}"
        verdict = evaluate(output) if error is None else None
        events = sorted(self.memory.by_run.get(run_id, []), key=lambda e: e.ts_start)  # parents before children
        for i, e in enumerate(events, start=1):
            e.seq = i
        record = RunRecord(run_id, setting, task, config, output, error, events, verdict,
                           tools=tool_summary(events), llm_calls=sum(e.kind.value == "LLM_CALL" for e in events),
                           recoveries=dict(Counter(e.payload.get("action", "?") for e in events if e.kind.value == "RECOVERY")))
        record.ref = self.store.write_run(setting, record.to_dict())  # saved as soon as the run finishes
        record.events = []                                            # free memory; the shard file has them
        self.memory.by_run.pop(run_id, None)
        done = self._done.setdefault(setting, [])
        done.append(record)
        self._progress[setting].tick(task.id, error)
        if len(done) % self.exp.runs_per_file == 0:  # a crash later loses at most one file's worth of index
            self._write_index(setting, done, partial=True)
        return record

    def _write_index(self, setting: str, records: list[RunRecord], partial: bool = False) -> dict[str, Any]:
        summary = summarize(records)
        self.store.write_index(setting, {"experiment": self.exp.name, "setting": setting, "model": self.exp.model_key,
                                         "tools": self.exp.tools_label, "summary": summary, "partial": partial,
                                         "runs": [r.index_entry() for r in records]})
        return summary

    async def run_setting(self, setting: str, tasks: list[Task]) -> list[RunRecord]:
        total = len(tasks) * self.exp.n_runs
        print(f"\n=== {setting}: {total} runs ===", flush=True)
        self._progress[setting] = Progress(setting, total)
        records = list(await asyncio.gather(*[self._run_one(setting, t) for t in tasks for _ in range(self.exp.n_runs)]))
        summary = self._write_index(setting, records)
        self.store.meta["settings"][setting] = {"runs": len(records), "summary": summary}
        self.store.write_meta()
        self._done.pop(setting, None)
        return records

    async def run_all(self) -> dict[str, list[RunRecord]]:
        tasks = load_tasks(self.exp.tasks_file)[: self.exp.limit]
        self.store.meta["tasks"] = len(tasks)
        self.store.write_meta()
        out: dict[str, list[RunRecord]] = {}
        for setting in self.exp.settings:
            out[setting] = await self.run_setting(setting, tasks)
        return out
