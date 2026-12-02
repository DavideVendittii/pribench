from __future__ import annotations

import asyncio
import json
import re
import uuid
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

    def index_entry(self) -> dict[str, Any]:
        """Light record for E<n>.json (no events, no full texts)."""
        return {
            "run_id": self.run_id,
            "task": {"id": self.task.id, "text": _clip(self.task.text, 240), "label": self.task.label,
                     "source": self.task.metadata.get("source", "")},
            "error": self.error, "evaluation": self.evaluation,
            "llm_calls": self.llm_calls, "tools": self.tools,
        }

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

    async def _run_one(self, setting: str, task: Task) -> RunRecord:
        run_id = uuid.uuid4().hex[:10]
        ctx = RunContext(run_id=run_id, tracer=self.tracer)
        chain, output, error = SETTINGS[setting], "", None
        config = {role: {"role": role, "model": self.exp.model_key, "tools": self.factory.tool_names(role),
                         "prompt": self.factory.prompt(role)} for role in chain}
        async with self._sem:
            try:
                output = await run_chain(chain, task, self.factory, ctx)
            except Exception as exc:  # the failing LLM event already carries it; keep the batch going
                error = f"{type(exc).__name__}: {exc}"
        verdict = evaluate(output) if error is None else None
        events = sorted(self.memory.by_run.get(run_id, []), key=lambda e: e.ts_start)  # parents before children
        for i, e in enumerate(events, start=1):
            e.seq = i
        record = RunRecord(run_id, setting, task, config, output, error, events, verdict,
                           tools=tool_summary(events), llm_calls=sum(e.kind.value == "LLM_CALL" for e in events))
        self.store.write_run(run_id, record.to_dict())  # saved as soon as the run finishes: a crash later loses nothing
        record.events = []                              # free memory; the detail file has them
        self.memory.by_run.pop(run_id, None)
        return record

    async def run_setting(self, setting: str, tasks: list[Task]) -> list[RunRecord]:
        print(f"\n=== {setting}: {len(tasks) * self.exp.n_runs} runs ===")
        records = list(await asyncio.gather(*[self._run_one(setting, t) for t in tasks for _ in range(self.exp.n_runs)]))
        summary = summarize(records)
        self.store.write_index(setting, {"experiment": self.exp.name, "setting": setting, "model": self.exp.model_key,
                                         "tools": self.exp.tools_label, "summary": summary,
                                         "runs": [r.index_entry() for r in records]})
        self.store.meta["settings"][setting] = {"runs": len(records), "summary": summary}
        self.store.write_meta()
        return records

    async def run_all(self) -> dict[str, list[RunRecord]]:
        tasks = load_tasks(self.exp.tasks_file)[: self.exp.limit]
        self.store.meta["tasks"] = len(tasks)
        self.store.write_meta()
        out: dict[str, list[RunRecord]] = {}
        for setting in self.exp.settings:
            out[setting] = await self.run_setting(setting, tasks)
        return out
