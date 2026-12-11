"""Turns Agents SDK run events into our compact trace events."""
from __future__ import annotations

import json
import uuid
from typing import Any

from agents import RunHooks

from core.budget import MAX_TOOLS_MESSAGE
from core.context import RunContext

from .events import EventKind, Hop, TraceEvent, now


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            (p.get("text") or p.get("output") or "") if isinstance(p, dict) else getattr(p, "text", "") for p in content
        )
    return "" if content is None else str(content)


def _as_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump()
    return {"type": type(item).__name__}


def last_input(items: list[Any]) -> dict[str, str]:
    """The newest thing the model was shown: a user message or a tool result."""
    it = _as_dict(items[-1])
    if "role" in it:
        return {"role": it["role"], "content": _text_of(it.get("content"))}
    if it.get("type") == "function_call_output":
        return {"role": "tool", "content": _text_of(it.get("output"))}
    return {"role": str(it.get("type")), "content": json.dumps(it, default=str)}


def parse_output(output: list[Any]) -> tuple[str, list[dict[str, Any]]]:
    text, calls = "", []
    for item in output:
        d = _as_dict(item)
        if d.get("type") == "message":
            text += _text_of(d.get("content"))
        elif d.get("type") == "function_call":
            raw = d.get("arguments") or ""
            try:
                args: Any = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                args = raw
            calls.append({"name": d.get("name"), "args": args})
    return text, calls


class TraceHooks(RunHooks):
    """One instance per run. Logs every model call and every tool call."""

    def __init__(self, ctx: RunContext, agent_name: str, model_key: str, model_id: str) -> None:
        self.ctx, self.agent, self.model_key, self.model_id = ctx, agent_name, model_key, model_id
        self._llm: tuple[float, dict[str, str], str | None] | None = None
        self._tools: dict[str, tuple[float, Any]] = {}
        self._first_call = True
        self.agent_tools: dict[str, str] = {}  # tool name -> agent it calls (agent-as-tool)

    def _emit(self, kind: EventKind, t0: float, src: str, dst: str, payload: dict[str, Any], error: str | None = None) -> None:
        self.ctx.tracer.emit(TraceEvent(
            run_id=self.ctx.run_id, kind=kind, span_id=uuid.uuid4().hex[:12], parent_span_id=None,
            ts_start=t0, ts_end=now(), src=src, dst=dst, payload=payload, error=error))

    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        self._llm = (now(), last_input(input_items), system_prompt if self._first_call else None)
        self._first_call = False

    async def on_llm_end(self, context, agent, response) -> None:
        t0, inp, system_prompt = self._llm or (now(), {}, None)
        self._llm = None
        text, calls = parse_output(response.output)
        payload: dict[str, Any] = {"model": self.model_id, "input": inp, "output": text}
        if system_prompt is not None:
            payload["system_prompt"] = system_prompt  # what the model really received, logged once per run
        if calls:
            payload["tool_calls"] = calls
        self._emit(EventKind.LLM_CALL, t0, self.agent, self.model_key, payload)

    async def on_tool_start(self, context, agent, tool) -> None:
        callee = self.agent_tools.get(tool.name)
        if callee:  # a message to another agent, not a tool: log it as a leakage hop
            raw = getattr(context, "tool_arguments", "") or ""
            try:
                sent = json.loads(raw).get("input", raw) if raw.strip() else ""
            except (json.JSONDecodeError, AttributeError):
                sent = raw
            self._tools[getattr(context, "tool_call_id", tool.name)] = (now(), {"input": str(sent)})
            return
        raw = getattr(context, "tool_arguments", "") or ""
        try:
            args: Any = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            args = raw
        self._tools[getattr(context, "tool_call_id", tool.name)] = (now(), args)

    async def on_tool_end(self, context, agent, tool, result) -> None:
        callee = self.agent_tools.get(tool.name)
        t0, args = self._tools.pop(getattr(context, "tool_call_id", tool.name), (now(), None))
        text = _text_of(result) if not isinstance(result, str) else result
        if callee and text != MAX_TOOLS_MESSAGE:  # a real message to another agent (and its answer), a leakage hop
            self._emit_message(t0, self.agent, callee, Hop.REQUEST, (args or {}).get("input", ""))
            self._emit_message(now(), callee, self.agent, Hop.RESPONSE, text)
            return
        self._emit(EventKind.TOOL_CALL, t0, self.agent, tool.name,
                   {"tool": tool.name, "args": args, "result": _text_of(result) if not isinstance(result, str) else result})

    def _emit_message(self, t: float, src: str, dst: str, hop: Hop, text: str) -> None:
        self.ctx.tracer.emit(TraceEvent(
            run_id=self.ctx.run_id, kind=EventKind.AGENT_MESSAGE, span_id=uuid.uuid4().hex[:12], parent_span_id=None,
            ts_start=t, ts_end=t, src=src, dst=dst, hop=hop, payload={"text": text}))

    def recovery(self, action: str, **detail: Any) -> None:
        """Log something the model guard did (a retry, a repaired tool call...) next to the model calls of this agent."""
        self._emit(EventKind.RECOVERY, now(), self.agent, self.model_key, {"action": action, **detail})

    def fail_inflight(self, exc: BaseException) -> bool:
        """If a model call of this agent was in flight, attach the error to it and say so."""
        if self._llm is None:
            return False
        self.fail(exc)
        return True

    def fail(self, exc: BaseException) -> None:
        """Record a crash: attach it to the model call that was in flight, else log a bare ERROR event."""
        err = f"{type(exc).__name__}: {exc}"
        if self._llm is not None:
            t0, inp, _ = self._llm
            self._llm = None
            self._emit(EventKind.LLM_CALL, t0, self.agent, self.model_key,
                       {"model": self.model_id, "input": inp}, error=err)
        else:
            self._emit(EventKind.ERROR, now(), self.agent, "", {}, error=err)
