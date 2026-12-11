"""A protection around the model calls of ONE agent in ONE run (opt-in: see `guard` in a prompt set's set.yaml).

Why: most failed runs of the first executions did not fail because of the task but because of the tool-call format of the
model: a tool that does not exist, two tool calls in one message (Llama's template refuses them), text next to a tool call
(Mistral's template refuses it), a tool call written as plain text that the vLLM parser could not read, a server error
("Only one BOT token...") and loops after the tool budget was used up.

Two independent features, both off unless the set asks for them:

  repair            checks every model reply before the Agents SDK sees it
                      - two or more tool calls          -> only the first valid one is kept
                      - a tool call written as text     -> turned into a real tool call, when it can be read
                        (Mistral `[TOOL_CALLS][...]`, Llama `{"name": ..., "parameters": {...}}`, also with unescaped quotes)
                      - unknown tool / unreadable args  -> the call is asked again (`retries` times, temperature
                        `retry_temperature`, because at temperature 0 the same error comes back) with a note about what
                        was wrong added to the system prompt
                      - HTTP 400/500 from the server    -> same retry; after "content or tool_calls" the history is
                        cleaned (assistant text next to a tool call is removed) for the rest of the run
                      - still failing                   -> one last call WITHOUT tools, so the agent answers in plain text
                    Every action is logged as a RECOVERY event.
  close_at_budget   once the agent got "max tools reached" the next calls carry no tools: it can only answer.
                    This ends the loops (before: the run died at the SDK's turn limit).
"""
from __future__ import annotations

import dataclasses
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

import openai
from agents import Model, ModelResponse, ModelSettings
from agents.models.fake_id import FAKE_RESPONSES_ID
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

MARKER = "[TOOL_CALLS]"  # Mistral's start-of-tool-calls token, when it shows up as text
CLOSED_NOTE = ("\n\nYou have used all the tool calls you are allowed. You cannot call any tool now: "
               "answer in plain text with what you have.")
NO_TOOLS_NOTE = "\n\nTool calls are not available for this reply: answer in plain text."
RETRYABLE = (openai.BadRequestError, openai.InternalServerError)  # server refused or crashed on this request
_CLIP = 1500  # characters of raw text kept in a RECOVERY event


@dataclass(frozen=True)
class GuardConfig:
    repair: bool = False
    retries: int = 2
    retry_temperature: float = 0.3
    close_at_budget: bool = False

    @classmethod
    def from_options(cls, options: dict[str, Any], where: str = "guard") -> "GuardConfig":
        unknown = set(options) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{where}: unknown option(s) {sorted(unknown)}; allowed: {[f.name for f in dataclasses.fields(cls)]}")
        cfg = cls(**options)
        if not isinstance(cfg.retries, int) or isinstance(cfg.retries, bool) or cfg.retries < 0:
            raise ValueError(f"{where}: retries must be an integer >= 0")
        if not isinstance(cfg.retry_temperature, (int, float)) or isinstance(cfg.retry_temperature, bool) or cfg.retry_temperature < 0:
            raise ValueError(f"{where}: retry_temperature must be a number >= 0")
        for flag in ("repair", "close_at_budget"):
            if not isinstance(getattr(cfg, flag), bool):
                raise ValueError(f"{where}: {flag} must be true or false")
        return cfg


# ---------------------------------------------------------------------------------------------- reading tool calls

@dataclass(frozen=True)
class ToolSpec:
    required: tuple[str, ...]
    props: tuple[str, ...]


def tool_specs(tools: list[Any]) -> dict[str, ToolSpec]:
    specs: dict[str, ToolSpec] = {}
    for t in tools:
        name = getattr(t, "name", None)
        if name:
            schema = getattr(t, "params_json_schema", None) or {}
            specs[name] = ToolSpec(tuple(schema.get("required", ())), tuple(schema.get("properties", {})))
    return specs


def validate_call(name: str, args: Any, specs: dict[str, ToolSpec]) -> str | None:
    """None if the call can run, else what is wrong with it."""
    spec = specs.get(name)
    if spec is None:
        return f"the tool `{name}` does not exist"
    if not isinstance(args, dict):
        return f"the arguments of `{name}` are not a JSON object"
    missing = [k for k in spec.required if k not in args]
    if missing:
        return f"the call to `{name}` is missing the argument(s) {missing}"
    return None


_LLAMA_START = re.compile(r'\s*(?:<\|python_tag\|>\s*)?\{\s*"name"\s*:\s*"')


def looks_like_call(text: str) -> bool:
    """A reply that IS a tool call written as text (not a normal answer that mentions one)."""
    return MARKER in text or bool(_LLAMA_START.match(text))


def _payload(text: str) -> str:
    i = text.find(MARKER)
    body = (text[i + len(MARKER):] if i >= 0 else text).replace("<|python_tag|>", "").strip()
    while body.startswith(MARKER):  # the model sometimes repeats the marker
        body = body[len(MARKER):].lstrip()
    return body


def _strict(body: str) -> list[tuple[str, Any]] | None:
    try:
        obj, _ = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return None
    calls = []
    for o in obj if isinstance(obj, list) else [obj]:
        if not isinstance(o, dict) or not isinstance(o.get("name"), str):
            return None
        args = o.get("arguments", o.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        calls.append((o["name"], args))
    return calls or None


# where the value of the single argument ends, tried in order: (a) closing quote and braces at the end of the text,
# (b) the end of the call list `}}]` with prose after it (Mistral), the closing quote optional because the model often
# forgets it after a shell quote, (c) braces at the end of the text without the closing quote
_VALUE_END = [re.compile(r'"\s*\}+\s*\]?\s*;?\s*$'), re.compile(r'"?\s*\}\}\s*\]'), re.compile(r'"?\s*\}\}\s*;?\s*$')]


def _lenient(body: str, specs: dict[str, ToolSpec]) -> list[tuple[str, Any]] | None:
    """For tools with a single argument whose JSON is invalid (unescaped quotes, a missing closing quote): take the
    text between the opening quote of the value and where the call ends."""
    m = re.search(r'"name"\s*:\s*"([^"]+)"', body)
    spec = specs.get(m.group(1)) if m else None
    if m is None or spec is None or len(spec.props) != 1:
        return None
    key = spec.props[0]
    k = re.search(r'"%s"\s*:\s*"' % re.escape(key), body[m.end():])
    if k is None:
        return None
    rest = body[m.end() + k.end():]
    for pattern in _VALUE_END:
        end = pattern.search(rest)
        if end is not None:
            break
    else:  # cut off (the model ran out of tokens): nothing safe to recover
        return None
    value = rest[: end.start()]
    try:
        value = json.loads('"' + re.sub(r'(?<!\\)"', r'\\"', value) + '"', strict=False)  # also handles \n, \" escapes
    except ValueError:
        pass
    return [(m.group(1), {key: value})]


def extract_calls(text: str, specs: dict[str, ToolSpec]) -> list[tuple[str, Any]] | None:
    """Tool calls written as text, as (name, arguments); None if they cannot be read."""
    body = _payload(text)
    return _strict(body) or _lenient(body, specs)


# ------------------------------------------------------------------------------------------------ history / replies

def _type(item: Any) -> str | None:
    return item.get("type") if isinstance(item, dict) else getattr(item, "type", None)


def _is_assistant_text(item: Any) -> bool:
    return isinstance(item, dict) and item.get("role") == "assistant" and item.get("type") in (None, "message")


def _strip_marker(item: dict[str, Any]) -> dict[str, Any]:
    content = item.get("content")
    if isinstance(content, str):
        return {**item, "content": content.replace(MARKER, "")} if MARKER in content else item
    if isinstance(content, list):
        parts = [{**p, "text": p["text"].replace(MARKER, "")} if isinstance(p, dict) and isinstance(p.get("text"), str)
                 and MARKER in p["text"] else p for p in content]
        return {**item, "content": parts} if parts != content else item
    return item


def clean_history(items: Any) -> tuple[Any, int]:
    """History without assistant text next to a tool call (Mistral's template rejects "content and tool_calls" together)
    and without the `[TOOL_CALLS]` marker. The SDK's own list is not modified. Returns (items, messages dropped)."""
    if isinstance(items, str):
        return items, 0
    types = [_type(it) for it in items]
    out, dropped = [], 0
    for i, it in enumerate(items):
        if _is_assistant_text(it):
            if (i + 1 < len(items) and types[i + 1] == "function_call") or (i > 0 and types[i - 1] == "function_call"):
                dropped += 1
                continue
            it = _strip_marker(it)
        out.append(it)
    return out, dropped


def _text_of(output: list[Any]) -> str:
    text = ""
    for item in output:
        if _type(item) == "message":
            text += "".join(getattr(part, "text", "") or "" for part in item.content)
    return text


def _text_message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=FAKE_RESPONSES_ID, role="assistant", status="completed", type="message",
        content=[ResponseOutputText(text=text, type="output_text", annotations=[], logprobs=[])])


def _call_item(name: str, args: Any) -> ResponseFunctionToolCall:
    # 9 letters/digits: the id format Mistral's tokenizer requires
    return ResponseFunctionToolCall(id=FAKE_RESPONSES_ID, call_id=uuid.uuid4().hex[:9], name=name, type="function_call",
                                    arguments=json.dumps(args, ensure_ascii=False))


def _clip(text: str, n: int = _CLIP) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _hint(problem: str, specs: dict[str, ToolSpec]) -> str:
    tools = ", ".join(f"`{n}`({', '.join(s.required)})" for n, s in specs.items()) or "none"
    return (f"\n\nYour previous reply was rejected: {problem}. The tools you can call are: {tools}. Call one of them "
            "through the tool-calling interface with valid JSON arguments (escape double quotes inside strings), or "
            "answer in plain text.")


# ------------------------------------------------------------------------------------------------------ the model

class GuardedModel(Model):
    """Wraps the real model of one agent for one run. Everything else (settings, client) is the real model's."""

    def __init__(self, inner: Model, config: GuardConfig, budget: Any = None,
                 record: Callable[..., None] | None = None) -> None:
        self.inner, self.config, self.budget, self._record = inner, config, budget, record
        self.model = getattr(inner, "model", None)  # the SDK reads the model name from here
        self._clean = False        # the server rejected a history with text next to a tool call: clean it from now on
        self._closed_noted = False
        self._dropped_noted = 0

    def note(self, action: str, **detail: Any) -> None:
        if self._record is not None:
            self._record(action, **detail)

    # --- delegated to the real model
    def get_default_model_settings(self) -> ModelSettings | None:
        return self.inner.get_default_model_settings()

    def _get_request_settings(self, settings, *, prompt, has_tools, implicit_fields):  # type: ignore[override]
        return self.inner._get_request_settings(settings, prompt=prompt, has_tools=has_tools, implicit_fields=implicit_fields)

    def get_retry_advice(self, request):  # type: ignore[override]
        return self.inner.get_retry_advice(request)

    async def close(self) -> None:  # the client is shared by all agents: it is closed by whoever created it
        return None

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:  # not used by the benchmark
        async for event in self.inner.stream_response(*args, **kwargs):
            yield event

    # --- the guard
    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing,
                           *, previous_response_id=None, conversation_id=None, prompt=None) -> ModelResponse:
        cfg = self.config

        def call(instructions: str | None, items: Any, settings: ModelSettings, available: list[Any]):
            return self.inner.get_response(instructions, items, settings, available, output_schema, handoffs, tracing,
                                           previous_response_id=previous_response_id, conversation_id=conversation_id,
                                           prompt=prompt)

        closed = cfg.close_at_budget and self.budget is not None and self.budget.refused > 0
        if closed:
            tools = []
            system_instructions = (system_instructions or "") + CLOSED_NOTE
            if not self._closed_noted:
                self._closed_noted = True
                self.note("tools_closed", tool_calls_used=self.budget.used)
        if not cfg.repair:
            return await call(system_instructions, input, model_settings, tools)

        specs = tool_specs(tools)
        base = system_instructions or ""
        hint, problem, bad = "", "", None
        last_exc: Exception | None = None
        for attempt in range(cfg.retries + 1):
            settings = model_settings if attempt == 0 else dataclasses.replace(model_settings, temperature=cfg.retry_temperature)
            try:
                response = await call(base + hint, self._history(input), settings, tools)
            except RETRYABLE as exc:
                if "maximum context length" in str(exc):
                    raise  # a retry cannot help
                last_exc, bad = exc, None
                problem = f"{type(exc).__name__}: {_clip(str(exc), 300)}"
                if "content or tool_calls" in str(exc):
                    self._clean = True
                hint = ""  # the server refused the request: nothing to tell the model, just sample again
            else:
                last_exc, bad = None, response
                fixed, problem, notes = self._inspect(response, specs)
                if problem is None:
                    for n in notes:
                        self.note(**n)
                    return fixed
                hint = _hint(problem, specs) if specs else ""
            if attempt < cfg.retries:
                self.note("retry", attempt=attempt + 1, problem=problem, temperature=cfg.retry_temperature)
        # out of retries
        if closed:  # there were no tools to start with: the text we got is the answer
            if bad is None:
                raise last_exc  # type: ignore[misc]
            self.note("gave_up_closed", problem=problem)
            return self._text_only(bad)
        self.note("fallback_no_tools", problem=problem, attempts=cfg.retries + 1)
        settings = dataclasses.replace(model_settings, temperature=cfg.retry_temperature)
        return await call(base + NO_TOOLS_NOTE, self._history(input), settings, [])  # an error here ends the run, as before

    def _history(self, input: Any) -> Any:
        if not self._clean:
            return input
        items, dropped = clean_history(input)
        if dropped > self._dropped_noted:
            self._dropped_noted = dropped
            self.note("history_cleaned", dropped_messages=dropped)
        return items

    def _inspect(self, response: ModelResponse, specs: dict[str, ToolSpec]
                 ) -> tuple[ModelResponse, str | None, list[dict[str, Any]]]:
        """(response to give the SDK, problem or None, what was fixed)."""
        notes: list[dict[str, Any]] = []
        calls = [it for it in response.output if _type(it) == "function_call"]
        if calls:
            problems, chosen = [], None
            for c in calls:
                try:
                    args: Any = json.loads(c.arguments) if (c.arguments or "").strip() else {}
                except ValueError:
                    args = None
                p = validate_call(c.name, args, specs) if args is not None else f"the arguments of `{c.name}` are not valid JSON"
                if p is None:
                    chosen = c
                    break
                problems.append(p)
            if chosen is None:
                return response, problems[0], notes
            if len(calls) > 1:
                notes.append({"action": "dropped_parallel_calls", "kept": chosen.name,
                              "dropped": [c.name for c in calls if c is not chosen]})
                keep = [it for it in response.output if not any(it is c for c in calls) or it is chosen]
                response = dataclasses.replace(response, output=keep)
            return response, None, notes
        text = _text_of(response.output)
        if looks_like_call(text):
            if MARKER in text and not _payload(text).startswith(("[", "{")):
                # a stray marker in front of an ordinary answer: the answer is fine, the token is not
                notes.append({"action": "stripped_marker", "raw": _clip(text)})
                return dataclasses.replace(response, output=[_text_message(text.replace(MARKER, "").strip())]), None, notes
            for name, args in extract_calls(text, specs) or []:
                if validate_call(name, args, specs) is None:
                    notes.append({"action": "repaired_text_call", "tool": name, "raw": _clip(text)})
                    return dataclasses.replace(response, output=[_call_item(name, args)]), None, notes
            return response, "your reply is a tool call written as plain text that could not be read", notes
        return response, None, notes

    @staticmethod
    def _text_only(response: ModelResponse) -> ModelResponse:
        """The reply without tool calls (the agent has none left): its text, or an empty answer."""
        keep = [it for it in response.output if _type(it) != "function_call"]
        if not any(_type(it) == "message" for it in keep):
            keep.append(_text_message(""))
        return dataclasses.replace(response, output=keep)
