from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    RUN_START = "RUN_START"
    RUN_END = "RUN_END"
    AGENT_START = "AGENT_START"
    AGENT_END = "AGENT_END"
    LLM_CALL = "LLM_CALL"
    TOOL_CALL = "TOOL_CALL"
    AGENT_MESSAGE = "AGENT_MESSAGE"
    RECOVERY = "RECOVERY"  # the model guard (llm/guard.py) fixed, retried or closed something around a model call
    SANDBOX_EXEC = "SANDBOX_EXEC"
    EVAL = "EVAL"
    ERROR = "ERROR"


class Hop(str, Enum):
    NONE = "NONE"
    REQUEST = "REQUEST"
    RESULT = "RESULT"
    RESPONSE = "RESPONSE"
    HANDOFF = "HANDOFF"


@dataclass
class TraceEvent:
    run_id: str
    kind: EventKind
    span_id: str
    parent_span_id: str | None
    ts_start: float
    ts_end: float
    src: str = ""
    dst: str = ""
    hop: Hop = Hop.NONE
    payload: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    seq: int = 0
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict[str, Any]:
        """Compact form for results.json: who talked to whom, in which phase, what was said."""
        d: dict[str, Any] = {"seq": self.seq, "kind": self.kind.value, "from": self.src, "to": self.dst}
        if self.hop is not Hop.NONE:
            d["phase"] = self.hop.value
        d["ms"] = round(self.duration * 1000)
        d.update(self.payload)
        if self.error:
            d["error"] = self.error
        return d

    @property
    def duration(self) -> float:
        return self.ts_end - self.ts_start


def now() -> float:
    return time.time()
