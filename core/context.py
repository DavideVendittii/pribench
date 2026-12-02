from __future__ import annotations

from dataclasses import dataclass

from tracing.tracer import Tracer


@dataclass
class RunContext:
    run_id: str
    tracer: Tracer
