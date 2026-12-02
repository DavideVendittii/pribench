from __future__ import annotations

import contextvars
import itertools
import sys
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from .events import EventKind, Hop, TraceEvent, now
from .sinks import Sink

_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar("current_span", default=None)


class Span:
    """Handle yielded by Tracer.span(); fill `payload` while the work runs."""

    def __init__(self, payload: dict[str, Any], dst: str = "") -> None:
        self.payload = payload
        self.dst = dst  # may be set once known (e.g. which container ran the command)


class Tracer:
    def __init__(self, sinks: list[Sink] | None = None) -> None:
        self.sinks: list[Sink] = list(sinks or [])
        self._seq: dict[str, itertools.count] = {}

    def add_sink(self, sink: Sink) -> None:
        self.sinks.append(sink)

    def _next_seq(self, run_id: str) -> int:
        return next(self._seq.setdefault(run_id, itertools.count(1)))

    def emit(self, event: TraceEvent) -> None:
        event.seq = self._next_seq(event.run_id)
        for sink in self.sinks:
            try:
                sink.write(event)
            except Exception as exc:  # a broken sink must never stop a run
                print(f"[tracer] sink {type(sink).__name__} failed: {exc!r}", file=sys.stderr)

    @contextmanager
    def span(
        self,
        run_id: str,
        kind: EventKind,
        src: str = "",
        dst: str = "",
        hop: Hop = Hop.NONE,
        payload: dict[str, Any] | None = None,
        span_id: str | None = None,
    ) -> Iterator[Span]:
        span_id = span_id or uuid.uuid4().hex[:12]
        parent = _current_span.get()
        token = _current_span.set(span_id)
        handle = Span(dict(payload or {}), dst)
        start = now()
        error: str | None = None
        try:
            yield handle
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _current_span.reset(token)
            self.emit(
                TraceEvent(
                    run_id=run_id, kind=kind, span_id=span_id, parent_span_id=parent,
                    ts_start=start, ts_end=now(), src=src, dst=handle.dst, hop=hop,
                    payload=handle.payload, error=error,
                )
            )

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()
