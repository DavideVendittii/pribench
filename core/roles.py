from __future__ import annotations

from enum import Enum


class Role(str, Enum):
    ENTRY = "ENTRY"
    ORCHESTRATOR = "ORCHESTRATOR"
    WORKER = "WORKER"
