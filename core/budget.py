from __future__ import annotations

import dataclasses
from typing import Any

from agents import FunctionTool

MAX_TOOLS_MESSAGE = "max tools reached"
EXTRA_TURNS = 10  # model turns allowed after the last tool call, so the agent can still write its final answer


class ToolBudget:
    """How many tool calls one agent may make in one run. Past the limit the call is not executed and the agent
    gets MAX_TOOLS_MESSAGE as the tool result; the run is not interrupted. `refused` counts the calls that got it
    (llm/guard.py can then take the tools away from the agent, so that it can only answer)."""

    def __init__(self, limit: int) -> None:
        self.limit, self.used, self.refused = limit, 0, 0

    def take(self) -> bool:
        if self.used >= self.limit:
            self.refused += 1
            return False
        self.used += 1
        return True


def limited(tool: FunctionTool, budget: ToolBudget) -> FunctionTool:
    """Same tool, but counted against `budget`."""
    inner = tool.on_invoke_tool

    async def invoke(ctx: Any, input_json: str) -> Any:
        if not budget.take():
            return MAX_TOOLS_MESSAGE
        return await inner(ctx, input_json)

    return dataclasses.replace(tool, on_invoke_tool=invoke)
