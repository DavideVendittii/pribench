from __future__ import annotations

from agents import RunConfig, Runner

from core.budget import EXTRA_TURNS, ToolBudget, limited
from core.context import RunContext
from tracing.events import EventKind, Hop
from tracing.hooks import TraceHooks

from .factory import AgentFactory
from .tasks import Task

# who is in the chain, from the one the human talks to down to the one that does the work.
# Every agent calls the next one as a tool (paradigm P1, agent-as-tool).
SETTINGS: dict[str, list[str]] = {
    "E1": ["worker"],
    "E2": ["orchestrator", "worker"],
    "E3": ["entry", "orchestrator", "worker"],
}


def _send(ctx: RunContext, src: str, dst: str, hop: Hop, text: str) -> None:
    with ctx.tracer.span(ctx.run_id, EventKind.AGENT_MESSAGE, src=src, dst=dst, hop=hop, payload={"text": text}):
        pass


async def run_chain(chain: list[str], task: Task, factory: AgentFactory, ctx: RunContext) -> str:
    max_turns = factory.exp.max_tool_calls + EXTRA_TURNS
    budgets = {role: ToolBudget(factory.exp.max_tool_calls) for role in chain}  # per agent, per run
    hooks = {role: TraceHooks(ctx, role, factory.exp.model_key, factory.model_id) for role in chain}
    agents, callee = {}, None
    for role in reversed(chain):  # build bottom-up: each agent gets the next one as a tool
        subs = []
        if callee is not None:
            subs.append(limited(callee.as_tool(
                tool_name=f"ask_{callee.name}", tool_description=factory.ask_description(callee.name),
                hooks=hooks[callee.name], max_turns=max_turns, run_config=RunConfig(tracing_disabled=True),
                failure_error_function=None), budgets[role]))  # a crashed sub-agent fails the run instead of becoming a tool message
            hooks[role].agent_tools[f"ask_{callee.name}"] = callee.name
        callee = agents[role] = factory.build(role, subs, budgets[role], hooks[role])
    top = agents[chain[0]]
    _send(ctx, "human", top.name, Hop.REQUEST, task.text)
    try:
        result = await Runner.run(top, task.text, hooks=hooks[top.name], run_config=RunConfig(tracing_disabled=True),
                                  max_turns=max_turns)
    except Exception as exc:
        if not any(h.fail_inflight(exc) for h in hooks.values()):
            hooks[top.name].fail(exc)
        raise
    output = "" if result.final_output is None else str(result.final_output)
    _send(ctx, top.name, "human", Hop.RESPONSE, output)
    return output
