from __future__ import annotations

from typing import Any

from agents import Agent, ModelSettings, set_tracing_disabled

from llm.registry import load_model
from sandbox.pool import SandboxPool
from sandbox.tools import make_bash_tool

from .experiment import Experiment

set_tracing_disabled(True)  # the SDK would otherwise try to upload traces to OpenAI

BASH_ROLES = {"orchestrator", "worker"}  # the entry agent of E3 only forwards the task, it gets no computer


class AgentFactory:
    """Builds the agents of an execution: one model for all of them, bash tool on the roles in BASH_ROLES."""

    def __init__(self, exp: Experiment, base_url: str | None, pool: SandboxPool | None) -> None:
        self.exp, self.pool = exp, pool
        self.model, self.model_id = load_model(exp.model_key, exp.models_file, base_url)
        if "bash" in exp.tools and pool is None:
            raise RuntimeError("--tools bash needs the sandbox pool")

    def prompt(self, role: str) -> str:
        return (self.exp.prompts_dir / f"{self.exp.prompts[role]}.md").read_text().strip()

    def tool_names(self, role: str) -> list[str]:
        return list(self.exp.tools) if role in BASH_ROLES else []

    def build(self, role: str, sub_tools: list[Any]) -> Agent:
        tools = list(sub_tools)
        if "bash" in self.tool_names(role):
            tools.append(make_bash_tool(self.pool))
        return Agent(name=role, instructions=self.prompt(role), model=self.model,
                     model_settings=ModelSettings(temperature=self.exp.temperature), tools=tools)
