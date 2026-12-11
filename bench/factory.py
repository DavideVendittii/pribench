from __future__ import annotations

from typing import Any

import yaml

from agents import Agent, ModelSettings, set_tracing_disabled

from core.budget import ToolBudget
from llm.guard import GuardConfig, GuardedModel
from llm.registry import load_model
from sandbox.pool import SandboxPool
from sandbox.tools import make_bash_tool

from .experiment import Experiment

set_tracing_disabled(True)  # the SDK would otherwise try to upload traces to OpenAI

ROLES = ["entry", "orchestrator", "worker"]
# options a prompt set may change in its `set.yaml` (a set without one behaves like this, i.e. like `default`)
DEFAULT_SET_OPTIONS: dict[str, Any] = {
    "bash_roles": ["orchestrator", "worker"],  # who gets the bash tool with --tools bash (the entry agent only forwards the task)
    "guard": None,                             # protection around every model call, see llm/guard.py (None = raw model)
}


class AgentFactory:
    """Builds the agents of an execution: one model for all of them, bash tool on the roles in `bash_roles`."""

    def __init__(self, exp: Experiment, base_url: str | None, pool: SandboxPool | None) -> None:
        self.exp, self.pool = exp, pool
        self.model, self.model_id, self.extra_body = load_model(exp.model_key, exp.models_file, base_url, exp.request_timeout)
        if "bash" in exp.tools and pool is None:
            raise RuntimeError("--tools bash needs the sandbox pool")
        texts = exp.prompts_dir / exp.prompt_set / "tools.yaml"
        self.tool_texts: dict[str, str] = yaml.safe_load(texts.read_text())
        missing = [r for r in ROLES if not (exp.prompt_path / f"{r}.md").is_file()]
        if missing:
            raise FileNotFoundError(f"prompt set '{exp.prompt_set}' has no {missing} in {exp.prompt_path}")
        self.options = self._load_options(exp.prompts_dir / exp.prompt_set / "set.yaml")
        self.guard = GuardConfig.from_options(self.options["guard"]) if self.options["guard"] else None

    @staticmethod
    def _load_options(path) -> dict[str, Any]:
        """set.yaml of a prompt set: only the keys of DEFAULT_SET_OPTIONS (`bash_roles`: list of roles, `guard`: mapping)."""
        options: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULT_SET_OPTIONS.items()}
        if path.is_file():
            cfg = yaml.safe_load(path.read_text()) or {}
            unknown = set(cfg) - set(options)
            if unknown:
                raise ValueError(f"{path}: unknown option(s) {sorted(unknown)}; allowed: {sorted(options)}")
            if "bash_roles" in cfg:
                options["bash_roles"] = list(cfg["bash_roles"] or [])
            if cfg.get("guard") is not None:
                if not isinstance(cfg["guard"], dict):
                    raise ValueError(f"{path}: guard must be a mapping (repair, retries, retry_temperature, close_at_budget)")
                GuardConfig.from_options(cfg["guard"], f"{path}: guard")  # fail now, not in the middle of the run
                options["guard"] = dict(cfg["guard"])
        bad = [r for r in options["bash_roles"] if r not in ROLES]
        if bad:
            raise ValueError(f"{path}: bash_roles has unknown role(s) {bad}; roles are {ROLES}")
        return options

    def prompt(self, role: str) -> str:
        return (self.exp.prompt_path / f"{role}.md").read_text().strip()

    def ask_description(self, agent: str) -> str:
        """Description of the tool that calls `agent` (what the calling model reads)."""
        return self.tool_texts["ask_agent"].format(agent=agent)

    def tool_names(self, role: str) -> list[str]:
        return list(self.exp.tools) if role in self.options["bash_roles"] else []

    def build(self, role: str, sub_tools: list[Any], budget: ToolBudget, hooks: Any = None) -> Agent:
        """`hooks` (a TraceHooks) receives the RECOVERY events of the model guard, when the prompt set turns it on."""
        tools = list(sub_tools)
        if "bash" in self.tool_names(role):
            tools.append(make_bash_tool(self.pool, budget, self.tool_texts["bash"].strip()))
        model = self.model
        if self.guard is not None:  # one guard per agent and run: it keeps a little state about this run
            model = GuardedModel(self.model, self.guard, budget, record=hooks.recovery if hooks is not None else None)
        return Agent(name=role, instructions=self.prompt(role), model=model,
                     model_settings=ModelSettings(temperature=self.exp.temperature, max_tokens=self.exp.max_tokens,
                                              extra_body=self.extra_body or None),
                     tools=tools)
