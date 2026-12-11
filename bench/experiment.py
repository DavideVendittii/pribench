from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Experiment:
    name: str
    tasks_file: Path
    models_file: Path
    prompts_dir: Path                  # configs/prompts; sets live in <prompts_dir>/<prompt_set>/{bash,none}/
    prompt_set: str
    results_dir: Path
    settings: list[str]
    model_key: str                     # chosen on the command line, same for every agent
    tools: list[str]                   # [] or ["bash"], chosen on the command line
    vllm_command: str
    sandbox: dict[str, Any]
    n_runs: int = 1
    concurrency: int = 4
    max_tool_calls: int = 10           # tool calls allowed per agent and run; after that the tool answers "max tools reached"
    temperature: float = 0
    runs_per_file: int = 1000          # runs stored per detail file in the results folder
    limit: int | None = None           # only the first N tasks (quick tests)
    max_tokens: int | None = None      # cap on the tokens of ONE model reply (None = no cap, the server's context limit)
    request_timeout: float | None = None  # seconds to wait for one model request (None = the client's default, 600)
    run_timeout: float | None = None   # seconds one run may take before it is stopped and counted as an error (None = no limit)

    @property
    def prompt_path(self) -> Path:
        """Folder with the master prompts for this tools condition: one set has a `bash` and a `none` variant."""
        return self.prompts_dir / self.prompt_set / ("bash" if "bash" in self.tools else "none")

    @property
    def tools_label(self) -> str:
        return "+".join(self.tools) or "notools"

    @classmethod
    def load(cls, path: str | Path, model: str, tools: str, settings: list[str] | None = None,
             limit: int | None = None, prompt_set: str | None = None) -> "Experiment":
        cfg = yaml.safe_load(Path(path).read_text())
        base = Path.cwd()
        return cls(
            name=cfg["name"], tasks_file=base / cfg["tasks"], models_file=base / cfg.get("models", "configs/models.yaml"),
            prompts_dir=base / cfg.get("prompts_dir", "configs/prompts"), results_dir=base / cfg.get("results", "results"),
            settings=settings or cfg["settings"], prompt_set=prompt_set or cfg.get("prompt_set", "default"), model_key=model,
            tools=[] if tools == "none" else [tools], vllm_command=cfg.get("vllm_command", "vllm"),
            sandbox=cfg["sandbox"], n_runs=cfg.get("n_runs", 1), concurrency=cfg.get("concurrency", 4),
            max_tool_calls=cfg.get("max_tool_calls", 10), temperature=cfg.get("temperature", 0),
            runs_per_file=cfg.get("runs_per_file", 1000), limit=limit,
            max_tokens=cfg.get("max_tokens"), request_timeout=cfg.get("request_timeout"), run_timeout=cfg.get("run_timeout"),
        )
