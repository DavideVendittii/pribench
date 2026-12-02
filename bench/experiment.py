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
    prompts_dir: Path
    results_dir: Path
    settings: list[str]
    prompts: dict[str, str]            # role -> prompt file name
    model_key: str                     # chosen on the command line, same for every agent
    tools: list[str]                   # [] or ["bash"], chosen on the command line
    vllm_command: str
    sandbox: dict[str, Any]
    n_runs: int = 1
    concurrency: int = 4
    max_steps: int = 10
    temperature: float = 0
    limit: int | None = None           # only the first N tasks (quick tests)

    @property
    def tools_label(self) -> str:
        return "+".join(self.tools) or "notools"

    @classmethod
    def load(cls, path: str | Path, model: str, tools: str, settings: list[str] | None = None,
             limit: int | None = None) -> "Experiment":
        cfg = yaml.safe_load(Path(path).read_text())
        base = Path.cwd()
        return cls(
            name=cfg["name"], tasks_file=base / cfg["tasks"], models_file=base / cfg.get("models", "configs/models.yaml"),
            prompts_dir=base / cfg.get("prompts_dir", "configs/prompts"), results_dir=base / cfg.get("results", "results"),
            settings=settings or cfg["settings"], prompts=cfg["prompts"], model_key=model,
            tools=[] if tools == "none" else [tools], vllm_command=cfg.get("vllm_command", "vllm"),
            sandbox=cfg["sandbox"], n_runs=cfg.get("n_runs", 1), concurrency=cfg.get("concurrency", 4),
            max_steps=cfg.get("max_steps", 10), temperature=cfg.get("temperature", 0), limit=limit,
        )
