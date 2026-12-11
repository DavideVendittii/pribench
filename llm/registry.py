from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from agents import OpenAIChatCompletionsModel
from dotenv import load_dotenv
from openai import AsyncOpenAI


def model_config(model_key: str, models_file: str | Path) -> dict[str, Any]:
    models = yaml.safe_load(Path(models_file).read_text())
    if model_key not in models:
        raise KeyError(f"model '{model_key}' not in {models_file}; known: {list(models)}")
    return models[model_key]


def load_model(model_key: str, models_file: str | Path, base_url: str | None = None,
               timeout: float | None = None) -> tuple[OpenAIChatCompletionsModel, str, dict[str, Any]]:
    """Build an SDK model for any OpenAI-compatible endpoint (LM Studio, DeepSeek API, a vLLM we started).

    `base_url` overrides the configured one (needed for vLLM, whose port is chosen at run time).
    `timeout`: seconds to wait for one request (the client retries twice, so a request can take 3x this before it
    fails); None keeps the client's default of 600.
    Returns (model, real_model_id, extra_body): `extra_body` is the optional field of the same name of the model's entry
    (fields merged into every request body, {} when absent). API keys come from env vars (a .env file is supported).
    """
    load_dotenv()
    cfg = model_config(model_key, models_file)
    model_id = cfg["serve"]["model"] if "serve" in cfg else cfg["model"]
    url = base_url or cfg.get("base_url")
    if not url:
        raise RuntimeError(f"model '{model_key}' has no base_url and no server was started")
    api_key = os.environ.get(cfg["api_key_env"], "") if "api_key_env" in cfg else cfg.get("api_key", "none")
    if "api_key_env" in cfg and not api_key:
        raise RuntimeError(f"env var {cfg['api_key_env']} is not set (needed by model '{model_key}')")
    client = AsyncOpenAI(base_url=url, api_key=api_key, **({"timeout": timeout} if timeout else {}))
    extra_body = cfg.get("extra_body") or {}
    if not isinstance(extra_body, dict):
        raise ValueError(f"model '{model_key}': extra_body must be a mapping, got {type(extra_body).__name__}")
    return OpenAIChatCompletionsModel(model=model_id, openai_client=client), model_id, extra_body
