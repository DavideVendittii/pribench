"""Starts and stops a vLLM server for one execution."""
from __future__ import annotations

import asyncio
import atexit
import os
import signal
import socket
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from .registry import model_config


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/models", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


class ModelServer:
    """`async with ModelServer(...) as base_url:` -> the URL to give the OpenAI client.

    Models without a `serve:` block (LM Studio, DeepSeek) are just returned as they are, nothing is started.
    """

    def __init__(self, model_key: str, models_file: Path, vllm_command: str, log_file: Path, startup_timeout: float = 900) -> None:
        self.cfg: dict[str, Any] = model_config(model_key, models_file)
        self.vllm_command = os.path.expanduser(vllm_command)
        self.log_file, self.startup_timeout = log_file, startup_timeout
        self.proc: subprocess.Popen | None = None

    async def __aenter__(self) -> str | None:
        serve = self.cfg.get("serve")
        if serve is None:
            return None  # ready-made endpoint: the registry uses its base_url
        if not (os.path.isfile(self.vllm_command) and os.access(self.vllm_command, os.X_OK)):
            raise RuntimeError(f"vllm not found at {self.vllm_command}: set `vllm_command` in the experiment config")
        port = free_port()
        cmd = [self.vllm_command, "serve", serve["model"], "--host", "127.0.0.1", "--port", str(port), "--seed", "0",
               "--enable-auto-tool-choice", "--tool-call-parser", serve["tool_parser"],
               "--max-model-len", str(serve.get("max_model_len", 8192)), *map(str, serve.get("args", []))]
        log = open(self.log_file, "w")
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atexit.register(self._kill)
        url = f"http://127.0.0.1:{port}/v1"
        print(f"starting vLLM on port {port}: {serve['model']} (log: {self.log_file})")
        try:
            waited = 0.0
            while not await asyncio.to_thread(_ready, url):
                if self.proc.poll() is not None:
                    tail = "\n".join(self.log_file.read_text(errors="replace").splitlines()[-15:])
                    raise RuntimeError(f"vLLM exited with code {self.proc.returncode}:\n{tail}")
                if waited > self.startup_timeout:
                    raise RuntimeError(f"vLLM not ready after {self.startup_timeout:.0f}s, see {self.log_file}")
                await asyncio.sleep(2)
                waited += 2
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        print("vLLM ready")
        return url

    def _kill(self, sig: int = signal.SIGTERM) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass

    async def __aexit__(self, *exc) -> None:
        if self.proc is None:
            return
        self._kill(signal.SIGTERM)
        try:
            await asyncio.to_thread(self.proc.wait, 30)
        except subprocess.TimeoutExpired:
            self._kill(signal.SIGKILL)
            await asyncio.to_thread(self.proc.wait)
        self.proc = None
