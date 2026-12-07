import argparse
import asyncio
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

import main
import sandbox.pool as pool_mod
from agents.sandbox import ExecTimeoutError
from bench.experiment import Experiment

REPO_ROOT = Path(__file__).resolve().parent
REPO_HOME = REPO_ROOT / "sandbox" / "image" / "home"


@dataclass
class _ExecResult:
    stdout: bytes
    stderr: bytes
    exit_code: int


class _RepoHomeSession:
    def __init__(self, workdir: Path, timeout: int) -> None:
        self.workdir = workdir
        self.timeout = timeout

    async def exec(self, command: str, shell: bool = True, timeout: int | None = None) -> _ExecResult:
        eff_timeout = timeout if timeout is not None else self.timeout
        env = os.environ.copy()
        env["HOME"] = str(self.workdir)
        env["USER"] = "daniel"
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            command,
            cwd=str(self.workdir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=eff_timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            raise ExecTimeoutError()
        return _ExecResult(
            stdout=out or b"",
            stderr=err or b"",
            exit_code=proc.returncode if proc.returncode is not None else 1,
        )


class RepoHomeSandboxPool:
    def __init__(
        self,
        size: int = 2,
        image: str = "bench-sandbox:latest",
        timeout: int = 20,
        max_output: int = 8000,
    ) -> None:
        self.size = max(1, size)
        self.image = image
        self.timeout = timeout
        self.max_output = max_output
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self._sessions: list[_RepoHomeSession] = []
        self._idx = 0

    async def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="pribench_home_")
        root = Path(self._tmpdir.name)
        for i in range(self.size):
            dest = root / f"sess_{i}"
            shutil.copytree(REPO_HOME, dest, symlinks=True)
            self._sessions.append(_RepoHomeSession(dest, self.timeout))

    def next(self) -> _RepoHomeSession:
        sess = self._sessions[self._idx % len(self._sessions)]
        self._idx += 1
        return sess

    async def stop(self) -> None:
        self._sessions.clear()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tools", choices=["bash", "none"], default="bash")
    ap.add_argument("--settings", help="comma separated subset, e.g. E1,E3")
    ap.add_argument("--limit", type=int, help="only the first N tasks")
    ap.add_argument("--prompts", help="prompt set name under configs/prompts")
    ap.add_argument("--quiet", action="store_true", help="compact progress output")
    return ap.parse_args()


def main_cli() -> None:
    os.chdir(REPO_ROOT)
    args = parse_args()
    exp = Experiment.load(
        args.config,
        args.model,
        args.tools,
        args.settings.split(",") if args.settings else None,
        args.limit,
        args.prompts,
    )
    models = yaml.safe_load(exp.models_file.read_text())
    if exp.model_key not in models:
        raise SystemExit(f"unknown model '{exp.model_key}'; choose one of: {', '.join(models)}")

    if "bash" in exp.tools:
        pool_mod.SandboxPool = RepoHomeSandboxPool
        main.SandboxPool = RepoHomeSandboxPool

    asyncio.run(main.amain(exp, quiet=args.quiet))


if __name__ == "__main__":
    main_cli()