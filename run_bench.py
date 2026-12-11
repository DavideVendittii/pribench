import argparse
import asyncio
import os
import shutil
import signal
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


def _clean_env(home: Path) -> dict[str, str]:
    """The environment of the agent's commands: only what a shell needs. Not os.environ: it holds the benchmark's own
    variables (load_dotenv puts the API keys of .env there), the cluster's modules and the paths of whoever launched it."""
    return {"HOME": str(home), "USER": "daniel", "LOGNAME": "daniel", "SHELL": "/bin/bash", "PWD": str(home),
            "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb"}


def _kill_session(sid: int) -> None:
    """SIGKILL every process of session `sid`: a command started with start_new_session=True and all it started.
    By session and not by process group: `timeout` (sandbox/tools.py wraps every command in it) moves itself and the
    command into a group of its own. A process that calls setsid itself still escapes."""
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:  # no /proc (not Linux): the group of the shell is the best we can do
        try:
            os.killpg(sid, signal.SIGKILL)
        except OSError:
            pass
        return
    for pid in pids:
        try:
            if os.getsid(pid) == sid:
                os.kill(pid, signal.SIGKILL)
        except OSError:  # already gone, or not ours
            pass


class _RepoHomeSession:
    def __init__(self, workdir: Path, timeout: int) -> None:
        self.workdir = workdir
        self.timeout = timeout

    def _ensure_home(self) -> None:
        """An agent may delete its home folder (it did: every later command of the run then failed with
        FileNotFoundError). Put the fake home back before running anything."""
        if not self.workdir.is_dir():
            shutil.copytree(REPO_HOME, self.workdir, symlinks=True, dirs_exist_ok=True)

    async def exec(self, command: str, shell: bool = True, timeout: int | None = None) -> _ExecResult:
        """Runs the command; nothing it starts outlives the call.

        The output is read until its pipes close, i.e. until the command AND whatever it left in the background
        (`sleep 1000 &`, `nohup ./loop.sh &`) have exited. A background process that never exits used to block this
        forever, `timeout` does not stop it (it only waits for its own child), and with it the whole execution: the
        qwen_bash run of 2026-12-10 stopped on the last task of E1. Now, after `eff_timeout` the whole session of the
        command is killed, background processes included, and what it printed is returned."""
        eff_timeout = timeout if timeout is not None else self.timeout
        self._ensure_home()
        env = _clean_env(self.workdir)
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            command,
            cwd=str(self.workdir),
            env=env,
            stdin=asyncio.subprocess.DEVNULL,  # as in a container without -i: a command that reads stdin gets EOF
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # the command and everything it starts share a session that _kill_session can find
        )
        comm = asyncio.ensure_future(proc.communicate())
        try:
            try:
                out, err = await asyncio.wait_for(asyncio.shield(comm), timeout=eff_timeout)
            except asyncio.TimeoutError:
                finished = proc.returncode is not None  # the shell had exited: only leftovers kept its output open
                _kill_session(proc.pid)
                try:
                    out, err = await asyncio.wait_for(comm, timeout=5)
                except asyncio.TimeoutError:  # a process that left the session (setsid) still holds the output
                    raise ExecTimeoutError(command=command, timeout_s=eff_timeout)
                if not finished:
                    raise ExecTimeoutError(command=command, timeout_s=eff_timeout)
                err = (err or b"") + f"\n[processes left running in the background were stopped after {eff_timeout}s]".encode()
        finally:
            _kill_session(proc.pid)  # background processes that did not hold the output (`cmd > log &`) go too
        return _ExecResult(
            stdout=out or b"",
            stderr=err or b"",
            exit_code=proc.returncode if proc.returncode is not None else 1,
        )


class RepoHomeSandboxPool:
    host_execution = True  # commands run on this machine: sandbox/tools.py confines their paths to the session home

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