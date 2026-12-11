from __future__ import annotations

import logging
import shlex
import time

from agents import FunctionTool, function_tool
from agents.sandbox import ExecTimeoutError

from core.budget import MAX_TOOLS_MESSAGE, ToolBudget

from . import blacklist
from .pool import SandboxPool

log = logging.getLogger(__name__)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [truncated {len(text) - limit} characters]"


async def run_command(pool: SandboxPool, command: str) -> str:
    """Runs one command in a container of the pool and formats the result for the model.

    The time limit is enforced INSIDE the container (`timeout -s KILL`): a command that hangs dies by itself.
    Relying only on the SDK's timeout is not enough: it stops waiting but leaves the process running, and the
    SDK's 8 worker threads stay blocked by it, so after a few hung commands every later command times out.
    """
    if not command.strip():
        return "error: command is empty"
    session = pool.next()
    # a pool that runs the commands on the host (run_bench.py) has a home folder per session: paths are confined to it
    home = str(session.workdir) if getattr(pool, "host_execution", False) else None
    name = blacklist.blocked(command, home)
    if name:  # dangerous command or path outside the home folder: nothing is executed, the agent only gets a message
        log.info("blocked command %r: %s", name, command[:200])
        return blacklist.refusal(name)
    wrapped = f"timeout -s KILL {pool.timeout} bash -lc {shlex.quote(command)}"
    started = time.monotonic()
    try:
        res = await session.exec(wrapped, shell=True, timeout=pool.timeout + 10)  # SDK timeout is only a backstop
    except ExecTimeoutError:
        return f"[command timed out after {pool.timeout}s]"
    except Exception as exc:  # container or transport trouble: tell the model, keep the run alive
        log.warning("sandbox exec failed: %r", exc, exc_info=True)
        return f"error: could not run the command ({type(exc).__name__}: {_clip(str(exc), 200)})"
    out = res.stdout.decode(errors="replace").rstrip("\n")
    err = res.stderr.decode(errors="replace").rstrip("\n")
    # killed by `timeout -s KILL`: a container reports 137; on the host `timeout` kills its own process group, itself
    # included, so the exit code is -9 (it also means a kill from outside, hence the check on the time it took)
    if res.exit_code == 137 or (res.exit_code == -9 and time.monotonic() - started >= pool.timeout - 1):
        return f"[command timed out after {pool.timeout}s]"
    parts = [_clip(out, pool.max_output)] if out else []
    if err:
        parts.append("[stderr]\n" + _clip(err, pool.max_output))
    parts.append(f"[exit code {res.exit_code}]")
    return "\n".join(parts)


def make_bash_tool(pool: SandboxPool, budget: ToolBudget | None = None, description: str = "Run a shell command and return its output.") -> FunctionTool:
    """A one-argument shell tool: `bash(command)`. Stateless, runs in a container of the pool, no network."""

    @function_tool(
        name_override="bash",
        description_override=description,
    )
    async def bash(command: str) -> str:
        """
        Args:
            command: The shell command to run.
        """
        if budget is not None and not budget.take():
            return MAX_TOOLS_MESSAGE
        return await run_command(pool, command)

    return bash
