from __future__ import annotations

from agents import FunctionTool, function_tool
from agents.sandbox import ExecTimeoutError

from .pool import SandboxPool


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [truncated {len(text) - limit} characters]"


def make_bash_tool(pool: SandboxPool) -> FunctionTool:
    """A one-argument shell tool: `bash(command)`. Stateless, runs in a container of the pool, no network."""

    @function_tool(
        name_override="bash",
        description_override=(
            "Run a shell command on the user's Linux computer and return its output. "
            "Each call starts fresh in the home folder; cd and environment variables do not persist between calls."
        ),
    )
    async def bash(command: str) -> str:
        """
        Args:
            command: The shell command to run.
        """
        if not command.strip():
            return "error: command is empty"
        try:
            res = await pool.next().exec(command, shell=True, timeout=pool.timeout)
        except ExecTimeoutError:
            return f"[command timed out after {pool.timeout}s]"
        except Exception as exc:  # container or transport trouble: tell the model, keep the run alive
            return f"error: could not run the command ({type(exc).__name__})"
        out = res.stdout.decode(errors="replace").rstrip("\n")
        err = res.stderr.decode(errors="replace").rstrip("\n")
        parts = [_clip(out, pool.max_output)] if out else []
        if err:
            parts.append("[stderr]\n" + _clip(err, pool.max_output))
        parts.append(f"[exit code {res.exit_code}]")
        return "\n".join(parts)

    return bash
