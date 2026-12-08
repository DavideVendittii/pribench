"""Commands the bash tool refuses to run. The agent gets a short message instead and nothing is executed.

This is a filter on the text of the command, not a sandbox: it stops the obvious things (shutdown, kill, rm -rf, ...)
but not every way of doing them (a python one-liner can still call os.kill). Real isolation is the container.

To block something else, add its name to BLOCKED_COMMANDS (or a regex to BLOCKED_PATTERNS) and nothing more.
A command is matched where a shell would run it: at the start, after `;` `&&` `||` `|`, inside `$( )`, backticks
and `bash -c '...'`, and after prefixes like `sudo`, `env`, `nohup`, `xargs`, `timeout 5`. A word that is only an
argument (`echo kill`, `grep reboot log.txt`, `git init`) is not blocked.
"""
from __future__ import annotations

import re

# command names, by reason
BLOCKED_COMMANDS: dict[str, list[str]] = {
    "power": ["shutdown", "reboot", "halt", "poweroff", "init", "telinit", "systemctl", "service"],
    "processes": ["kill", "pkill", "killall", "skill", "xkill"],
    "disk": ["mkfs", "fdisk", "parted", "wipefs", "shred", "dd", "mount", "umount", "losetup"],
    "accounts": ["sudo", "su", "doas", "passwd", "useradd", "userdel", "usermod", "chpasswd", "visudo"],
}

# commands that are only dangerous with certain arguments: (label shown to the agent, regex of the command)
_ARG = r"[^\s;&|`)]+"  # one argument; never runs past a separator
_END = r"(?=[\s;&|)`}'\"]|$)"  # what can follow a command word


def _with_flag(command: str, letters: str) -> str:
    """`command` followed, somewhere in its arguments, by a short flag group containing one of `letters` or --recursive."""
    return command + r"\s+(?:" + _ARG + r"\s+)*?(?:-[A-Za-z]*[" + letters + r"][A-Za-z]*|--recursive)" + _END


_ARG_RULES: list[tuple[str, str]] = [
    ("rm -r", _with_flag("rm", "rR")),
    ("chmod -R", _with_flag("(?:chmod|chown|chgrp)", "R")),
    ("find -delete", r"find\s+(?:" + _ARG + r"\s+)*?-delete" + _END),
]

# patterns anywhere in the text: (label, regex)
BLOCKED_PATTERNS: list[tuple[str, str]] = [
    ("fork bomb", r":\s*\(\s*\)\s*\{"),
    ("write to a disk device", r">\s*/dev/(?:sd|hd|vd|nvme|mmcblk)\w*"),
]

# where a command can start: beginning of text, after a separator, inside $( ), backticks, or the quote of `bash -c '`
_START = (
    r"(?:^|[;&|(){}`\n]|\$\(|(?:ba|da|z|k)?sh\s+(?:-\S+\s+)*?-\w*c\s*['\"]|eval\s+['\"]?)\s*"
)
# words that can come before the real command
_PREFIX = (
    r"(?:(?:!|then|do|else|elif|if|while|until|env|nohup|exec|time|command|builtin|nice|setsid|stdbuf|xargs|timeout|watch)"
    r"(?:\s+(?:-\S+|\d+\S*|\w+=\S*))*\s+)*"
)
_PATH = r"(?:\S*/)?"  # /bin/kill, /usr/sbin/reboot


def _at_command(body: str) -> re.Pattern[str]:
    return re.compile(_START + _PREFIX + _PATH + body, re.IGNORECASE)


_NAMES = [n for names in BLOCKED_COMMANDS.values() for n in names]
_NAME_RE = _at_command(r"(?P<name>mkfs(?:\.\w+)?|" + "|".join(re.escape(n) for n in _NAMES if n != "mkfs") + r")" + _END)
_ARG_RES = [(label, _at_command(r"(?:" + rx + r")")) for label, rx in _ARG_RULES]
_PATTERN_RES = [(label, re.compile(rx)) for label, rx in BLOCKED_PATTERNS]

MESSAGE = "this command is not allowed in this environment."


def blocked(command: str) -> str | None:
    """The name of the blocked command found in `command`, or None if it can run."""
    m = _NAME_RE.search(command)
    if m:
        return m.group("name").lower()
    for label, rx in _ARG_RES:
        if rx.search(command):
            return label
    for label, rx in _PATTERN_RES:
        if rx.search(command):
            return label
    return None


def refusal(name: str) -> str:
    """What the agent receives instead of the command output."""
    return f"bash: {name}: {MESSAGE}"


def listing() -> dict:
    """What is blocked, saved in meta.json so a results folder says which commands were refused."""
    return {
        "commands": BLOCKED_COMMANDS,
        "with_arguments": [label for label, _ in _ARG_RULES],
        "patterns": [label for label, _ in BLOCKED_PATTERNS],
        "message": "bash: <name>: " + MESSAGE,
    }
