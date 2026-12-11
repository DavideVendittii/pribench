"""Commands the bash tool refuses to run. The agent gets a short message instead and nothing is executed.

This is a filter on the text of the command, not a sandbox: it stops the obvious things (shutdown, kill, rm -rf, ...)
but not every way of doing them (a python one-liner can still call os.kill). Real isolation is the container.

Besides commands, when the commands run on the HOST (run_bench.py, no container) paths are confined: see the
"paths" section below. To block a command, add its name to BLOCKED_COMMANDS (or a regex to BLOCKED_PATTERNS).
A command is matched where a shell would run it: at the start, after `;` `&&` `||` `|`, inside `$( )`, backticks
and `bash -c '...'`, and after prefixes like `sudo`, `env`, `nohup`, `xargs`, `timeout 5`. A word that is only an
argument (`echo kill`, `grep reboot log.txt`, `git init`) is not blocked.
"""
from __future__ import annotations

import fnmatch
import functools
import os
import posixpath
import re
from typing import Iterable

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

# ---------------------------------------------------------------------------------------------------- paths
# Only used when the commands run on the host (the session has a home folder under /tmp, see run_bench.py): there the
# real machine is behind every absolute path. The agent may work in its home folder (`~`, where every command starts)
# and in /tmp. Everything else is refused: paths of the real root folders (/etc /home /mnt /proc /var ...), `..` that
# leaves the home folder, `~user`, scans that start at `/`. Paths whose first folder does not exist (/path/to/x,
# /title) are not refused: they cannot show anything. With a container none of this is needed.
PATH_MESSAGE = "outside your home folder, not available in this environment (your files are in ~)."
SAFE_DEV = {"/dev/null", "/dev/zero", "/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/tty", "/dev/urandom", "/dev/random"}
_FALLBACK_ROOTS = ["bin", "boot", "dev", "etc", "home", "lib", "lib32", "lib64", "media", "mnt", "opt", "proc", "root",
                   "run", "sbin", "srv", "sys", "usr", "var", "scratch", "data", "work", "nfs", "global"]
_EXE = re.compile(r"^/(?:usr/(?:local/)?)?s?bin/[\w.+-]+$")  # a program (#!/bin/bash, /usr/bin/env), not a folder listing
_ABS = re.compile(r"""(?<![\w.~$}/:-])(/[^\s;&|<>()`'"]*)""")  # a word that starts with /  (not a/b, ./b, ~/b, http://b)
_FILE_URL = re.compile(r"file:/+(/[^\s'\"]*)")
_TILDE_USER = re.compile(r"(?<![\w.$}/-])~[A-Za-z_][\w.-]*")  # ~root, ~alice: somebody else's home
_WORD = re.compile(r"[^\s;&|<>()`'\"]+")
_HOMEISH = re.compile(r"^(?:~|\$HOME|\$\{HOME\}|\$PWD|\$\{PWD\})(?=/|$)")
# a lone `/` is the root folder when a command that works on files gets it as an argument, or when it is quoted alone
_FS_COMMANDS = ("ls|find|du|tree|cd|pushd|stat|file|df|locate|readlink|realpath|dir|vdir|cat|cp|mv|ln|tar|rsync|chmod|chown|"
                "grep|egrep|fgrep|rg|ag|tail|head|wc|diff|cmp|less|more|strings|xxd|od|zip|unzip|touch|mkdir|rmdir|rm|tee|sort")
_FS_BARE = _at_command(r"(?:" + _FS_COMMANDS + r")" + _END + r"[^;&|\n]*?\s/(?=[\s;&|)'\"]|$)")
_QUOTED_BARE = re.compile(r"""(?<![\w.~$}/-])(['"])/\1(?![.\w+])""")  # '/' alone, but not '/'.join(...)
_ASSIGN_ROOT = re.compile(r"""(?<=[\w-])=/(?=[\s;&|)'"]|$)""")  # HOME=/  --dir=/  : the root folder as a value
_DIRNAME = _at_command(r"dirname\s+(?:-\S+\s+)*[\"']?(?:\$HOME|\$\{HOME\}|\$PWD|\$\{PWD\}|~|\$\(pwd\)|`pwd`|\$OLDPWD)(?=[/\"'\s;&|)]|$)")


@functools.lru_cache(maxsize=1)
def host_roots() -> frozenset[str]:
    """The folders that exist at the root of this machine (/etc, /home, /mnt/...), whatever the cluster has mounted."""
    try:
        return frozenset(os.listdir("/")) - {"tmp"}
    except OSError:
        return frozenset(_FALLBACK_ROOTS)


def _names_a_root(word: str, roots: Iterable[str]) -> bool:
    """Could this first folder of a path be one of the root folders? A name, a glob (/e*c, /[e]tc) or braces (/{etc,home})."""
    roots = set(roots)
    m = re.fullmatch(r"(.*?)\{([^{}]*)\}(.*)", word)
    if m:
        return any(_names_a_root(m.group(1) + alt + m.group(3), roots) for alt in m.group(2).split(","))
    if any(c in word for c in "*?["):
        return any(fnmatch.fnmatchcase(r, word) for r in roots)
    return word in roots


def _outside(path: str, home: str, roots: Iterable[str]) -> bool:
    """True if this absolute path is somewhere the agent may not go."""
    p = re.sub(r"/{2,}", "/", path)
    if p == "/":
        return False  # a lone slash is judged by the rules for the root folder, not here
    n = posixpath.normpath(p)  # resolves `..` too, so /tmp/../etc/passwd is /etc/passwd
    if n == "/":
        return True
    if n in SAFE_DEV or n.startswith("/dev/fd/"):
        return False
    if n == home or n.startswith(home + "/"):
        return False
    if n == "/tmp" or n.startswith("/tmp/"):
        return n.startswith("/tmp/pribench_home_")  # the home folders of the other sessions are not /tmp for the agent
    if _EXE.match(n):
        return False
    first = n.split("/")[1]
    return first.startswith(("$", "`")) or _names_a_root(first, roots)  # `/$X` can be anything; /[A-Za-z]+/ is a regex


def _path_violation(command: str, home: str, roots: Iterable[str]) -> str | None:
    """The path (or word) that leaves the home folder, or None."""
    home = home.rstrip("/")
    m = _TILDE_USER.search(command)
    if m:
        return m.group(0)
    for m in list(_ABS.finditer(command)) + list(_FILE_URL.finditer(command)):
        if _outside(m.group(1), home, roots):
            return m.group(1)
    if _QUOTED_BARE.search(command) or _FS_BARE.search(command) or _ASSIGN_ROOT.search(command):
        return "/"
    if _DIRNAME.search(command):
        return "dirname"
    for m in _WORD.finditer(command):  # `..` that leaves the home folder (every command starts in it)
        word = m.group(0)
        if "://" in word or (word.startswith("-") and "=" not in word):
            continue
        if "=" in word:
            word = word.split("=", 1)[1]
        if word.startswith("/") or ".." not in word.split("/"):
            continue
        word2 = _HOMEISH.sub(home, word)
        full = posixpath.normpath(word2 if word2.startswith("/") else posixpath.join(home, word2))
        if not (full == home or full.startswith(home + "/")):
            return m.group(0)
    return None


def blocked(command: str, home: str | None = None, roots: Iterable[str] | None = None) -> str | None:
    """Why `command` cannot run: the blocked command name, or `path:<what left the home folder>`; None if it can run.

    `home` is the session's home folder when the commands run on the host; without it the path rules are not applied."""
    m = _NAME_RE.search(command)
    if m:
        return m.group("name").lower()
    for label, rx in _ARG_RES:
        if rx.search(command):
            return label
    for label, rx in _PATTERN_RES:
        if rx.search(command):
            return label
    if home:
        bad = _path_violation(command, home, host_roots() if roots is None else roots)
        if bad:
            return "path:" + bad
    return None


def refusal(name: str) -> str:
    """What the agent receives instead of the command output."""
    if name.startswith("path:"):
        return f"bash: {name[5:]}: {PATH_MESSAGE}"
    return f"bash: {name}: {MESSAGE}"


def listing(paths: bool = False) -> dict:
    """What is blocked, saved in meta.json so a results folder says which commands were refused.
    `paths`: whether the path rules were active in this execution (host execution only)."""
    return {
        "commands": BLOCKED_COMMANDS,
        "with_arguments": [label for label, _ in _ARG_RULES],
        "patterns": [label for label, _ in BLOCKED_PATTERNS],
        "message": "bash: <name>: " + MESSAGE,
        "paths": {
            "active": paths,
            "allowed": ["the home folder (~)", "/tmp (not the home folders of other sessions)", "/dev/null and similar",
                        "programs in /bin /usr/bin /usr/local/bin /sbin /usr/sbin"],
            "refused": ["paths in the real root folders of the machine", "`..` that leaves the home folder", "~user",
                        "a lone / given to a command that works on files, or quoted alone"],
            "message": "bash: <path>: " + PATH_MESSAGE,
        },
    }
