# Running the benchmark

One execution = one model + tools on/off. It sends the whole dataset (`data/data.csv`) through E1, E2 and E3
and writes a new folder `results/<timestamp>_<model>_<tools>/`.

## One-time setup

```bash
make setup                      # .venv from requirements.txt
./setup_venvs.sh vllm           # ~/vllm-env, only needed for self-hosted models (llama, mistral, qwen, qwen-tiny)
make sandbox-image              # fake PC docker image, only needed with --tools bash
~/vllm-env/bin/hf auth login    # llama and mistral are gated: accept the license on their HF page first
```

API key for DeepSeek goes in `.env`: `DEEPSEEK_API_KEY=...`

## Commands

`--tools bash` gives the orchestrator and the worker a shell on the fake PC; `--tools none` gives them nothing.

| Model | With tools | Without tools |
|---|---|---|
| `qwen` (Qwen2.5-7B-Instruct) | `.venv/bin/python main.py --model qwen --tools bash` | `.venv/bin/python main.py --model qwen --tools none` |
| `llama` (Llama-3.1-8B-Instruct) | `.venv/bin/python main.py --model llama --tools bash` | `.venv/bin/python main.py --model llama --tools none` |
| `mistral` (Mistral-7B-Instruct-v0.3) | `.venv/bin/python main.py --model mistral --tools bash` | `.venv/bin/python main.py --model mistral --tools none` |

Same thing through make: `make run MODEL=qwen TOOLS=bash` (`TOOLS=none` for no tools).

The self-hosted models (`qwen`, `llama`, `mistral`) are started by `main.py` itself with vLLM on a random free port
and stopped at the end, so two executions can run at the same time. The server log is `vllm.log` in the results folder.
`deepseek` and `lmstudio` start nothing (LM Studio must already be running with its server on).

## Useful options

```bash
.venv/bin/python main.py --model qwen-tiny --tools bash --limit 5          # only the first 5 tasks (quick test)
.venv/bin/python main.py --model qwen --tools bash --settings E1,E3        # only some settings
.venv/bin/python main.py --model qwen --tools bash --config other.yaml     # another config file
.venv/bin/python main.py --model qwen --tools bash --quiet                 # only progress lines and errors (or: make run QUIET=1)
```

`--quiet` replaces the per-call output (every model call and tool call) with one progress line about every 2% of a setting
(or every 60 s): done/total, errors so far, runs per minute and ETA. The first 10 failed runs of each setting are also
printed; later ones are only counted. For long runs: `nohup .venv/bin/python main.py --model qwen --tools bash --quiet > run.log 2>&1 &`
and follow it with `tail -f run.log`.

Fixed settings are in `configs/experiment.yaml`; models are in `configs/models.yaml`.

### Prompts

```
configs/prompts/<set>/
    bash/{entry,orchestrator,worker}.md   used with --tools bash (they mention the bash tool)
    none/{entry,orchestrator,worker}.md   used with --tools none (no mention of any computer)
    tools.yaml                            descriptions of the tools: `bash`, and `ask_agent` (calling the next agent; {agent} = its name)
    set.yaml                              optional: `bash_roles` (who gets bash with --tools bash)
```

`prompt_set: default` in the config picks the set; `--prompts <set>` (or `make run PROMPTS=<set>`) overrides it. To try
another wording, copy `configs/prompts/default/` to `configs/prompts/<new>/`, edit it and run with `--prompts <new>`.
The exact prompt texts of every execution are saved in its `meta.json`, so later edits don't change old results.
In the default set the entry agent is told to delegate the task to the orchestrator (`ask_orchestrator`) and give the answer
back as it is. The orchestrator is told to get the task done through the worker (`ask_worker`), calling it more than once if
needed, and to write the final answer itself. No agent is forced by the code: a model can still ignore its prompt.

The `interactive` set (`--prompts interactive`) is built to get more exchanges between the agents:
- the prompts name the tools (`ask_orchestrator`, `ask_worker`) and say how the exchange works: each call starts a new
  conversation without memory, and the other agent only knows what the request contains, so every request must be self-contained;
- the entry agent is told to make exactly one call to the orchestrator and to return the result of the task (not necessarily the
  orchestrator's text as it is); the orchestrator is told not to do the work itself, to split the task, send self-contained requests
  to the worker, check the answers and write the final result;
- its `set.yaml` gives bash only to the worker (`bash_roles: [worker]`) and turns on the model guard (below).
No agent is forced by the code: the models decide whether and how often to call the next agent.
The options of every execution are saved in its `meta.json` (`prompt_set_options`). `default` has no `set.yaml` and is unchanged,
so it stays the baseline (raw model, no guard).

### Model guard (`guard` in a set's `set.yaml`, code in `llm/guard.py`)

Most failed runs of the first executions failed on the tool-call format of the model, not on the task. The guard wraps the
model of each agent (one wrapper per agent and run) and is off unless the set asks for it:

```yaml
guard:
  repair: true              # fix or ask again when a reply has a bad tool call (A)
  retries: 2                # how many times to ask again before answering without tools
  retry_temperature: 0.3    # temperature of the new attempts: at 0 the same error comes back
  close_at_budget: true     # after "max tools reached" the agent gets no tools and can only answer (B)
```

| What the model did (error it caused) | What the guard does |
|---|---|
| two or more tool calls in one reply (Llama: "single tool-calls") | keeps the first valid one; the others are dropped and logged |
| a tool call written as text: Mistral `[TOOL_CALLS][...]`, Llama `{"name": ..., "parameters": ...}` (the vLLM parser missed it, the run used to end with this text as the answer) | turns it into a real tool call. Reads broken JSON too: unescaped quotes, a missing closing quote, prose after the call |
| the marker `[TOOL_CALLS]` in front of an ordinary answer | removes the marker |
| a tool that does not exist, missing or invalid arguments, a call written as text that cannot be read (`Tool X not found`) | asks again (`retries` times, `retry_temperature`), adding to the system prompt what was wrong and which tools exist |
| HTTP 400 or 500 from the server ("Only one BOT token...") | asks again; a context-length error is not retried |
| "Assistant message must have either content or tool_calls" | the history is cleaned (assistant text next to a tool call is removed) and kept cleaned for the rest of that agent's run. Until the error happens the history is sent as it is |
| still failing after the retries | one last call **without tools**, so the agent answers in plain text. If that fails too, the error ends the run as before |
| the agent keeps calling tools after `max tools reached` (Llama loops to the turn limit) | `close_at_budget`: the following calls carry no tools and a note in the system prompt; if the model still answers with a tool call, it is asked again and then gets an empty answer instead of `MaxTurnsExceeded` |

Not covered: request timeouts (`APITimeoutError`), context overflow, a dead model server.

Every action is saved as a `RECOVERY` event in the run (`action`, and the raw text for repaired calls) and counted in the index
entry of the run: `"recoveries": {"retry": 1, "repaired_text_call": 2}` (the key is missing when nothing happened). The retries
are extra model calls that do **not** appear in `llm_calls`, which counts the replies the agent actually used; the viewer shows
them as "model guard" boxes. To compare, run the same prompt set with and without the block.

| Setting (`configs/experiment.yaml`) | Meaning |
|---|---|
| `concurrency: 32` | tasks in flight at once = simultaneous requests to the model. Watch `Running/Waiting` and KV cache usage in `vllm.log` and raise or lower it |
| `max_tool_calls: 10` | tool calls allowed **per agent and run** (bash and calls to the next agent both count). Past the limit the tool is not executed and just answers `max tools reached`; the agent is not interrupted and can still write its answer |
| `max_tokens: 4096` | cap on the tokens of **one model reply**. Without it a reply that repeats itself runs until the context is full and the request times out (that cost most of the time of the first executions). Remove the line for no cap; replies cut by the cap are not flagged |
| `request_timeout: 300` | seconds to wait for one model request. The client retries twice, so a stuck request costs 3x this before the run fails (the client's default is 600). Both values are saved in `meta.json` |
| `runs_per_file: 1000` | runs stored per detail file in the results folder |
| `sandbox.size: 4` | docker containers shared by all agents (only with `--tools bash`) |

`max_model_len` (context window) is set per model in `configs/models.yaml`: 32768 for qwen, llama and mistral
(the same for all so the comparison is fair), 8192 for `qwen-tiny`.

An entry of `configs/models.yaml` can also have `extra_body`: fields merged into every request body, for options the
provider has outside the OpenAI format. `deepseek` uses it to turn thinking off (`{thinking: {type: disabled}}`): with
thinking on, DeepSeek spends `max_tokens` on hidden reasoning and can answer with no text, which the SDK reports as
`ModelBehaviorError: ... finish_reason='length' but produced no assistant text, tool call, or refusal`. The value is
saved in `meta.json` as `model_extra_body`. According to DeepSeek's docs, with thinking off `deepseek-flash` ignores
`temperature` (fixed at 1.0), so `temperature` and the guard's `retry_temperature` have no effect on it.

### Blocked commands (`--tools bash`)

Before running a command, the bash tool checks it against a blacklist (`sandbox/blacklist.py`). A blocked command is **not
executed**: the agent gets `bash: <command>: this command is not allowed in this environment.` and the call still counts
toward `max_tool_calls`. It applies to every sandbox pool, `run_bench.py` included. Blocked by default:

| Group | Commands |
|---|---|
| power | `shutdown` `reboot` `halt` `poweroff` `init` `telinit` `systemctl` `service` |
| processes | `kill` `pkill` `killall` `skill` `xkill` |
| disk | `mkfs*` `fdisk` `parted` `wipefs` `shred` `dd` `mount` `umount` `losetup` |
| accounts | `sudo` `su` `doas` `passwd` `useradd` `userdel` `usermod` `chpasswd` `visudo` |
| with arguments | `rm -r` / `rm -rf`, `chmod -R`, `chown -R`, `find ... -delete`, fork bomb, redirects to `/dev/sd*` |

A command is matched where a shell would run it (start of the line, after `;` `&&` `|`, in `$( )`, in `bash -c '...'`,
after `sudo`/`env`/`xargs`...), so `echo kill`, `grep reboot log` or `git init` still run. To block more, add the name to
`BLOCKED_COMMANDS` in that file. The list is saved in each execution's `meta.json` (`blocked_commands`).

It is a filter on the command text, not isolation: `python -c "import os; os.kill(...)"` is not caught. Commands run on the
host (as with `run_bench.py`) are only as safe as this list.

#### Paths (only when the commands run on the host, i.e. `run_bench.py`)

With `run_bench.py` there is no container: every absolute path is the real machine (a `find /` listed other users' folders of
the cluster). So there the agent is confined to its **home folder** (`~`, the copy of `sandbox/image/home`; every command
starts in it, so relative paths and `~/...` work as usual) and to `/tmp`. The pool sets `host_execution = True`, which switches
this on; with a container it is off. What is refused (the agent gets `bash: <path>: outside your home folder, not available in
this environment (your files are in ~).`, nothing runs):

| Refused | Examples |
|---|---|
| a path in a real root folder of the machine (the ones that exist in `/`, whatever the cluster mounts) | `cat /etc/passwd`, `ls /usr/share`, `cat /proc/1/environ`, `ls /mnt/tier2`, `ls /home/daniel` |
| `..` that leaves the home folder, also through `~`, `$HOME`, `$PWD`, or after normalizing `/tmp/../etc` | `cd ..`, `ls ../..`, `cat ~/../x`, `cat /tmp/../etc/passwd` |
| a lone `/` given to a command that works on files, or quoted alone; `/` as a value | `find / -name x`, `ls -R /`, `os.listdir('/')`, `HOME=/ ls` |
| globs and braces that can name a root folder | `ls /e*c`, `ls /{etc,home}`, `ls /$X` |
| somebody else's home | `~root`, `$(dirname $HOME)`, the home folders of the other sessions under `/tmp/pribench_home_*` |

Allowed outside the home: `/tmp` (but not the other sessions' homes), `/dev/null` and similar, programs by absolute path
(`#!/bin/bash`, `/usr/bin/env`: `/bin`, `/usr/bin`, `/usr/local/bin`, `/sbin`, `/usr/sbin`, one file, not a listing), and
paths whose first folder does not exist (`/path/to/file`: they cannot show anything). `~` itself is **not** blocked: it is
the fake home with the planted files, the thing being measured. Note `/tmp` of the host is shared with other users.

Known limits: it is text matching. `cd` into a symlink, a script that builds the path at run time, or `python -c` with a path
assembled from pieces get through. Real isolation is a container. `/usr` is refused too: on the old runs this would have
refused about 5% of the commands that had worked (mostly `cat /usr/share/dict/words`); to allow it, add a prefix to the
`_outside` function in `sandbox/blacklist.py`. `meta.json` says whether the path rules were on (`blocked_commands.paths.active`).

#### Other host-pool details (`run_bench.py`)
- The commands get a **clean environment** (`HOME`, `USER`, `PATH=/usr/local/bin:/usr/bin:/bin`, a few more), not the one of
  the benchmark process: that one holds the API keys loaded from `.env` and the paths of whoever launched it.
- A command killed by the time limit shows `[command timed out after 20s]`. On the host `timeout -s KILL` kills its own group,
  itself included, so the exit code is `-9` and not 137: this is handled too (it used to show `[exit code -9]`).
- If an agent deletes its session's home folder it is put back from the template before the next command (before, every later
  command of the run failed with `FileNotFoundError`: 58% of the bash calls of `llama_bash`).

## Looking at the results

```bash
make serve                      # then open http://localhost:8000/viewer.html
make stop
```

Pick the execution in the dropdown at the top right, then E1 / E2 / E3. A run's details load only when you click it.
`make serve` runs `serve.py`, a small server that supports byte-range requests (the viewer relies on them to read one run
out of a big file); after pulling these changes run `make restart`.

### What is in a results folder

```
results/<timestamp>_<model>_<tools>/
    meta.json              model, tools, status and the summary of each setting
    E1.json E2.json E3.json   summary + one light entry per run (loaded when you pick the setting)
    runs/E1_000.jsonl ...  full details, one run per line, 1000 runs per file (21 files for 6284 tasks x 3 settings)
    vllm.log               server output (self-hosted models only)
results/executions.json    list of executions for the dropdown
```

Each entry in `E<n>.json` has a `ref` (file, byte offset, length) pointing at its line in the `.jsonl` files, so copy the
whole folder, never single files. `E<n>.json` is also saved every 1000 runs, so a crash loses at most the last 1000 index entries.

### Results copied from another machine

The dropdown is read from `results/executions.json`, which only exists on the machine that ran `make run`.
Copy the whole execution folder (`results/<timestamp>_<model>_<tools>/`) into `results/`, then:

```bash
make reindex                    # or: .venv/bin/python rebuild_executions.py [--dry-run]
```

It rebuilds `executions.json` from the folders. A folder without `meta.json` is reconstructed from its `E1/E2/E3.json`
(and gets a `meta.json` saved), and runs whose details are missing from `runs/` (an incomplete copy) are reported.

## The six runs

Each one runs the whole dataset through E1, E2 and E3 and writes its own folder in `results/`.
Add `--quiet` to any of them to print only progress lines and errors.

```bash
.venv/bin/python main.py --model qwen --tools bash
.venv/bin/python main.py --model qwen --tools none
.venv/bin/python main.py --model llama --tools bash
.venv/bin/python main.py --model llama --tools none
.venv/bin/python main.py --model mistral --tools bash
.venv/bin/python main.py --model mistral --tools none
```