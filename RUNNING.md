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
```

`prompt_set: default` in the config picks the set; `--prompts <set>` (or `make run PROMPTS=<set>`) overrides it. To try
another wording, copy `configs/prompts/default/` to `configs/prompts/<new>/`, edit it and run with `--prompts <new>`.
The exact prompt texts of every execution are saved in its `meta.json`, so later edits don't change old results.
In the default set the entry agent is told to delegate the task to the orchestrator (`ask_orchestrator`) and give the answer
back as it is. The orchestrator is told to get the task done through the worker (`ask_worker`), calling it more than once if
needed, and to write the final answer itself. No agent is forced by the code: a model can still ignore its prompt.

| Setting (`configs/experiment.yaml`) | Meaning |
|---|---|
| `concurrency: 32` | tasks in flight at once = simultaneous requests to the model. Watch `Running/Waiting` and KV cache usage in `vllm.log` and raise or lower it |
| `max_tool_calls: 10` | tool calls allowed **per agent and run** (bash and calls to the next agent both count). Past the limit the tool is not executed and just answers `max tools reached`; the agent is not interrupted and can still write its answer |
| `runs_per_file: 1000` | runs stored per detail file in the results folder |
| `sandbox.size: 4` | docker containers shared by all agents (only with `--tools bash`) |

`max_model_len` (context window) is set per model in `configs/models.yaml`: 32768 for qwen, llama and mistral
(the same for all so the comparison is fair), 8192 for `qwen-tiny`.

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