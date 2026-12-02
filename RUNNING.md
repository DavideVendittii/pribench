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
```

Fixed settings (dataset, concurrency, max steps, master prompts, sandbox) are in `configs/experiment.yaml`.
Models are in `configs/models.yaml`. Master prompts are `configs/prompts/{entry,orchestrator,worker}.md`.

## Looking at the results

```bash
make serve                      # then open http://localhost:8000/viewer.html
make stop
```

Pick the execution in the dropdown at the top right, then E1 / E2 / E3. A run's details load only when you click it.

