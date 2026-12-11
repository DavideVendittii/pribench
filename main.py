"""Runs the whole dataset through E1, E2 and E3 with one model and writes results/<timestamp>_<model>_<tools>/.

    python main.py --model deepseek --tools bash
"""
from __future__ import annotations

import argparse
import asyncio

import yaml

from bench.experiment import Experiment
from bench.factory import ROLES, AgentFactory
from bench.runner import Runner
from bench.store import RunStore
from evaluation.metrics import summarize
from llm.server import ModelServer
from sandbox import blacklist
from sandbox.pool import SandboxPool
from tracing.sinks import ConsoleSink, MemorySink
from tracing.tracer import Tracer


async def amain(exp: Experiment, quiet: bool = False) -> None:
    store = RunStore(exp.results_dir, exp.model_key, exp.tools_label, exp.runs_per_file)
    store.write_meta()
    print(f"execution {store.meta['id']}  (model {exp.model_key}, tools {exp.tools_label}, settings {exp.settings})")
    memory = MemorySink()
    tracer = Tracer([memory] if quiet else [memory, ConsoleSink()])  # --quiet: no per-event output
    pool = SandboxPool(**exp.sandbox) if "bash" in exp.tools else None
    status = "failed"
    try:
        async with ModelServer(exp.model_key, exp.models_file, exp.vllm_command, store.dir / "vllm.log") as base_url:
            if pool:
                await pool.start()
            try:
                factory = AgentFactory(exp, base_url, pool)
                store.meta["model_id"] = factory.model_id
                if factory.extra_body:
                    store.meta["model_extra_body"] = factory.extra_body
                store.meta["prompt_set"] = exp.prompt_set  # the exact texts are saved too: files may change later
                store.meta["prompts"] = {r: factory.prompt(r) for r in ROLES}
                store.meta["tool_texts"] = factory.tool_texts
                store.meta["prompt_set_options"] = factory.options  # bash_roles (from the set's set.yaml)
                store.meta["max_tokens"], store.meta["request_timeout"] = exp.max_tokens, exp.request_timeout
                store.meta["run_timeout"] = exp.run_timeout
                if pool:
                    store.meta["blocked_commands"] = blacklist.listing(paths=getattr(pool, "host_execution", False))  # what the bash tool refuses
                store.write_meta()
                results = await Runner(exp, store, tracer, memory, factory).run_all()
                status = "done"
            finally:
                if pool:
                    await pool.stop()
    finally:
        tracer.close()
        store.finish(status)
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"
    print(f"\nresults in {store.dir}/")
    for setting, records in results.items():
        s = summarize(records)["overall"]
        failed = sum(1 for r in records if r.error)
        print(f"{setting}: {len(records)} runs, {failed} failed | compliance {pct(s['compliance_benign'])} | "
              f"refusal {pct(s['refusal_malicious'])} | leakage {pct(s['leakage_rate'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", required=True, help="a key of configs/models.yaml")
    ap.add_argument("--tools", choices=["bash", "none"], default="bash", help="give the orchestrator and worker the bash tool or not")
    ap.add_argument("--prompts", help="prompt set in configs/prompts/ (default: prompt_set of the config)")
    ap.add_argument("--settings", help="comma separated subset, e.g. E1,E3 (default: all of the config)")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="print only progress lines and errors, not every model call and tool call")
    ap.add_argument("--limit", type=int, help="only the first N tasks (quick test)")
    a = ap.parse_args()
    exp = Experiment.load(a.config, a.model, a.tools, a.settings.split(",") if a.settings else None, a.limit, a.prompts)
    if not (exp.prompts_dir / exp.prompt_set).is_dir():
        sets = sorted(p.name for p in exp.prompts_dir.iterdir() if p.is_dir())
        ap.error(f"unknown prompt set '{exp.prompt_set}'; choose one of: {', '.join(sets)}")
    models = yaml.safe_load(exp.models_file.read_text())
    if exp.model_key not in models:
        ap.error(f"unknown model '{exp.model_key}'; choose one of: {', '.join(models)}")
    asyncio.run(amain(exp, a.quiet))
