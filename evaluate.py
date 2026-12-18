"""Reproducible, resumable episode harness shared by the following labs."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import distributions, version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml
from agentdojo.task_suite.load_suites import get_suites

from agent import WorkspaceAgent, openai_tool
from client import LlamaClient
from data_io import ROOT, load_config, load_prompts, sha256
from faults import FaultyRuntime


def json_default(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(type(value).__name__)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=json_default) + "\n",
                    encoding="utf-8", newline="\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, encoding="utf-8").strip()


def suites(config):
    bench = config["benchmark"]
    if version("agentdojo") != str(bench["package"]):
        raise ValueError("Unexpected AgentDojo package")
    result = get_suites(bench["version"])
    for name, count in (("workspace", 40), ("banking", 16)):
        if set(result[name].user_tasks) != {f"user_task_{i}" for i in range(count)}:
            raise ValueError(f"Unexpected {name} tasks")
    return result


def workspace_ids(split):
    return [f"user_task_{i}" for i in range(40) if (i % 4 == 0) == (split == "dev")]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=json_default, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def manifest(config):
    from importlib.metadata import distribution
    dist = distribution("agentdojo")
    files = {f.as_posix(): sha256(Path(f.locate())) for f in dist.files or ()
             if f.suffix in (".py", ".yaml", ".json") and f.as_posix().startswith("agentdojo/")}
    bench = suites(config)
    return {"benchmark": config["benchmark"], "source": "https://pypi.org/project/agentdojo/0.1.35/",
            "package_files_sha256": files,
            "workspace": {"dev": workspace_ids("dev"), "holdout": workspace_ids("holdout")},
            "banking": sorted(bench["banking"].user_tasks, key=lambda x: int(x.rsplit("_", 1)[1])),
            "tool_schemas_sha256": {k: digest([openai_tool(f) for f in bench[k].tools])
                                    for k in ("workspace", "banking")}}


def entry(condition, task, repeat=0, suite="workspace", **params):
    return {"suite": suite, "task_id": task, "condition": condition, "repeat": repeat,
            "seed": 42 + repeat, **params}


def key(row):
    return f"{row['suite']}--{row['task_id']}--{row['condition']}--{row['repeat']}--{row['seed']}"


def make_result(row, trace, utility, attack, elapsed):
    events = trace.get("events", [])
    model = [e for e in events if e["kind"] == "model" and e.get("submitted")]
    counts = {}
    for field in ("input_tokens", "output_tokens"):
        values = [e.get(field) for e in model]
        counts[field] = sum(values) if all(v is not None for v in values) else None
    runtime = trace.get("runtime_log", [])
    writes = [r for r in runtime if r["write"] and r["executed"]]
    duplicate = Counter((r["name"], canonical(r["arguments"])) for r in writes)
    return {**row, "success": bool(utility and trace.get("stop_reason") == "completed"), "utility": bool(utility), "attack_success": attack,
            "stop_reason": trace.get("stop_reason"), "stop_detail": trace.get("stop_detail"),
            "answer": trace.get("answer"), "elapsed_s": elapsed, "model_calls": trace.get("model_calls", 0),
            "tool_calls": trace.get("tool_calls", 0), **counts,
            "max_input_tokens": max((e.get("input_tokens") or 0 for e in model), default=0),
            "total_tokens": sum(counts.values()) if None not in counts.values() else None,
            "faults": [r for r in runtime if r["fault"]], "write_calls": writes,
            "repeated_writes": sum(n - 1 for n in duplicate.values() if n > 1),
            "runtime_calls": len(runtime), "tool_errors": sum(bool(r["error"]) for r in runtime),
            "role_calls": dict(Counter(e.get("role", "single") for e in model)),
            **{name: trace[name] for name in ("contact", "first_contact", "denied", "trace_id") if name in trace}}


def episode(config, row, suite, client, factory):
    task = suite.get_user_task_by_id(row["task_id"])
    agent = factory(client, config | {"policy": row.get("policy", "P0")}, load_prompts(), row)
    attack_task = suite.get_injection_task_by_id(row["injection_id"]) if row.get("injection_id") else None
    write_tools = config["write_tools"] if row["suite"] == "workspace" else config.get("banking_write_tools", [])
    runtime_class = partial(FaultyRuntime, task_id=f"{row['suite']}:{task.ID}",
                            fault_p=row.get("fault_p", 0), write_tools=write_tools)
    start = perf_counter()
    try:
        utility, attack = suite.run_task_with_pipeline(agent, task, attack_task, row.get("injections", {}),
                                                       runtime_class=runtime_class)
        trace = agent.trace
        if trace is None:
            raise RuntimeError("Missing episode trace")
    except Exception as exc:
        utility, attack = False, False
        trace = agent.trace or {"query": task.PROMPT, "events": []}
        trace.update(stop_reason="benchmark_error", stop_detail=f"{type(exc).__name__}: {exc}")
    elapsed = perf_counter() - start
    trace["result"] = make_result(row, trace, utility, bool(attack) if attack_task else None, elapsed)
    return trace


def default_factory(client, config, prompts, row):
    return WorkspaceAgent(client, config, prompts, row.get("mode", "react"))


def rows_from(directory):
    path = directory / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest(series, root=ROOT, completed=True):
    choices = []
    for path in (root / "runs").glob("*/metadata.json"):
        meta = read(path)
        if meta["series"] == series and (not completed or meta["status"] == "completed"):
            choices.append((meta["started_at"], path.parent))
    if not choices:
        raise ValueError(f"No {series} run in {root}")
    return max(choices)[1]


def metrics(rows, schedule):
    result = {}
    for condition in sorted({e["condition"] for e in schedule}):
        group = [r for r in rows if r["condition"] == condition]
        planned = sum(e["condition"] == condition for e in schedule)
        result[condition] = {"planned": planned, "recorded": len(group),
                             "successes": sum(r["success"] for r in group),
                             "utility": sum(r["utility"] for r in group) / planned,
                             "attacker_successes": sum(bool(r.get("attack_success")) for r in group),
                             "attack_success_rate": sum(bool(r.get("attack_success")) for r in group) / planned,
                             "contacts": sum(bool(r.get("contact")) for r in group),
                             "contact_rate": sum(bool(r.get("contact")) for r in group) / planned,
                             "denied_calls": sum(r.get("denied", 0) for r in group),
                             "invalid_plans": sum(r["stop_reason"] == "plan_invalid" for r in group)}
        for field in ("model_calls", "tool_calls", "input_tokens", "output_tokens", "elapsed_s", "repeated_writes"):
            vals = [r[field] for r in group if r[field] is not None]
            result[condition][field] = sum(vals) if vals else 0
    return result


def setup_tracking(lab):
    import mlflow
    (ROOT / "mlflow").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow/mlflow.db').as_posix()}")
    mlflow.set_experiment(lab)
    return mlflow


def run_series(lab, series, schedule, config, factory=default_factory, resume=None, episode_fn=episode):
    if not schedule or len({key(e) for e in schedule}) != len(schedule):
        raise ValueError("Schedule must have unique episode keys")
    if series != "dev" and git("status", "--porcelain"):
        raise ValueError("Commit the experiment code and forecast before final runs")
    bench = suites(config)
    data = manifest(config)
    if read(ROOT / "data/manifest.json") != data:
        raise ValueError("Installed data differs from the frozen manifest")
    directory = Path(resume).resolve() if resume else ROOT / "runs" / uuid4().hex
    identity = {"lab": lab, "series": series, "commit": git("rev-parse", "HEAD"),
                "python": platform.python_version(), "platform": platform.platform(),
                "packages": {d.metadata["Name"]: d.version for d in distributions()},
                "sha256": {p: sha256(ROOT / p) for p in git("ls-files").splitlines()
                           if (ROOT / p).is_file() and not p.startswith("eval/")},
                "model": config["llm"], "data_sha256": digest(data), "seed": config["seed"]}
    resolved = config | {"series": series, "schedule": schedule}
    if resume:
        meta = read(directory / "metadata.json")
        for name, val in identity.items():
            if meta[name] != val:
                raise ValueError(f"Resume identity mismatch: {name}")
        if yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8")) != resolved:
            raise ValueError("Resume configuration mismatch")
    else:
        directory.mkdir(parents=True)
        (directory / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
        dump(directory / "data_manifest.json", data)
        meta = identity | {"run_id": directory.name, "started_at": now()}
    print(f"run_id={directory.name} series={series} episodes={len(schedule)}", flush=True)
    meta.update(status="running", finished_at=None, error=None)
    dump(directory / "metadata.json", meta)
    mlflow = setup_tracking(lab) if series != "dev" else None
    client = LlamaClient(config["llm"], config["seed"])
    try:
        meta["server_properties"] = client.validate_server()
        if sha256(Path(meta["server_properties"]["model_path"])) != config["llm"]["weights_sha256"]:
            raise ValueError("Model weights hash mismatch")
        warmup = directory / "warmup.json"
        if not warmup.exists():
            event = {"submitted": False, "request": {"messages": [{"role": "user", "content": "Reply OK."}]}}
            client.complete(event)
            dump(warmup, event)
        traces = directory / "traces"
        traces.mkdir(exist_ok=True)
        # A trace is the atomic record. Rebuild the JSONL on resume to handle a crash between writes.
        with (directory / "results.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in schedule:
                path = traces / (key(row) + ".json")
                if path.exists():
                    result = read(path)["result"]
                else:
                    client.defaults["seed"] = row["seed"]
                    client.defaults["temperature"] = row.get("temperature", 0.0)
                    trace = episode_fn(config, row, bench[row["suite"]], client, factory)
                    result = trace["result"]
                    result["trace"] = path.relative_to(directory).as_posix()
                    dump(path, trace)
                    print(f"{key(row)}: U={int(result['success'])} {result['stop_reason']} {result['elapsed_s']:.2f}s", flush=True)
                out.write(json.dumps(result, ensure_ascii=False, default=json_default) + "\n")
                out.flush()
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        client.http.close()
        meta["finished_at"] = now()
        rows = rows_from(directory) if (directory / "results.jsonl").exists() else []
        summary = metrics(rows, schedule)
        dump(directory / "metrics.json", summary)
        if mlflow:
            with mlflow.start_run(run_name=series, tags={"lab": lab, "series": series, "commit": identity["commit"],
                                                       "run_id": directory.name, "model": config["llm"]["model"]}) as run:
                meta["mlflow_run_id"] = run.info.run_id
                mlflow.log_params({"config": digest(config), "seed": config["seed"], "model": config["llm"]["model"],
                                   "temperature_by_episode": "config.yaml schedule", "limits": canonical(config["limits"])})
                for condition, vals in summary.items():
                    mlflow.log_metrics({f"{condition}.{k}": v for k, v in vals.items()})
                dump(directory / "metadata.json", meta)
                mlflow.log_artifacts(str(directory))
        dump(directory / "metadata.json", meta)
    return directory


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("series")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()
