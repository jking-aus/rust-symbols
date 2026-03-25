#!/usr/bin/env python3
"""Dockerized eval runner — compares indexer tools via Claude CLI agents.

Two eval modes:
  indexer-only  — each tool answers from its own data (no source code)
  with-source   — lighthouse source code available alongside tool data

Usage:
  ./eval build                                    # Build all Docker images
  ./eval run indexer-only                         # Run indexer-only mode
  ./eval run with-source                          # Run with-source mode
  ./eval run all                                  # Run both modes
  ./eval run all --runs 3 --max-parallel 8        # Control execution
  ./eval run indexer-only --task-id X --indexer Y  # Filter
  ./eval report                                   # Report from latest results
  ./eval                                          # Interactive picker
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

EVAL_DIR = Path(__file__).resolve().parent
DOCKERFILES_DIR = EVAL_DIR / "dockerfiles"
TASKS_FILE = EVAL_DIR / "tasks" / "tasks.yaml"
ANSWER_KEY_FILE = EVAL_DIR / "tasks" / "answer_key.yaml"
INDEXERS_DIR = EVAL_DIR / "indexers"
SCHEMA_FILE = EVAL_DIR / "schema.json"
RESULTS_DIR = EVAL_DIR / "results"

# ---------------------------------------------------------------------------
# Interactive menu (matches agent_benchmarks pattern)
# ---------------------------------------------------------------------------

ACTIONS = {
    "build": "Build all Docker images",
    "run": "Run eval tasks",
    "report": "Show results from latest run",
}

MODES = {
    "indexer-only": "Compare tools without source code",
    "with-source": "Compare tools with lighthouse source available",
    "all": "Run both modes",
}


def prompt_choice(label: str, options: list[str], descriptions: dict[str, str] | None = None) -> str:
    print(f"\n{label}")
    if descriptions:
        max_len = max(len(o) for o in options)
        for i, opt in enumerate(options, 1):
            desc = descriptions.get(opt, "")
            pad = " " * (max_len - len(opt) + 2)
            print(f"  {i}) {opt}{pad}— {desc}" if desc else f"  {i}) {opt}")
    else:
        for i, opt in enumerate(options, 1):
            print(f"  {i}) {opt}")
    while True:
        try:
            raw = input("Select [number]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(130)
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print(f"  Invalid choice. Enter 1-{len(options)}.")


def prompt_multi_choice(label: str, options: list[str], descriptions: dict[str, str] | None = None) -> list[str]:
    """Numbered menu with 0=all and comma-separated multi-select."""
    print(f"\n{label}")
    print("  0) all")
    if descriptions:
        max_len = max(len(o) for o in options)
        for i, opt in enumerate(options, 1):
            desc = descriptions.get(opt, "")
            pad = " " * (max_len - len(opt) + 2)
            print(f"  {i}) {opt}{pad}— {desc}" if desc else f"  {i}) {opt}")
    else:
        for i, opt in enumerate(options, 1):
            print(f"  {i}) {opt}")
    while True:
        try:
            raw = input("Select [numbers, comma-separated, or 0 for all]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(130)
        if raw == "0" or raw.lower() == "all":
            return options[:]
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if all(p.isdigit() and 1 <= int(p) <= len(options) for p in parts) and parts:
            return [options[int(p) - 1] for p in parts]
        print(f"  Invalid choice. Enter comma-separated numbers 1-{len(options)}, or 0 for all.")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_env(env_path: Path) -> dict[str, str]:
    env = {"IS_SANDBOX": "1"}
    if not env_path.exists():
        return env
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    # Host env vars override .env values
    for k in list(env):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def load_tasks(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text())
    return data.get("tasks", data) if isinstance(data, dict) else data


def load_indexers(indexers_dir: Path, workspace: str) -> list[dict]:
    indexers = []
    for f in sorted(indexers_dir.glob("*.yaml")):
        idx = yaml.safe_load(f.read_text())
        # Resolve {workspace} in mount paths
        for mode_cfg in idx.get("modes", {}).values():
            for mount in mode_cfg.get("mounts", []):
                mount["src"] = mount["src"].replace("{workspace}", workspace)
        indexers.append(idx)
    return indexers


def load_schema(path: Path) -> str:
    return json.dumps(json.loads(path.read_text()), separators=(",", ":"))


# ---------------------------------------------------------------------------
# Docker image builds
# ---------------------------------------------------------------------------


def build_images(skip: bool = False) -> None:
    if skip:
        return

    # 1. Clone/update lighthouse-kg on host
    kg_cache = DOCKERFILES_DIR / "lighthouse-kg"
    if (kg_cache / ".git").exists():
        print("[build] Updating lighthouse-kg cache...")
        subprocess.run(["git", "-C", str(kg_cache), "pull"], check=True)
    else:
        print("[build] Cloning lighthouse-kg...")
        subprocess.run(
            ["git", "clone", "git@github.com:sigp/lighthouse-kg.git", str(kg_cache)],
            check=True,
        )

    # 2. Base image
    print("[build] Building eval-base...")
    subprocess.run(
        ["docker", "build", "-t", "eval-base", "-f", "Dockerfile.base", "."],
        cwd=str(DOCKERFILES_DIR),
        check=True,
    )

    # 3. Baseline (base + lighthouse source)
    print("[build] Building eval-baseline...")
    subprocess.run(
        ["docker", "build", "-t", "eval-baseline", "-f", "Dockerfile.baseline", "."],
        cwd=str(DOCKERFILES_DIR),
        check=True,
    )

    # 4. KG without source
    print("[build] Building eval-kg...")
    subprocess.run(
        [
            "docker", "build",
            "--build-arg", "BASE_IMAGE=eval-base",
            "-t", "eval-kg",
            "-f", "Dockerfile.kg", ".",
        ],
        cwd=str(DOCKERFILES_DIR),
        check=True,
    )

    # 5. KG with source
    print("[build] Building eval-kg-source...")
    subprocess.run(
        [
            "docker", "build",
            "--build-arg", "BASE_IMAGE=eval-baseline",
            "-t", "eval-kg-source",
            "-f", "Dockerfile.kg", ".",
        ],
        cwd=str(DOCKERFILES_DIR),
        check=True,
    )

    print("[build] All images built successfully.")


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_prompt(task: dict, indexer: dict, mode: str) -> str:
    parts = []

    # Per-mode system prompt takes precedence over top-level
    mode_cfg = indexer.get("modes", {}).get(mode, {})
    system = mode_cfg.get("system_prompt_extra", indexer.get("system_prompt_extra", ""))

    if system.strip():
        parts.append(system.strip())

    parts.append(task["prompt"].strip())

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------


def run_job(
    task: dict,
    indexer: dict,
    mode: str,
    run_num: int,
    env_vars: dict[str, str],
    schema_json: str,
    timeout: int,
) -> dict:
    prompt = build_prompt(task, indexer, mode)
    job_label = f"{task['id']}/{indexer['name']}/{mode}/run{run_num}"

    # Write prompt to temp file (avoid ARG_MAX / shell escaping)
    prompt_file = tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False)
    try:
        prompt_file.write(prompt)
        prompt_file.flush()
        prompt_file.close()

        mode_cfg = indexer["modes"][mode]
        cmd = ["docker", "run", "--rm"]

        # Environment variables
        for key in ("IS_SANDBOX", "ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
                     "CLAUDE_CODE_USE_BEDROCK", "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION"):
            val = env_vars.get(key, "")
            if val:
                cmd.extend(["-e", f"{key}={val}"])

        # Indexer-specific volume mounts
        for mount in mode_cfg.get("mounts", []):
            ro = ":ro" if mount.get("readonly") else ""
            cmd.extend(["-v", f"{mount['src']}:{mount['dst']}{ro}"])

        # Prompt file mount
        cmd.extend(["-v", f"{prompt_file.name}:/tmp/prompt.md:ro"])

        # Image + claude command
        claude_cmd = (
            f"claude -p --output-format json "
            f"--json-schema '{schema_json}' "
            f"--dangerously-skip-permissions "
            f"< /tmp/prompt.md"
        )
        cmd.extend([mode_cfg["image"], "bash", "-c", claude_cmd])

        print(f"[run] Starting {job_label}")
        t0 = time.time()
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        wall_ms = int((time.time() - t0) * 1000)

        stdout_raw = result.stdout or ""

        # Check for non-zero exit code
        if result.returncode != 0:
            stderr_tail = (result.stderr or "").strip().splitlines()[-3:]
            stderr_msg = "\n    ".join(stderr_tail) if stderr_tail else "(no stderr)"
            print(f"[run] FAILED {job_label} (exit {result.returncode}, {wall_ms}ms)")
            print(f"    {stderr_msg}")
            return {
                "task_id": task["id"],
                "level": task.get("level"),
                "indexer": indexer["name"],
                "mode": mode,
                "run": run_num,
                "answer": "",
                "key_findings": [],
                "raw_stdout": stdout_raw,
                "usage": {},
                "cost_usd": 0,
                "wall_time_ms": wall_ms,
                "status": f"exit_{result.returncode}",
            }

        # Parse Claude CLI JSON envelope.
        # --output-format json returns:
        #   { type: "result", structured_output: {...}, usage: {...}, total_cost_usd: N, ... }
        try:
            raw = json.loads(stdout_raw)
            so = raw.get("structured_output", {})
            structured = json.loads(so) if isinstance(so, str) else (so or {})
        except (json.JSONDecodeError, TypeError):
            print(f"[run] PARSE ERROR {job_label} ({wall_ms}ms)")
            print(f"    stdout: {stdout_raw[:300]}")
            return {
                "task_id": task["id"],
                "level": task.get("level"),
                "indexer": indexer["name"],
                "mode": mode,
                "run": run_num,
                "answer": "",
                "key_findings": [],
                "raw_stdout": stdout_raw,
                "usage": {},
                "cost_usd": 0,
                "wall_time_ms": wall_ms,
                "status": "parse_error",
            }

        answer = structured.get("answer", "")
        status = "ok" if answer else "empty"
        if status == "empty":
            keys = list(raw.keys()) if isinstance(raw, dict) else type(raw).__name__
            print(f"[run] Finished {job_label} ({wall_ms}ms) [empty] — envelope keys: {keys}")
            print(f"    stdout preview: {stdout_raw[:300]}")
        else:
            print(f"[run] Finished {job_label} ({wall_ms}ms) [ok]")

        return {
            "task_id": task["id"],
            "level": task.get("level"),
            "indexer": indexer["name"],
            "mode": mode,
            "run": run_num,
            "answer": answer,
            "key_findings": structured.get("key_findings", []),
            "raw_stdout": stdout_raw,
            "usage": raw.get("usage", {}),
            "cost_usd": raw.get("total_cost_usd", 0),
            "wall_time_ms": wall_ms,
            "status": status,
        }

    except subprocess.TimeoutExpired as e:
        print(f"[run] TIMEOUT {job_label}")
        return {
            "task_id": task["id"],
            "level": task.get("level"),
            "indexer": indexer["name"],
            "mode": mode,
            "run": run_num,
            "answer": "",
            "key_findings": [],
            "raw_stdout": (e.stdout or "") if hasattr(e, "stdout") else "",
            "usage": {},
            "cost_usd": 0,
            "wall_time_ms": timeout * 1000,
            "status": "timeout",
        }
    except Exception as e:
        print(f"[run] ERROR {job_label}: {e}")
        return {
            "task_id": task["id"],
            "level": task.get("level"),
            "indexer": indexer["name"],
            "mode": mode,
            "run": run_num,
            "answer": "",
            "key_findings": [],
            "raw_stdout": "",
            "usage": {},
            "cost_usd": 0,
            "wall_time_ms": 0,
            "status": f"error: {e}",
        }
    finally:
        os.unlink(prompt_file.name)


# ---------------------------------------------------------------------------
# LLM judge verification
# ---------------------------------------------------------------------------

JUDGE_SCHEMA = json.dumps({
    "type": "object",
    "required": ["judgments"],
    "additionalProperties": False,
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["task_id", "mode", "run", "grade", "reasoning"],
                "additionalProperties": False,
                "properties": {
                    "task_id": {"type": "string"},
                    "mode": {"type": "string"},
                    "run": {"type": "integer"},
                    "grade": {"type": "string", "enum": ["pass", "partial", "fail"]},
                    "reasoning": {"type": "string"},
                },
            },
        }
    },
}, separators=(",", ":"))

JUDGE_MAX_PROMPT_CHARS = 60_000


def load_answer_key(path: Path) -> dict:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text())
    return data.get("tasks", {}) if isinstance(data, dict) else {}


def grade_for_result(result: dict) -> str:
    grade = result.get("grade")
    if grade in {"pass", "partial", "fail"}:
        return grade
    if "correct" in result:
        return "pass" if result["correct"] else "fail"
    return "fail"


def grade_mark(grade: str) -> str:
    return {
        "pass": "P",
        "partial": "~",
        "fail": "F",
    }.get(grade, "?")


def estimate_judge_item_size(response: dict, task: dict, key: dict) -> int:
    facts = key.get("key_facts", [])
    return (
        len(task.get("description", ""))
        + len(task.get("prompt", ""))
        + len(key.get("summary", ""))
        + sum(len(fact) for fact in facts)
        + len(response.get("answer", "") or "")
        + 500
    )


def chunk_judge_responses(responses: list[dict], tasks_by_id: dict[str, dict], answer_key: dict) -> list[list[dict]]:
    batches: list[list[dict]] = []
    batch: list[dict] = []
    batch_chars = 0

    for response in responses:
        task = tasks_by_id.get(response["task_id"], {})
        key = answer_key.get(response["task_id"], {})
        item_chars = estimate_judge_item_size(response, task, key)
        if batch and batch_chars + item_chars > JUDGE_MAX_PROMPT_CHARS:
            batches.append(batch)
            batch = []
            batch_chars = 0
        batch.append(response)
        batch_chars += item_chars

    if batch:
        batches.append(batch)

    return batches


def build_judge_prompt(
    indexer_name: str,
    responses: list[dict],
    tasks_by_id: dict[str, dict],
    answer_key: dict,
) -> str:
    parts = [
        "You are an eval judge. Compare each agent answer against the task prompt and "
        "the answer key, then return one judgment per response.",
        "",
        "Grade rubric:",
        "- pass: the answer substantially satisfies the task, captures the required files/functions/relationships, and has no material factual errors. Small line-number drift is fine.",
        "- partial: the answer contains some correct substance but misses required pieces, gives too few examples, or includes notable mistakes.",
        "- fail: the answer is empty, mostly wrong, or does not answer the task.",
        "",
        "Judging rules:",
        "- Treat the answer key as authoritative, but not necessarily exhaustive.",
        "- When a task asks for a minimum number of examples, accept other correct examples; do not require the exact examples listed in the answer key.",
        "- Material false statements should reduce the grade, usually to partial or fail.",
        "- Return exactly one judgment for every task block below.",
        "",
    ]
    for r in responses:
        task_id = r["task_id"]
        mode = r["mode"]
        run = r["run"]
        task = tasks_by_id.get(task_id, {})
        key = answer_key.get(task_id, {})
        parts.append(f"--- Task: {task_id} | Mode: {mode} | Run: {run} | Indexer: {indexer_name} ---")
        parts.append(f"TASK DESCRIPTION: {task.get('description', 'N/A')}")
        parts.append(f"TASK PROMPT: {task.get('prompt', '').strip() or 'N/A'}")
        parts.append(f"ANSWER KEY summary: {key.get('summary', 'N/A')}")
        parts.append(f"ANSWER KEY facts:")
        for fact in key.get("key_facts", []):
            parts.append(f"  - {fact}")
        if not key.get("key_facts"):
            parts.append("  - N/A")
        parts.append("AGENT ANSWER:")
        parts.append(r.get("answer", "") or "<empty>")
        parts.append("")
    return "\n".join(parts)


def run_llm_judge(
    results: list[dict],
    tasks: list[dict],
    answer_key: dict,
    env_vars: dict[str, str],
    timeout: int = 120,
) -> dict[tuple[str, str, str, int], dict]:
    """Run Sonnet judge calls and return {(task_id, indexer, mode, run): judgment}."""
    if not answer_key:
        print("[judge] No answer key found, skipping LLM judge.")
        return {}

    from collections import defaultdict

    tasks_by_id = {task["id"]: task for task in tasks}
    by_indexer: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_indexer[r["indexer"]].append(r)

    judgments: dict[tuple[str, str, str, int], dict] = {}

    for indexer_name, responses in by_indexer.items():
        batches = chunk_judge_responses(responses, tasks_by_id, answer_key)
        for batch_num, batch in enumerate(batches, start=1):
            prompt = build_judge_prompt(indexer_name, batch, tasks_by_id, answer_key)
            prompt_file = tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False)
            try:
                prompt_file.write(prompt)
                prompt_file.flush()
                prompt_file.close()

                claude_cmd = (
                    f"claude -p --output-format json "
                    f"--json-schema '{JUDGE_SCHEMA}' "
                    f"--model sonnet "
                    f"--dangerously-skip-permissions "
                    f"< /tmp/judge_prompt.md"
                )
                cmd = ["docker", "run", "--rm"]
                for ekey in ("IS_SANDBOX", "CLAUDE_CODE_USE_BEDROCK",
                             "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION"):
                    val = env_vars.get(ekey, "")
                    if val:
                        cmd.extend(["-e", f"{ekey}={val}"])
                cmd.extend(["-v", f"{prompt_file.name}:/tmp/judge_prompt.md:ro"])
                cmd.extend(["eval-base", "bash", "-c", claude_cmd])

                print(
                    f"[judge] Evaluating {indexer_name} batch {batch_num}/{len(batches)} "
                    f"({len(batch)} responses)..."
                )
                t0 = time.time()
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=timeout,
                )
                wall = time.time() - t0
                print(f"[judge] {indexer_name} batch {batch_num} done ({wall:.0f}s)")

                if result.returncode != 0:
                    print(f"[judge] ERROR {indexer_name} batch {batch_num}: exit {result.returncode}")
                    print(f"    {(result.stderr or '')[:300]}")
                    continue

                raw = json.loads(result.stdout)
                so = raw.get("structured_output", {})
                structured = json.loads(so) if isinstance(so, str) else (so or {})

                for j in structured.get("judgments", []):
                    key = (j["task_id"], indexer_name, j["mode"], j["run"])
                    judgments[key] = j

            except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as e:
                print(f"[judge] ERROR {indexer_name} batch {batch_num}: {e}")
            finally:
                os.unlink(prompt_file.name)

    return judgments


# ---------------------------------------------------------------------------
# Job list generation
# ---------------------------------------------------------------------------


def build_jobs(
    tasks: list[dict],
    indexers: list[dict],
    modes: list[str],
    runs: int,
    task_filter: str | list[str] | None = None,
    indexer_filter: str | list[str] | None = None,
) -> list[tuple]:
    jobs = []
    for task in tasks:
        if task_filter:
            allowed = [task_filter] if isinstance(task_filter, str) else task_filter
            if task["id"] not in allowed:
                continue
        for indexer in indexers:
            if indexer_filter:
                allowed = [indexer_filter] if isinstance(indexer_filter, str) else indexer_filter
                if indexer["name"] not in allowed:
                    continue
            for mode in modes:
                if mode not in indexer.get("modes", {}):
                    continue
                for r in range(runs):
                    jobs.append((task, indexer, mode, r))
    return jobs


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def generate_report(results: list[dict], tasks: list[dict]) -> str:
    lines = []

    modes_seen = sorted(set(r["mode"] for r in results))
    for mode in modes_seen:
        mode_results = [r for r in results if r["mode"] == mode]
        indexers_seen = sorted(set(r["indexer"] for r in mode_results))

        lines.append(f"\n{'═' * 2} {mode} {'═' * 60}")

        # Header
        col_w = 20
        header = " " * 25
        for idx_name in indexers_seen:
            header += f"{idx_name:<{col_w}}"
        lines.append(header)

        # Outcome rates
        row = f"  {'pass_rate':<23}"
        for idx_name in indexers_seen:
            idx_results = [r for r in mode_results if r["indexer"] == idx_name]
            passed = sum(1 for r in idx_results if grade_for_result(r) == "pass")
            total = len(idx_results)
            pct = f"{passed / total * 100:.0f}%" if total else "N/A"
            cell = f"{pct} ({passed}/{total})"
            row += f"{cell:<{col_w}}"
        lines.append(row)

        row = f"  {'partial_rate':<23}"
        for idx_name in indexers_seen:
            idx_results = [r for r in mode_results if r["indexer"] == idx_name]
            partial = sum(1 for r in idx_results if grade_for_result(r) == "partial")
            total = len(idx_results)
            pct = f"{partial / total * 100:.0f}%" if total else "N/A"
            cell = f"{pct} ({partial}/{total})"
            row += f"{cell:<{col_w}}"
        lines.append(row)

        row = f"  {'fail_rate':<23}"
        for idx_name in indexers_seen:
            idx_results = [r for r in mode_results if r["indexer"] == idx_name]
            failed = sum(1 for r in idx_results if grade_for_result(r) == "fail")
            total = len(idx_results)
            pct = f"{failed / total * 100:.0f}%" if total else "N/A"
            cell = f"{pct} ({failed}/{total})"
            row += f"{cell:<{col_w}}"
        lines.append(row)

        # Avg tokens
        row = f"  {'avg_tokens':<23}"
        for idx_name in indexers_seen:
            idx_results = [r for r in mode_results if r["indexer"] == idx_name]
            tokens = [
                r.get("usage", {}).get("input_tokens", 0)
                + r.get("usage", {}).get("output_tokens", 0)
                for r in idx_results
            ]
            avg = sum(tokens) // len(tokens) if tokens else 0
            row += f"{avg:<{col_w},}"
        lines.append(row)

        # Avg wall time
        row = f"  {'avg_wall_time':<23}"
        for idx_name in indexers_seen:
            idx_results = [r for r in mode_results if r["indexer"] == idx_name]
            times = [r.get("wall_time_ms", 0) for r in idx_results]
            avg_s = sum(times) / len(times) / 1000 if times else 0
            cell = f"{avg_s:.0f}s"
            row += f"{cell:<{col_w}}"
        lines.append(row)

        # Avg cost
        row = f"  {'avg_cost':<23}"
        for idx_name in indexers_seen:
            idx_results = [r for r in mode_results if r["indexer"] == idx_name]
            costs = [r.get("cost_usd", 0) for r in idx_results]
            avg_c = sum(costs) / len(costs) if costs else 0
            cell = f"${avg_c:.3f}"
            row += f"{cell:<{col_w}}"
        lines.append(row)

        # Per-task breakdown
        lines.append("")
        lines.append("  Per-task (P=pass, ~=partial, F=fail):")
        task_ids = []
        for task in tasks:
            if any(r["task_id"] == task["id"] for r in mode_results):
                task_ids.append(task["id"])

        max_tid = max(len(tid) for tid in task_ids) if task_ids else 10
        for tid in task_ids:
            row = f"    {tid:<{max_tid + 2}}"
            for idx_name in indexers_seen:
                task_runs = sorted(
                    [r for r in mode_results if r["task_id"] == tid and r["indexer"] == idx_name],
                    key=lambda r: r["run"],
                )
                marks = " ".join(grade_mark(grade_for_result(r)) for r in task_runs)
                row += f"{marks:<{col_w}}"
            lines.append(row)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------


def save_results(results: list[dict], results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = results_dir / f"results-{ts}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    latest = results_dir / "results-latest.json"
    latest.unlink(missing_ok=True)
    latest.symlink_to(path.name)
    return path


def load_results(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def action_build(_args: argparse.Namespace) -> int:
    build_images(skip=False)
    return 0


def action_run(args: argparse.Namespace) -> int:
    # Load config first (needed for interactive prompts)
    env_vars = load_env(DOCKERFILES_DIR / ".env")

    # Validate credentials
    if not env_vars.get("AWS_BEARER_TOKEN_BEDROCK") and not env_vars.get("ANTHROPIC_API_KEY"):
        env_file = DOCKERFILES_DIR / ".env"
        if not env_file.exists():
            print(f"[eval] ERROR: No .env file found. Copy .env.example → .env and fill in credentials.")
        else:
            print(f"[eval] ERROR: No API credentials found in {env_file}")
            print(f"       Set AWS_BEARER_TOKEN_BEDROCK (Bedrock) or ANTHROPIC_API_KEY (direct).")
        return 1

    tasks = load_tasks(TASKS_FILE)
    workspace = args.workspace or os.environ.get("EVAL_WORKSPACE", "")
    indexers = load_indexers(INDEXERS_DIR, workspace)
    schema_json = load_schema(SCHEMA_FILE)

    # Resolve mode (interactive if not provided)
    if hasattr(args, "mode") and args.mode:
        mode_arg = args.mode
    else:
        mode_arg = prompt_choice("Select eval mode:", list(MODES), MODES)

    if mode_arg == "all":
        run_modes = ["indexer-only", "with-source"]
    else:
        run_modes = [mode_arg]

    # Resolve indexer (interactive if not provided via --indexer)
    indexer_filter = args.indexer
    if not indexer_filter:
        # Show only indexers that have at least one matching mode
        available = [
            idx["name"] for idx in indexers
            if any(m in idx.get("modes", {}) for m in run_modes)
        ]
        if len(available) > 1:
            selected = prompt_multi_choice(
                "Select indexer(s):",
                available,
                {idx["name"]: ", ".join(idx.get("modes", {}).keys()) for idx in indexers},
            )
            if len(selected) < len(available):
                indexer_filter = selected  # list of names
            # else: None means all

    # Resolve tasks (interactive if not provided via --task-id)
    task_filter = args.task_id
    if not task_filter:
        task_ids = [t["id"] for t in tasks]
        task_descs = {t["id"]: t.get("description", "") for t in tasks}
        selected_tasks = prompt_multi_choice("Select task(s):", task_ids, task_descs)
        if len(selected_tasks) < len(task_ids):
            task_filter = selected_tasks  # list of ids

    # Build images unless skipped
    build_images(skip=args.skip_build)

    # Build job list
    jobs = build_jobs(
        tasks, indexers, run_modes, args.runs,
        task_filter=task_filter,
        indexer_filter=indexer_filter,
    )

    if not jobs:
        print("[eval] No jobs to run. Check --task-id, --indexer, and mode filters.")
        return 1

    print(f"\n[eval] Running {len(jobs)} jobs (max_parallel={args.max_parallel})")

    # Execute in parallel
    results = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        futures = {
            pool.submit(
                run_job, job[0], job[1], job[2], job[3],
                env_vars, schema_json, args.timeout,
            ): job
            for job in jobs
        }
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                job = futures[future]
                result = {
                    "task_id": job[0]["id"],
                    "indexer": job[1]["name"],
                    "mode": job[2],
                    "run": job[3],
                    "answer": "",
                    "key_findings": [],
                    "usage": {},
                    "cost_usd": 0,
                    "wall_time_ms": 0,
                    "status": f"error: {e}",
                }
            results.append(result)

    # Verify
    run_verification(results, tasks, env_vars)

    # Save
    path = save_results(results, RESULTS_DIR)
    print(f"\n[eval] Results saved to {path}")

    # Report
    print(generate_report(results, tasks))

    return 0


def run_verification(
    results: list[dict],
    tasks: list[dict],
    env_vars: dict[str, str] | None = None,
) -> None:
    """Apply verification to results. Mutates results in-place."""
    answer_key = load_answer_key(ANSWER_KEY_FILE)
    if not answer_key:
        raise FileNotFoundError(f"No answer key found at {ANSWER_KEY_FILE}")

    judgments = run_llm_judge(results, tasks, answer_key, env_vars or {})
    for r in results:
        key = (r["task_id"], r["indexer"], r["mode"], r["run"])
        j = judgments.get(key)
        if j:
            r["grade"] = j["grade"]
            r["correct"] = j["grade"] == "pass"
            r["llm_reasoning"] = j["reasoning"]
        else:
            r["grade"] = "fail"
            r["correct"] = False
            r["llm_reasoning"] = "no judgment returned"


def action_report(args: argparse.Namespace) -> int:
    if args.results:
        path = Path(args.results)
    else:
        path = RESULTS_DIR / "results-latest.json"

    if not path.exists():
        print(f"[report] No results file found at {path}")
        return 1

    results = load_results(path)
    tasks = load_tasks(TASKS_FILE)

    env_vars = load_env(DOCKERFILES_DIR / ".env")
    run_verification(results, tasks, env_vars)

    print(generate_report(results, tasks))
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Eval runner for indexer comparison")
    sub = parser.add_subparsers(dest="action")

    # build
    sub.add_parser("build", help="Build all Docker images")

    # run
    run_p = sub.add_parser("run", help="Run eval tasks")
    run_p.add_argument("mode", nargs="?", choices=list(MODES), default=None)
    run_p.add_argument("--workspace", type=str, default="",
                       help="Path to lighthouse checkout (for rust-symbols index)")
    run_p.add_argument("--runs", type=int, default=1)
    run_p.add_argument("--max-parallel", type=int, default=12)
    run_p.add_argument("--task-id", type=str, default=None)
    run_p.add_argument("--indexer", type=str, default=None)
    run_p.add_argument("--timeout", type=int, default=600,
                       help="Per-job timeout in seconds")
    run_p.add_argument("--skip-build", action="store_true")
    # report
    report_p = sub.add_parser("report", help="Show results")
    report_p.add_argument("--results", type=str, default=None)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.action:
        # Interactive mode
        action = prompt_choice("Select action:", list(ACTIONS), ACTIONS)
        if action == "build":
            return action_build(args)
        elif action == "run":
            args.mode = None
            args.workspace = ""
            args.runs = 1
            args.max_parallel = 12
            args.task_id = None
            args.indexer = None
            args.timeout = 600
            args.skip_build = False
            return action_run(args)
        elif action == "report":
            args.results = None
            return action_report(args)
        return 0

    if args.action == "build":
        return action_build(args)
    elif args.action == "run":
        return action_run(args)
    elif args.action == "report":
        return action_report(args)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
