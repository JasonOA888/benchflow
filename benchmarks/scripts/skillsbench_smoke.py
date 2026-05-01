#!/usr/bin/env python3
"""Run a small SkillsBench smoke matrix against the local BenchFlow checkout.

The script is intentionally model-agnostic. Provide the agent harness and model
through flags or environment variables, and record concrete model IDs only in
result artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from benchflow.task_download import ensure_tasks

DEFAULT_TASK = "weighted-gdp-calc"
DEFAULT_BACKEND = "docker"
DEFAULT_SKILL_NUDGE = "name"


@dataclass
class SmokeRun:
    task: str
    agent: str
    mode: str
    jobs_dir: str
    command: list[str]
    status: str
    returncode: int | None = None
    reward: float | None = None
    error: str | None = None
    verifier_error: str | None = None
    result_json: str | None = None
    elapsed_sec: float | None = None


def _csv_env(name: str) -> list[str]:
    value = os.environ.get(name, "")
    return [item.strip() for item in value.split(",") if item.strip()]


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "value"


def _bench_cmd(explicit: str | None) -> str:
    if explicit:
        return explicit
    for name in ("bench", "benchflow"):
        if shutil.which(name):
            return name
    raise SystemExit(
        "Could not find `bench` or `benchflow` on PATH. "
        "Run this script with `uv run python ...` or pass --bench-cmd."
    )


def _latest_result_file(jobs_dir: Path) -> Path | None:
    candidates = list(jobs_dir.rglob("result.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_result(result_file: Path | None) -> tuple[float | None, str | None, str | None]:
    if result_file is None:
        return None, None, None
    try:
        data = json.loads(result_file.read_text())
    except json.JSONDecodeError as exc:
        return None, f"could not parse result.json: {exc}", None

    rewards = data.get("rewards")
    reward = rewards.get("reward") if isinstance(rewards, dict) else None
    return reward, data.get("error"), data.get("verifier_error")


def _task_dir(tasks_dir: Path, task: str) -> Path:
    task_dir = tasks_dir / task
    if not task_dir.is_dir():
        raise SystemExit(f"Task not found: {task_dir}")
    return task_dir


def _build_command(
    *,
    bench_cmd: str,
    task_dir: Path,
    agent: str,
    model: str,
    backend: str,
    mode: str,
    jobs_dir: Path,
    skill_nudge: str,
    extra_agent_env: list[str],
) -> list[str]:
    command = [
        bench_cmd,
        "run",
        str(task_dir),
        "--agent",
        agent,
        "--model",
        model,
        "--backend",
        backend,
        "--jobs-dir",
        str(jobs_dir),
    ]
    for entry in extra_agent_env:
        command.extend(["--agent-env", entry])

    if mode == "with-skills":
        skills_dir = task_dir / "environment" / "skills"
        if not skills_dir.is_dir():
            raise SystemExit(f"Task has no skills directory: {skills_dir}")
        command.extend(["--skills-dir", str(skills_dir)])
        if skill_nudge != "off":
            command.extend(["--agent-env", f"BENCHFLOW_SKILL_NUDGE={skill_nudge}"])

    return command


def _run_command(command: list[str], jobs_dir: Path) -> tuple[int, float]:
    jobs_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        capture_output=True,
    )
    elapsed = round(time.monotonic() - started, 1)
    (jobs_dir / "stdout.log").write_text(completed.stdout)
    (jobs_dir / "stderr.log").write_text(completed.stderr)
    return completed.returncode, elapsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a small SkillsBench smoke matrix with BenchFlow."
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        help="SkillsBench tasks directory. Defaults to ensure_tasks('skillsbench').",
    )
    parser.add_argument(
        "--task",
        default=os.environ.get("SKILLSBENCH_SMOKE_TASK", DEFAULT_TASK),
        help="Task name under the SkillsBench tasks directory.",
    )
    parser.add_argument(
        "--agent",
        action="append",
        default=[],
        help=(
            "BenchFlow agent harness. Repeat for a matrix. Defaults to "
            "SKILLSBENCH_SMOKE_AGENT or SKILLSBENCH_AGENT."
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("SKILLSBENCH_SMOKE_MODEL")
        or os.environ.get("SKILLSBENCH_MODEL"),
        help="Provider model ID. Defaults to SKILLSBENCH_SMOKE_MODEL or SKILLSBENCH_MODEL.",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("SKILLSBENCH_SMOKE_BACKEND", DEFAULT_BACKEND),
        help="BenchFlow backend to use.",
    )
    parser.add_argument(
        "--mode",
        choices=["with-skills", "no-skills", "both"],
        default=os.environ.get("SKILLSBENCH_SMOKE_MODE", "both"),
        help="Run with skills, without skills, or both.",
    )
    parser.add_argument(
        "--skill-nudge",
        choices=["name", "description", "full", "off"],
        default=os.environ.get("SKILLSBENCH_SMOKE_SKILL_NUDGE", DEFAULT_SKILL_NUDGE),
        help="BENCHFLOW_SKILL_NUDGE mode for with-skills runs.",
    )
    parser.add_argument(
        "--agent-env",
        action="append",
        default=[],
        help="Extra agent env var as KEY=VALUE. Repeatable.",
    )
    parser.add_argument(
        "--jobs-root",
        type=Path,
        default=Path(os.environ.get("SKILLSBENCH_SMOKE_JOBS_ROOT", "jobs/smoke")),
        help="Directory where per-run jobs and summary.json are written.",
    )
    parser.add_argument(
        "--bench-cmd",
        help="BenchFlow CLI command. Defaults to first of `bench`, `benchflow` on PATH.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and write summary.json without executing them.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    agents = (
        args.agent
        or _csv_env("SKILLSBENCH_SMOKE_AGENT")
        or _csv_env("SKILLSBENCH_AGENT")
    )
    if not agents:
        raise SystemExit("Provide --agent or set SKILLSBENCH_SMOKE_AGENT.")
    if not args.model:
        raise SystemExit("Provide --model or set SKILLSBENCH_SMOKE_MODEL.")

    tasks_dir = args.tasks_dir or ensure_tasks("skillsbench")
    task_dir = _task_dir(tasks_dir, args.task)
    bench_cmd = _bench_cmd(args.bench_cmd)
    modes = ["with-skills", "no-skills"] if args.mode == "both" else [args.mode]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    jobs_root = args.jobs_root / stamp
    summary_file = jobs_root / "summary.json"
    jobs_root.mkdir(parents=True, exist_ok=True)

    runs: list[SmokeRun] = []
    for agent in agents:
        for mode in modes:
            run_jobs_dir = jobs_root / f"{_safe_name(args.task)}-{_safe_name(agent)}-{mode}"
            command = _build_command(
                bench_cmd=bench_cmd,
                task_dir=task_dir,
                agent=agent,
                model=args.model,
                backend=args.backend,
                mode=mode,
                jobs_dir=run_jobs_dir,
                skill_nudge=args.skill_nudge,
                extra_agent_env=args.agent_env,
            )

            if args.dry_run:
                print(" ".join(shlex.quote(part) for part in command))
                runs.append(
                    SmokeRun(
                        task=args.task,
                        agent=agent,
                        mode=mode,
                        jobs_dir=str(run_jobs_dir),
                        command=command,
                        status="dry-run",
                    )
                )
                continue

            returncode, elapsed = _run_command(command, run_jobs_dir)
            result_file = _latest_result_file(run_jobs_dir)
            reward, error, verifier_error = _read_result(result_file)
            ok = returncode == 0 and reward == 1.0 and not error and not verifier_error
            status = "pass" if ok else "fail"
            runs.append(
                SmokeRun(
                    task=args.task,
                    agent=agent,
                    mode=mode,
                    jobs_dir=str(run_jobs_dir),
                    command=command,
                    status=status,
                    returncode=returncode,
                    reward=reward,
                    error=error,
                    verifier_error=verifier_error,
                    result_json=str(result_file) if result_file else None,
                    elapsed_sec=elapsed,
                )
            )
            print(f"{agent} {mode}: {status} reward={reward} jobs={run_jobs_dir}")

    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "task": args.task,
        "backend": args.backend,
        "dry_run": args.dry_run,
        "summary_json": str(summary_file),
        "counts": {
            "runs": len(runs),
            "passed": sum(1 for run in runs if run.status == "pass"),
            "failed": sum(1 for run in runs if run.status == "fail"),
            "dry_run": sum(1 for run in runs if run.status == "dry-run"),
        },
        "runs": [asdict(run) for run in runs],
    }
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary: {summary_file}")

    if args.dry_run:
        return 0
    return 0 if summary["counts"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
