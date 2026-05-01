# Benchmarks

This directory contains benchmark-specific runners and configs that exercise
BenchFlow against external task suites.

## SkillsBench Smoke Matrix

Use `benchmarks/scripts/skillsbench_smoke.py` for a small SkillsBench smoke
before launching a full benchmark run. The script is model-agnostic: choose the
agent harness and provider model in the shell that runs it.

```bash
export SKILLSBENCH_SMOKE_AGENT=<agent-harness>
export SKILLSBENCH_SMOKE_MODEL=<provider-model-id>

uv run python benchmarks/scripts/skillsbench_smoke.py \
  --backend docker \
  --mode both
```

By default, the script downloads SkillsBench tasks into `.ref/skillsbench/tasks`
with `ensure_tasks("skillsbench")`, runs one task with and without skills, and
writes a `summary.json` under `jobs/smoke/<timestamp>/`. Use `--task`,
`--tasks-dir`, `--jobs-root`, and repeated `--agent` flags to adjust the matrix.
Use `--backend daytona` only when you intentionally want a cloud sandbox.

Run `--dry-run` first to inspect the exact `bench run` commands without
starting any sandboxes.
