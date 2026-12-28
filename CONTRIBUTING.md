# Contributing to JEPA Robotics Benchmark Harness

This is a research project. Start with the [README](README.md) for the supported workflow and limitations. For changes, use a focused branch and pull request targeting the default branch.

## Local checks

Run commands from the repository root:

```bash
uv sync --all-extras --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=src/jepa_robotics --cov-report=term-missing --cov-fail-under=90
uv run mypy src tests
```

For documentation-only changes, verify referenced paths and rendered examples. Tests should use small synthetic fixtures where practical; do not trigger full training, dataset retrieval or external services as part of general CI.

## Pull requests

- Explain the intended change and the checks actually run, including limitations.
- Add or update focused tests for behavior changes, and keep documentation consistent with the implementation.
- For experiments, report configurations, seeds, hardware, data splits, and output provenance. Do not submit large generated artifacts or sensitive inputs by default.
- Confirm rights to submitted code, datasets and assets; a contribution does not create new rights in someone else's work.

Open a focused issue for reproducible bugs or proposals. See [SECURITY.md](SECURITY.md) for sensitive reports.
