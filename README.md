# JEPA Robotics Benchmark Harness

A research harness for comparing model-free reinforcement learning against JEPA-style predictive world models on goal-conditioned robotics tasks. The maintained path covers state-based Fetch reaching/pushing; deterministic ToyGoal smoke runs validate the pipeline without a full robotics campaign.

**Status:** scaffold ready, full experimental results pending. Existing reports validate the pipeline, not a claim of improved sample efficiency.

[Technical design and experiment guide](docs/experiment-guide.md) · [Specification](SPEC.md) · [Contributing](CONTRIBUTING.md)

## Quick start

Use Python 3.11–3.12 with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gustavorubim/jepa-benchmark.git
cd jepa-benchmark
uv sync
uv run python -m jepa_robotics.cli.run_suite \
  --mode iteration \
  --phases phase1_fetch_reach \
  --max-parallel 2 \
  --smoke-test
```

The smoke path has a tiny CPU budget. For individual stages, real Fetch experiments, setup troubleshooting and matched compute protocols, use the [experiment guide](docs/experiment-guide.md#experiment-suites-and-runtime-tiers).

## What is compared

| Approach | Role |
| --- | --- |
| SAC / SAC+HER and other configured RL baselines | Model-free reference |
| State JEPA | Predictive latent representation |
| Autoencoder | Representation-learning comparison |
| JEPA-MPC / JEPA-pretrained SAC | Downstream policy/controller experiments |

The experiment guide preserves the pipeline diagrams, suite definitions, dataset and model configurations, performance measurement and reporting instructions. Do not interpret smoke-scale results as evidence of real-world robot performance.

## Project layout

- [src/jepa_robotics/](src/jepa_robotics/): implementation and CLI entry points.
- [configs/](configs/): experiment, JEPA, model and suite definitions.
- [scripts/](scripts/): end-to-end experiment workflows and quality gates.
- [tests/](tests/): unit and deterministic smoke tests.
- [docs/experiment-guide.md](docs/experiment-guide.md): full reference and troubleshooting.

## Validation

The [Quality Gate workflow](.github/workflows/quality-gate.yml) runs Ruff lint/format, pytest with the existing 90% coverage gate, and mypy.

```bash
uv sync --all-extras --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=src/jepa_robotics --cov-report=term-missing --cov-fail-under=90
uv run mypy src tests
```

No repository-wide license is declared; consult rights holders and dependency/dataset terms before redistribution or reuse.
