# jurebes

Text classification on scikit-learn: an intent classifier, a registry of baselines, a benchmark harness,
slot taggers, dataset loaders, a command line and an OVOS pipeline plugin.

## Map

| Path | Content |
| :--- | :--- |
| `jurebes/core.py` | `IntentClassifier`. |
| `jurebes/baselines.py`, `featurizers.py` | Baseline registry and featurizers. |
| `jurebes/benchmark/` | Benchmark harness. |
| `jurebes/search/` | Hyperparameter search. |
| `jurebes/slots/` | Slot taggers. |
| `jurebes/datasets/` | Dataset loaders. |
| `jurebes/active_learning/`, `semi_supervised/` | Label selection and semi-supervised methods. |
| `jurebes/opm.py` | `JurebesPipeline`, the OVOS plugin. |
| `jurebes/cli.py` | The `jurebes` command. |
| `test/` | Pytest tests. `test/end2end/` needs the `e2e` extra. |
| `examples/` | Scripts and benchmark reports. |
| `docs/` | Documentation. `docs/index.md` lists the pages. |

## Setup and test

```bash
uv venv
uv pip install --prerelease=allow -e ".[test]"
.venv/bin/pytest test
```

## Rules

- Branch from `dev` and open the pull request against `dev`.
- Do not edit `jurebes/version.py` or `CHANGELOG.md`.
- Optional features use the extras in `pyproject.toml`. `import jurebes` must work without them.
