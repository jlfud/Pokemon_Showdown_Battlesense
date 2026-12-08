# BattleSense: notes for Claude Code

A Chrome extension plus a local Python API that recommends moves in Gen 8 OU
battles on Pokemon Showdown. Start with [README.md](README.md) for setup,
results and limitations, [docs/report-notes.md](docs/report-notes.md) for
design choices and flaws found (keep it up to date: it feeds the final
report), and [docs/future-work.md](docs/future-work.md) for open issues.

## Commands

Use the project venv: `.venv/bin/python` (its `bin/` scripts such as `hf` have
broken shebangs, so call modules with `python -m`).

```bash
.venv/bin/python -m pytest -q tests --ignore=tests/test_train_logreg.py --ignore=tests/test_train_rf.py  # fast suite, ~10 s
.venv/bin/python -m pytest -q tests                  # full suite, ~5 min (trains small models)
node --test tests/extension/*.test.js                # extension (a directory argument fails on Node 26)
.venv/bin/python -m src.api.server --log-file logs/recommendations.jsonl   # API for the extension
```

## How the pieces fit

- `src/data/parse_logs.py` turns replay logs into one row per voluntary action.
  `extension/state.js` ports its history rules (`historyFromLog`);
  `tests/test_extension_history.py` checks the two agree. Change both together.
- The v2 ranker (`src/models/candidates.py`, `train_ranker.py`,
  `predict_ranker.py`) selects feature columns by name from the model metadata,
  so older models still load after features are added.
- The recommender (`src/recommendation/engine.py`) simulates one turn per
  (player action × opponent action). Its score is expected value plus
  `prior × log P(typical player picks it)`; the fitted prior dominates (see
  docs/future-work.md).
- After retraining the ranker, run in order:
  `python -m src.recommendation.unseen_moves --data <val.jsonl>` then
  `python -m src.recommendation.fit_weights --data <val.jsonl>`.

## Data and models

- Not in Git: `data/`, `models/*.json`, `models/*.joblib`, `logs/`. Never
  commit them.
- `data/processed*/` must be rebuilt (`python -m src.data.prepare_dataset`)
  whenever the parser changes; stale data fails with a `KeyError`.
- The raw download repeats replays; `prepare_dataset` keeps one copy per battle
  ID. Splits are by hash of battle ID (70/15/15).
- The test split is for the final evaluation only
  (`src/evaluation/evaluate_test.py`). Tune on validation.
