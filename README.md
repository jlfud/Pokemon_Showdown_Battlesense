# BattleSense for Pokemon Showdown

A Chrome extension and local model server that help during **Gen 8 OU** battles on
[Pokemon Showdown](https://play.pokemonshowdown.com). During each turn it shows:

- **Opponent likely to…** — the five most likely opponent actions (a move or a
  switch), with probabilities, from a learned ranking model.
- **Recommended** — your best action by expected value, plus alternatives with
  their chance to KO and chance your Pokemon faints this turn.

CS 4701, Fall 2026 — Jason Fu (jlf344), Jedi Lertviwatkul (il287),
Sun Kongsonthana (nk577). The original design specification is in
[docs/design-spec.md](docs/design-spec.md).

## How it works

```
Pokemon Showdown tab ──► extension reads battle state ──► POST 127.0.0.1:8765/recommend
                                                                 │
                         panel in the battle ◄── recommendation ◄┤
                                                                 ├─ v2 ranker: P(opponent action)
                                                                 └─ engine: simulate one turn per
                                                                    (your action × opponent action),
                                                                    score positions, weight by P
```

| Part | Code | What it does |
|---|---|---|
| Data | `src/download_data_v2.py`, `src/data/` | Downloads Gen 8 OU replays (ratings 1200–1800) from Hugging Face, turns each turn into one example per player, and splits by battle. |
| Opponent model (v2 ranker) | `src/models/candidates.py`, `train_ranker.py`, `predict_ranker.py` | Lists candidate actions for the opponent and scores each with XGBoost, then normalizes to probabilities. |
| Earlier models | `train_stage1.py`, `train_specific_baselines.py`, `train_logreg.py`, `train_rf.py` | Move-vs-switch classifiers and a two-stage model, kept as baselines. |
| Recommender | `src/recommendation/` | Expected-value engine with a one-turn damage and outcome simulator. Its score weights, plus a "what would a typical player do" prior from the ranker, are fitted to real player choices (`fit_weights.py`). |
| API | `src/api/server.py` | Standard-library HTTP server the extension calls. |
| Extension | `extension/` | Reads the battle from the Showdown client and draws the panel. See [extension/README.md](extension/README.md). |
| Evaluation | `src/evaluation/` | Validation and final test-set evaluation. |

## Setup

Requires Python 3.12+ and Chrome. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-clean.txt
```

Data and trained models are not in Git (they are large and can be regenerated).
Build them once, in this order:

```bash
python -m src.download_data_v2 --target-count 10000   # data/raw/, about 100 MB
python -m src.data.prepare_dataset                    # data/processed/ train/val/test splits
python -m src.models.train_ranker                     # models/v2_ranker_* (needed by the server)
python -m src.recommendation.fit_weights              # models/recommender_weights.json, about 2 minutes
```

Without `recommender_weights.json` the server still runs, using the original
hand-set weights and no player-choice prior.

`prepare_dataset` must be re-run whenever the parser changes; training on stale
processed data fails with a `KeyError` for the missing column.

To reproduce the comparison models as well:

```bash
python -m src.models.train_stage1
python -m src.models.train_specific_baselines
python -m src.models.train_logreg
python -m src.models.train_rf
```

## Running the extension

1. Start the API server and leave it running:

   ```bash
   python -m src.api.server        # http://127.0.0.1:8765
   ```

   Add `--log-file logs/recommendations.jsonl` to save every state and
   recommendation for later review (`logs/` is ignored by Git).

2. In Chrome, open `chrome://extensions`, turn on **Developer mode**, click
   **Load unpacked**, and choose the `extension/` folder.

3. Start a Gen 8 OU battle on <https://play.pokemonshowdown.com>. The panel sits in
   the bottom-right corner. It reads "Team preview" until turn 1 starts.

To try the engine without a battle:

```bash
python -m src.recommendation.engine examples/recommend_state.json
```

## Results

Final numbers on the held-out **test split** (1,578 battles, 80,955 decisions),
evaluated once after development stopped. Validation numbers from the same models
are within about one point of each other throughout. Full output:
[results/metrics/test_evaluation.json](results/metrics/test_evaluation.json).

**Move or switch?**

| Model | Accuracy | Balanced accuracy | Switch recall |
|---|---:|---:|---:|
| Always "move" | 73.7% | 50.0% | 0.0% |
| XGBoost (Stage 1) | **77.4%** | 67.9% | 47.9% |
| Logistic regression | 69.0% | **69.5%** | **70.6%** |
| Random forest | 69.1% | 69.1% | 69.0% |

**Which action will the opponent take?**

| Model | Top-1 | Top-3 |
|---|---:|---:|
| Two-stage (Stage 1 + frequency baseline) | 26.7% | 59.6% |
| **v2 ranker** (used by the extension) | **40.0%** | **71.0%** |
| — moves only | 47.4% | 77.2% |
| — switches only | 19.1% | 53.6% |

The ranker improves as a battle goes on (36.6% top-1 in turns 1–10, 42–43% after
turn 20) as more of the opponent's moves are revealed. Its most important
features are whether a move has already been revealed, the move's type matchup,
and whether a hazard it would set is already up.

**How often does the recommendation match what the player actually did?**
(2,000 sampled test decisions)

| Method | Top-1 | Top-3 |
|---|---:|---:|
| Random legal action | 16.1% | 49.4% |
| Always the strongest attack | 42.6% | 76.2% |
| **Expected-value engine** (hand-set weights) | **44.1%** | **79.0%** |
| v2 ranker applied to the player's own side | 49.9% | 83.8% |

Matching real players is a proxy, not a measure of good play.

**After the test evaluation: fitted weights.** The extension now ranks actions by
the engine's expected value with fitted weights plus a prior of what a typical
player would pick. On validation battles held out from fitting (4,000 decisions,
[results/metrics/recommender_weights_fit.json](results/metrics/recommender_weights_fit.json)):

| Weights | Top-1 | Top-3 |
|---|---:|---:|
| Hand-set (as in the test table above) | 42.4% | 77.9% |
| Fitted, engine only | 44.9% | 79.4% |
| **Fitted, engine + player prior** (used by the extension) | **52.4%** | **85.2%** |
| Player prior alone | 51.8% | 84.9% |

Almost all of the gain comes from the prior: the engine adds about half a point
on top of imitating typical play. These are validation numbers; the test split
has already been used and was not re-run.

## Limitations

- Switch prediction is the weak spot (19% top-1): the model often knows a switch
  is coming but not to which Pokemon.
- The engine looks one turn ahead and beats "always use the strongest attack" by
  only 1.5 points, about the size of the sampling noise.
- Training data is 10,000 Gen 8 OU battles from players rated 1200–1800; other
  formats and much higher ratings may behave differently.
- Your own team comes from Showdown exactly; the opponent's comes only from what
  has been revealed, so early-battle predictions rely on usage frequencies.

## Tests

```bash
python -m pytest -q tests                 # Python, about 5 minutes (trains small models)
node --test tests/extension/*.test.js     # extension state conversion
```

The Python tests need `data/processed/` from the setup steps.

## Repository layout

```
src/
  data/            parsing, Pokedex/move data, dataset splits
  models/          ranker, baselines, classifiers
  recommendation/  expected-value engine and turn simulator
  api/             local HTTP server for the extension
  evaluation/      validation and test-set evaluation
extension/         Chrome extension (Manifest V3)
examples/          sample battle states
results/metrics/   saved evaluation results
docs/              original design specification
tests/             Python and extension tests
```
