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
| Recommender | `src/recommendation/` | Expected-value engine with a one-turn damage and outcome simulator. Its score weights, plus a "what would a typical player do" prior from the ranker, are fitted to real player choices (`fit_weights.py`). It also allows for an opponent move the ranker never considered, at a rate measured from real battles (`unseen_moves.py`). |
| Lead recommender | `src/recommendation/leads.py` | At team preview, ranks the player's six leads: each one's best turn-1 move against the opponent's likely leads (lead rates from training replays), plus a "typical lead" prior. |
| API | `src/api/server.py` | Standard-library HTTP server the extension calls (`/recommend`, `/lead`). |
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
python -m src.download_data_v2 --target-count 10000   # data/raw/, about 100 MB (4,796 unique battles)
python -m src.data.prepare_dataset                    # data/processed/ train/val/test splits
python -m src.models.train_ranker                     # models/v2_ranker_* (needed by the server)
python -m src.recommendation.unseen_moves             # models/unseen_moves.json, about 10 seconds
python -m src.recommendation.fit_weights              # models/recommender_weights.json, about 2 minutes
python -m src.recommendation.leads build --raw data/raw/gen8ou_battles.jsonl   # models/lead_model.json, lead rates
python -m src.recommendation.leads fit --raw data/raw/gen8ou_battles.jsonl     # lead prior weight, about 7 minutes
```

Without `lead_model.json` the server still runs, but `/lead` (the team-preview
lead recommendation) is off. Re-run `leads fit` after refitting the weights.

Without `recommender_weights.json` the server still runs, using the original
hand-set weights and no player-choice prior. Without `unseen_moves.json` the
engine assumes the opponent only uses moves the ranker considered.

Whenever the ranker is retrained, re-run the last two steps in order:
`unseen_moves` measures how often opponents use moves outside the ranker's
candidates, and the weights are fitted on engine output that includes it.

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
   the bottom-right corner. At team preview it recommends a lead and shows the
   opponent's likely leads; from turn 1 it recommends moves.

To try the engine without a battle:

```bash
python -m src.recommendation.engine examples/recommend_state.json
curl -s -X POST --data @examples/lead_state.json http://127.0.0.1:8765/lead   # with the server running
```

## Results

Numbers on the held-out **test split** (757 battles, 39,013 decisions).
Validation numbers from the same models are within about one point throughout.
Full output: [results/metrics/test_evaluation.json](results/metrics/test_evaluation.json).

The raw download repeats about half of its replays verbatim. The first test
evaluation counted those copies (reporting 1,578 battles); duplicates never
crossed splits, so there was no leakage. After removing them, every model was
retrained and the test split scored a second time. Results moved by less than
one point. No modelling choices were made from either test run.

**Move or switch?**

| Model | Accuracy | Balanced accuracy | Switch recall |
|---|---:|---:|---:|
| Always "move" | 73.7% | 50.0% | 0.0% |
| XGBoost (Stage 1) | **77.4%** | 67.9% | 48.0% |
| Logistic regression | 69.0% | **69.5%** | **70.6%** |
| Random forest | 68.8% | 69.0% | 69.4% |

**Which action will the opponent take?**

| Model | Top-1 | Top-3 |
|---|---:|---:|
| Two-stage (Stage 1 + frequency baseline) | 26.6% | 59.5% |
| **v2 ranker** (used by the extension) | **40.2%** | **71.2%** |
| — moves only | 47.6% | 77.4% |
| — switches only | 19.4% | 53.8% |

The ranker improves as a battle goes on (36.8% top-1 in turns 1–10, about 43% after
turn 20) as more of the opponent's moves are revealed. Its most important
features are whether a move has already been revealed, the move's type matchup,
and whether a hazard it would set is already up.

**How often does the recommendation match what the player actually did?**
(2,000 sampled test decisions)

| Method | Top-1 | Top-3 |
|---|---:|---:|
| Random legal action | 16.8% | 49.9% |
| Always the strongest attack | 41.8% | 75.2% |
| **Expected-value engine** (hand-set weights) | **43.7%** | **79.1%** |
| v2 ranker applied to the player's own side | 50.3% | 85.2% |

Matching real players is a proxy, not a measure of good play.

**After the test evaluation: fitted weights.** The extension now ranks actions by
the engine's expected value with fitted weights plus a prior of what a typical
player would pick. On validation battles held out from fitting (4,000 decisions,
[results/metrics/recommender_weights_fit.json](results/metrics/recommender_weights_fit.json)):

| Weights | Top-1 | Top-3 |
|---|---:|---:|
| Hand-set (as in the test table above) | 43.7% | 78.6% |
| Fitted, engine only | 45.2% | 79.8% |
| **Fitted, engine + player prior** (used by the extension) | **52.8%** | **86.2%** |
| Player prior alone | 51.5% | 86.0% |

Almost all of the gain comes from the prior: the engine adds about one point on
top of imitating typical play. These are validation numbers; the fitted weights
were not scored on the test split.

**Lead recommendation** (team preview; validation, not test;
[results/metrics/lead_fit_validation.json](results/metrics/lead_fit_validation.json)).
How often the top pick is the lead the player actually chose:

| Method | Top-1 | Top-2 |
|---|---:|---:|
| Random | 16.7% | 33.3% |
| Engine only (best turn-1 move value) | 20.8% | 38.5% |
| Lead rates only | 35.4% | — |
| **Engine + lead-rate prior** (used by the extension) | **35.3%** | **56.0%** |

800 sides from 400 validation battles (±3.3 points at 95%); lead rates alone on
all 14,976 validation teams: 34.2% top-1, 54.9% top-2. The pick is in practice
the most common lead for that team; the engine adds nothing measurable.

## Limitations

- Switch prediction is the weak spot (19% top-1): the model often knows a switch
  is coming but not to which Pokemon.
- The engine looks one turn ahead and beats "always use the strongest attack" by
  only about 2 points, about the size of the sampling noise.
- Training data is 4,796 Gen 8 OU battles from players rated 1200–1800; other
  formats and much higher ratings may behave differently.
- Your own team comes from Showdown exactly; the opponent's comes only from what
  has been revealed, so early-battle predictions rely on usage frequencies.

Open issues and ideas, with the evidence for each, are in
[docs/future-work.md](docs/future-work.md).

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
docs/              original design specification, future work
tests/             Python and extension tests
```
