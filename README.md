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

These steps build small models quickly from 4,796 battles. The final models
(see Results) use the 50,000-battle download and take about two hours, mostly
training the ranker (peak memory about 6 GB):

```bash
python -m src.download_data_v2 --target-count 50000 --output-dir data/raw_50k
python -m src.data.prepare_dataset --input data/raw_50k/gen8ou_battles.jsonl --output-dir data/processed_50k_hist
python -m src.models.train_ranker --data-dir data/processed_50k_hist --train-fraction 0.6 --max-trees 4000
python -m src.recommendation.unseen_moves --data data/processed_50k_hist/val.jsonl
python -m src.recommendation.fit_weights --data data/processed_50k_hist/val.jsonl --fit-sample 10000 --check-sample 4000
python -m src.recommendation.leads build && python -m src.recommendation.leads fit --battles 400
# Once, at the end (leaves out battles the interim run already scored):
python -m src.evaluation.evaluate_test --data-dir data/processed_50k_hist \
    --exclude-battles data/processed/test.jsonl --results-dir results/final --recommender-sample 4000
# Recommender ablation with per-decision results, paired tests and battle-clustered intervals,
# on the same 4,000 decisions (<filtered test.jsonl>: the test split without those battles):
python -m src.evaluation.ablation_test --data <filtered test.jsonl> --sample 4000 \
    --output results/final/metrics/recommender_ablation_test.json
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

**Final evaluation:** 6,689 held-out test battles from the 50,000-battle
download that no earlier evaluation had seen. Models are the ones the extension
runs: the v2 ranker trained on 60% of the 35,063 training battles, with weights,
unseen-move rates and the lead prior refit on validation. Full output:
[results/final/metrics/test_evaluation.json](results/final/metrics/test_evaluation.json)
and, for the recommender, per-decision results with paired tests in
[results/final/metrics/recommender_ablation_test.json](results/final/metrics/recommender_ablation_test.json).
Validation numbers from the same models are within about one point throughout.

The test split was used once. An interim test run (757 battles, models trained
on the 4,796-battle download) is kept for reference in
[results/metrics/test_evaluation.json](results/metrics/test_evaluation.json); those
battles were left out of the final run. The raw download repeats replays; one
copy of each battle is kept, and splits are by battle ID, so no battle is in two
splits.

**Move or switch?** (321k test decisions; these baselines were trained on the
4,796-battle download)

| Model | Accuracy | Balanced accuracy | Switch recall |
|---|---:|---:|---:|
| Always "move" | 76.2% | 50.0% | 0.0% |
| XGBoost (Stage 1) | **77.0%** | 65.2% | 42.6% |
| Logistic regression | 70.3% | 68.3% | 64.5% |
| Random forest | 68.6% | **68.9%** | **69.6%** |

**Which action will the opponent take?**

| Model | Top-1 | Top-3 |
|---|---:|---:|
| Two-stage (Stage 1 + frequency baseline) | 22.8% | 53.2% |
| **v2 ranker** (used by the extension) | **44.6%** | **74.7%** |
| — moves only | 50.3% | |
| — switches only | 26.4% | |

The final ranker stopped at 3,996 of its 4,000-tree limit, so more trees might
help slightly. Its most important features are whether a move has already been
revealed, the move's type matchup, and whether a hazard it would set is already up.

**How often does the recommendation match what the player actually did?**
4,000 sampled test decisions from 2,833 battles. Intervals are 95% and resample
whole battles, since decisions from one battle are correlated.

| Method | Top-1 | Top-3 |
|---|---:|---:|
| Random legal action | 17.6% (16.4–18.7) | 50.7% |
| Always the strongest attack | 44.0% (42.5–45.6) | 77.9% |
| Engine, hand-set weights | 42.9% (41.4–44.3) | 77.0% |
| Engine, fitted weights | 45.6% (44.1–47.1) | 79.1% |
| Player-choice prior alone (the ranker on the player's side) | 55.8% (54.3–57.3) | 89.4% |
| **Engine + prior, fitted** (used by the extension) | **56.0%** (54.6–57.6) | **89.6%** |

Paired comparisons on the same decisions (difference in top-1, battle-bootstrap
interval, McNemar exact p):

- Engine + prior vs prior alone: +0.3 points (−0.3 to +0.9), p = 0.42. The engine
  adds nothing measurable to imitating typical play.
- Prior added to the fitted engine: +10.4 points (8.8 to 12.1), p < 10⁻³⁰.
- Fitted engine vs strongest attack: +1.6 points (0.1 to 3.2), p = 0.047.
  Hand-set engine vs strongest attack: −1.2 points (−2.7 to +0.3), p = 0.15.
- When the player attacked (3,077 decisions), strongest attack beat the hand-set
  engine by 7.0 points (5.3 to 8.9) and the fitted engine by 2.2 (0.4 to 4.1).
- When the player switched (923 decisions), the engine was far ahead of strongest
  attack (19.5% vs 1.1%) but not of random (16.8%; +2.7, −0.9 to +6.1), and the
  prior matched 26.8%.
- The extension recommends a switch 14.9% of the time; players switched 23.1%.

Matching real players is a proxy, not a measure of good play, and the weights
were fitted to match players.

**Lead recommendation** (team preview; validation, not test;
[results/metrics/lead_fit_validation.json](results/metrics/lead_fit_validation.json)).
How often the top pick is the lead the player actually chose:

| Method | Top-1 | Top-2 |
|---|---:|---:|
| Random | 16.7% | 33.3% |
| Engine only (best turn-1 move value) | 24.6% | 41.9% |
| Lead rates only | 35.4% | — |
| **Engine + lead-rate prior** (used by the extension) | **35.5%** | **55.8%** |

800 sides from 400 validation battles (±3.3 points at 95%); lead rates alone on
all 14,976 validation teams: 34.2% top-1, 54.9% top-2. The fitted prior weight
(10, the top of the grid) makes the pick in practice the most common lead for
that team; the engine adds nothing measurable.

## Limitations

- Switch prediction is the weak spot (26% top-1): the model often knows a switch
  is coming but not to which Pokemon.
- The engine looks one turn ahead. With fitted weights it beats "always use the
  strongest attack" by only 1.6 points, and the recommender agrees with players
  no more often than the player-choice prior alone.
- Training data is Gen 8 OU battles from players rated 1200–1800; other formats
  and much higher ratings may behave differently.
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
