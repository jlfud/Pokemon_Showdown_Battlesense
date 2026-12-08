# Report notes

Raw material for the final report: the design choices we made and why, and the
flaws we found, with the evidence for each. Add to it as the project goes on.
Headline results are in the [README](../README.md#results); open ideas are in
[future-work.md](future-work.md).

## Design choices

### Data

- **Source and scope:** Gen 8 OU replays rated 1200–1800 from Hugging Face.
  First 10,000 replays, then a 50,000-battle download for the final models.
- **One row per deliberate decision.** Each turn gives at most one labelled
  action per player: their voluntary move or switch, with the state at the
  start of the turn. Excluded as labels: forced replacements after a faint,
  switches caused by U-turn/Volt Switch-style pivots, Eject Button/Eject Pack,
  Emergency Exit/Wimp Out, Whirlwind-style drags, and leads.
  *Why:* the model should predict choices, not game mechanics.
- **Splits by battle, not by row** (hash of the battle ID, 70/15/15).
  *Why:* rows from one battle are highly correlated; splitting rows would leak
  a battle into both train and test.
- **Test split used once, at the end.** All tuning used validation. The test
  split was scored a second time only after the duplicate-replay fix (below),
  with no modelling choices made from either run. Final numbers go on the
  ~6,689 test battles that are new in the 50k download, which no model has
  been scored on.

### Opponent model (v2 candidate ranker)

- **Ranking candidates instead of classifying.** The v1 approach predicted
  move-vs-switch, then the specific action (two-stage). v2 lists the
  opponent's candidate actions (revealed moves plus the species' 10 most
  common moves, and each legal switch), scores each with XGBoost, and takes a
  softmax with a fitted temperature. *Why:* one model ranks moves and switches
  on the same scale and can use features of each specific candidate (type
  matchup, damage, hazards). Test top-1 went from 26.6% (two-stage) to 40.2%.
- **Frequency tables built out-of-fold**, so a battle's own actions don't
  inflate its features during training.
- **Features chosen by ablation on validation** (`results/metrics/`).
  Switch-target features, measured at 30% of the 50k training battles:

  | Features | Top-1 | Moves | Switches |
  |---|---:|---:|---:|
  | 49 (before) | 42.17% | 49.75% | 18.36% |
  | + switch-target features (60) | 42.75% | 48.80% | 23.74% |

  History and danger features, at 10% of the training battles:

  | Features | Top-1 | Moves | Switches |
  |---|---:|---:|---:|
  | 60 (reference) | 41.81% | 47.81% | 22.96% |
  | 15 move candidates instead of 10 | 41.88% | 47.85% | 23.14% |
  | + battle history | 42.06% | 47.79% | 24.08% |
  | + history and danger (74) | **42.57%** | **48.21%** | **24.83%** |

  Rejected: 15 move candidates (no real gain, more rows). Note the trade-off
  in the first table: switch-target features cost about one point on moves.
- **History features** (turns the active has been in, each side's last action,
  previous active, times each Pokemon entered, the player's switch rate so
  far). *Why:* switching behaviour depends on what just happened, such as a
  Pokemon that just came in rarely leaves immediately.
- **Danger features** (who outspeeds, best damage each way, KO range).
- **Model files select their feature columns by name**, so older models keep
  loading after features are added.

### Recommender

- **One-turn expected value.** For each legal player action, simulate one
  turn against each predicted opponent action and weight by its probability.
  Positions are scored by HP, Pokemon alive, boosts, status, hazards and
  threat (who can hit whom harder next turn). *Why:* simple, explainable, and
  fast enough to run live (tens of milliseconds).
- **Weights fitted to real player choices** with a conditional-logit model on
  half of the validation battles, checked on the other half.
- **Player-choice prior:** the ranker applied to the player's own side gives
  "what would a typical player do", added as `prior × log P`. It raised
  agreement with players from 45.2% to 52.8% top-1 (4.8k-battle data), but
  see the flaw below.
- **Unseen opponent moves:** a measured chance that the opponent uses a move
  outside the ranker's candidates (5.8% with no moves revealed; 19.4% after
  one off-meta move is revealed), simulated as a mix of stand-in attacks.

### Extension

- **Manifest V3 Chrome extension plus a local Python API** at
  `127.0.0.1:8765`. *Why:* the models stay in Python; nothing leaves the
  machine.
- **State built from the Showdown client's own objects:** the player's team
  from the server request (exact HP and movesets), the opponent's from what
  has been revealed.
- **Battle history recomputed from the client's protocol log** with a
  JavaScript port of the Python parser's rules. A test runs both on the same
  replays and checks they agree field by field. *Why:* avoids train/serve
  skew.

## Flaws found

| Flaw | How we found it | Status | Evidence |
|---|---|---|---|
| The raw download repeats about half its replays verbatim (10,000 lines, 4,796 unique battles) | Counting battle IDs | Fixed: duplicates skipped, all models retrained, test rescored; results moved under one point. No leakage, since copies never crossed splits | `data/README.md`, README Results |
| History features were blank at serve time: the extension sent no history, so the live model saw different inputs than in training | Reviewing which features the extension supplies | Fixed: extension computes history from the battle log; parity test | `tests/test_extension_history.py` |
| The recommender mostly imitates typical players. The prior alone agrees with players 54.55% of the time vs 54.65% for the full recommender. Live example: the ranker correctly predicted a switch to Melmetal, the engine preferred Calm Mind (0.69 vs 0.26), but the prior made Draining Kiss the top pick | A live battle | Open; options in future-work.md (show both picks; fit to winning) | `docs/future-work.md` |
| Off-meta sets are invisible: the engine sent Heatran in against a +2 Attack Thundurus-Therian whose Brick Break had never been seen; Bulk Up, Brick Break and Fly never appear in its training data | A live battle | Partly addressed by the unseen-move estimate, which changed no recommendation in that battle | `docs/future-work.md` |
| Matching players is a proxy, not good play: the engine with hand-set weights beat "always use the strongest attack" by only about 2 points | Offline evaluation | Open: needs an outcome-based measure | README Results |
| Switch-target prediction is the weak spot: the model often knows a switch is coming but not to which Pokemon (18.4% top-1 on switches before the new features) | Evaluation breakdown by action type | Improved to about 24.8% with new features | Ablation tables above |
| After the weights were fitted, the offline evaluator still scored the engine with the original hand-set weights | Code review while adding the unseen-move estimate | Fixed before the final test run | `src/evaluation/evaluate_recommender.py` |
| Rare species have little data (e.g. 121 Thundurus-Therian move decisions in 50k battles), so their predictions lean on global frequencies | Investigating the Heatran recommendation | Open: inherent in the data | — |
| The panel froze on "Thinking…" after the extension was reloaded without refreshing the tab | A live session | Fixed: the panel now asks for a refresh | `extension/content.js` |
| Minor train/serve gaps: history mid-turn after a U-turn; form names (e.g. Urshifu) in history | Reviewing the history port | Open, small | `docs/future-work.md` |
