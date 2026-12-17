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
  with no modelling choices made from either run. The final evaluation
  (2026-12-16) scored the 6,689 test battles that are new in the 50k download
  (the 757 already scored were left out), once, with the models the extension
  runs. The recommender ablation (engine alone, hand-set, prior alone) was
  planned before the final numbers existed and scores the same 4,000 decisions.
- **Statistics:** 95% intervals resample whole battles (decisions within a
  battle are correlated); pairs get McNemar's exact test on the same decisions
  plus a battle-bootstrap interval of the difference
  (`results/final/metrics/recommender_ablation_test.json`).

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
  "what would a typical player do", added as `prior × log P`. On the final
  test decisions it raises the fitted engine from 45.6% to 56.0% top-1
  (+10.4 points, 8.8–12.1), but see the flaw below.
- **Unseen opponent moves:** a measured chance that the opponent uses a move
  outside the ranker's candidates (5.8% with no moves revealed; 19.4% after
  one off-meta move is revealed), simulated as a mix of stand-in attacks.

### Lead recommendation (team preview)

- **Lead rates** from the training replays: how often each species leads when
  it is on a team, smoothed towards 1/6 with 6 pseudo-teams. The opponent's
  lead distribution is the rates over their six, normalised. *Why:* at team
  preview only species are known; usage is the only signal.
- **Matchup value:** for each of the player's six against each opposing lead,
  the engine evaluates turn 1 and takes the best move's expected value,
  averaged over the opponent's lead distribution (36 evaluations, about 0.5 s).
- **Score = value + prior × log(lead rate)**, the same form as in battle, with
  `prior` fitted on validation by top-1 agreement with real leads.
- **Validation** (`results/metrics/lead_fit_validation.json`): lead rates alone
  pick the real lead 34.2% top-1 / 54.9% top-2 on 14,976 validation teams
  (uniform: 16.7% / 33.3%). On 800 sides (400 battles, ±3.3 points at 95%),
  the engine alone matches 24.6% (top-2 41.9%), the prior alone 35.4%, and the
  fitted combination (prior = 10, the top of the grid) 35.5%. (An earlier fit
  with the 10% ranker gave 20.8% / 35.4% / 35.3% at prior 5.0.) The player's moves come from what
  they used in the replay, so the engine sees partial movesets there.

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
| The recommender mostly imitates typical players. On the final test (4,000 decisions) the prior alone agrees with players 55.8% of the time vs 56.0% for the full recommender (+0.3 points, −0.3 to +0.9, McNemar p = 0.42). Live example: the ranker correctly predicted a switch to Melmetal, the engine preferred Calm Mind (0.69 vs 0.26), but the prior made Draining Kiss the top pick | A live battle | Open; options in future-work.md (show both picks; fit to winning) | `docs/future-work.md` |
| Off-meta sets are invisible: the engine sent Heatran in against a +2 Attack Thundurus-Therian whose Brick Break had never been seen; Bulk Up, Brick Break and Fly never appear in its training data | A live battle | Partly addressed by the unseen-move estimate, which changed no recommendation in that battle | `docs/future-work.md` |
| Matching players is a proxy, not good play, and the engine barely beats a simple heuristic: on the final test the fitted engine beats "always use the strongest attack" by 1.6 points (0.1–3.2, p = 0.047), the hand-set engine not at all (−1.2, p = 0.15); on decisions where the player attacked, strongest attack wins by 2.2–7.0 points | Offline evaluation | Open: needs an outcome-based measure | `results/final/metrics/recommender_ablation_test.json` |
| The interim test said the hand-set engine beat the ranker on decisions where the player switched (20.2% vs 12.7%); on the final test the ranker is ahead (26.8% vs 19.5%, p < 10⁻⁴), because the final ranker has the switch-target features. The engine recommends a switch 14.9% of the time vs 23.1% for players | Final test | Noted: the interim switch comparison is out of date | `results/final/metrics/recommender_ablation_test.json` |
| Switch-target prediction is the weak spot: the model often knows a switch is coming but not to which Pokemon (18.4% top-1 on switches before the new features) | Evaluation breakdown by action type | Improved to about 24.8% with new features (10% ranker); 26.4% on the final test | Ablation tables above |
| After the weights were fitted, the offline evaluator still scored the engine with the original hand-set weights | Code review while adding the unseen-move estimate | Fixed before the final test run | `src/evaluation/evaluate_recommender.py` |
| Rare species have little data (e.g. 121 Thundurus-Therian move decisions in 50k battles), so their predictions lean on global frequencies | Investigating the Heatran recommendation | Open: inherent in the data | — |
| The lead recommender adds nothing over lead rates: the engine alone barely beats random (20.8% vs 16.7% top-1, ±2.8 points), and the fitted prior (5.0) makes the pick almost exactly the most common lead (35.3% vs 35.4% for rates alone) | Fitting the lead prior on validation | Open: same issue as in battle, stronger; a one-turn lookahead says little about a lead's value over a game | `results/metrics/lead_fit_validation.json` |
| The panel stalled after both active Pokemon fainted: the Showdown client empties a fainted Pokemon's slot, so the extension found no opponent and sent nothing ("Battle has not started"); the engine would also have predicted moves from a fainted opponent | A live battle | Fixed: the fainted Pokemon stays as a 0-HP active and the engine predicts only its replacement | `tests/extension/state.test.js`, `tests/test_recommendation.py` |
| The panel froze on "Thinking…" after the extension was reloaded without refreshing the tab | A live session | Fixed: the panel now asks for a refresh | `extension/content.js` |
| Minor train/serve gaps: history mid-turn after a U-turn; form names (e.g. Urshifu) in history | Reviewing the history port | Open, small | `docs/future-work.md` |
