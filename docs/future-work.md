# Future work

Findings from live battles and development that are not acted on yet, with the
evidence behind each. Newest first.

## The recommender mostly imitates typical players

**Seen in a live battle (2026-12-07).** Tapu Fini vs Weavile, turn 2. The
ranker predicted a switch to Melmetal (45%), which happened. The panel still
recommended Draining Kiss.

| Option | Engine value | If Melmetal switches in | Typical players pick it | Final score |
|---|---:|---:|---:|---:|
| Draining Kiss | 0.26 | 0.03 | 42% | **−1.17** |
| Calm Mind | **0.69** | **0.71** | 22% | −1.82 |

The final score is the engine's expected value plus `prior × log P(typical
player picks it)`, with the fitted `prior` weight at about 1.67. That term gave
Draining Kiss about 1.08, more than Calm Mind's 0.44 lead in engine value.

The cause is structural: `fit_weights` fits the weights to *match what players
chose*, so the player-choice prior ends up dominant. On validation, the prior
alone agrees with players 54.55% of the time and the full recommender 54.65%.
The engine only decides close calls.

Options, smallest first:

1. **Show both picks in the panel:** the engine's pick and the typical-player
   pick, each with its reasoning, so disagreements are visible.
2. **Weaken the prior:** a lower fixed weight, or use it only to break
   near-ties. This will lower agreement with players.
3. **Fit the weights to winning, not to player choices.** This is the real fix.
   Ideas: learn a value function from replay outcomes (who won, from each
   turn's state), then fit the engine's component weights so position values
   predict the eventual winner, or score recommendations by the win rate of
   players who made that choice. Needs care: stronger players both win more
   and choose differently, so control for rating.

## Unusual sets (e.g. physical Bulk Up Thundurus-Therian)

**Seen in a live battle (2026-12-07).** The engine sent Heatran in against a
+2 Attack Thundurus-Therian with unrevealed moves; Brick Break took it to 10%.
The ranker only considers revealed moves plus each species' usual moves, and
Bulk Up, Brick Break and Fly never appear in Thundurus-Therian's training data.

`src/recommendation/unseen_moves.py` now adds a measured chance of an
unrevealed attack (higher after an off-meta reveal), but it spreads that
chance across types by how often each appears. It changed no recommendation in
that battle. Catching this case would need set inference: a physical setup
move implies physical attacks, and likely coverage for the Pokemon's checks.
Too few unusual sets exist in the data to learn this, so it would be a
hand-written rule.

## Lead recommendation at team preview (on hold)

Requested: before the battle, recommend which Pokemon to lead with. Sketch:

- Measure how often each species leads, per team, from the replay logs (the
  first `|switch|` per side before `|turn|1`), on the training split.
- Predict the opponent's lead from those rates over their previewed team.
- Score each of the player's six against each likely opposing lead with the
  engine (value of turn 1 with the best move), weighted by the lead
  probabilities, plus the player's own lead rate as a prior.
- Check agreement with real leads on validation; then add a `/lead` endpoint,
  build the state from `request.side.pokemon` and `battle.farSide.pokemon` when
  `request.teamPreview` is set, and show it in the panel.

## Smaller gaps

- **History after a U-turn:** when Showdown asks for a switch-in partway through
  a turn, the extension's history already counts that turn's U-turn. Training
  rows always take history at the start of a turn.
- **Form names in history:** the extension keys `times_entered` and
  `previous_active` by the displayed form; the parser maps a few forms to the
  team-preview name (e.g. Urshifu). Those few can differ between training and
  live play.
