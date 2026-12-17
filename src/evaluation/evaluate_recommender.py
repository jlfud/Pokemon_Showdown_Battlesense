"""Offline evaluation of the expected-value recommender against real player choices.

For a sample of validation decisions, rebuild the battle state from the deciding
player's point of view, ask the recommender for a ranked list of actions, and
measure how often the player's actual action is the top pick (top-1) or in the
top 3.  Agreement with human players is a proxy, not a measure of optimal play,
so the script also reports simple baselines on the same decisions:

- random:            uniform over the legal actions
- strongest_attack:  always the move with the highest expected damage
- ranker_as_player:  the v2 opponent-ranker applied to the player's own side

The player's own moveset is every move that Pokemon used in the battle (players
know their own sets; the replay only shows the moves that were used).

    python -m src.evaluation.evaluate_recommender --sample 2000
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.models.predict_ranker import RankerPredictor
from src.recommendation.engine import (
    HISTORY_FIELDS,
    WEIGHTS_FILE,
    Recommender,
    ScoreWeights,
    player_actions,
    player_choice_view,
)
from src.recommendation.unseen_moves import load_if_present
from src.recommendation.outcomes import Mon, damage_fraction


BOOSTS = ("atk", "def", "spa", "spd", "spe")
HAZARDS = ("stealth_rock", "spikes", "toxic_spikes", "sticky_web")


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def movesets(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[str]]:
    """Every move each Pokemon used (or revealed) during its battle."""
    used: dict[tuple[str, str, str], dict[str, None]] = defaultdict(dict)
    for row in rows:
        key = (row["battle_id"], row["actor_side"], row["active_species"])
        for move in row["active_revealed_moves"]:
            used[key][move] = None
        if row["label_action_type"] == "move":
            used[key][row["label_target"]] = None
    return {key: list(moves) for key, moves in used.items()}


def _history(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """The engine's per-side ``history`` block from one decision row, if the row has history fields."""
    if row is None or "active_turns_in" not in row:
        return None
    return {name: row[name] for name in HISTORY_FIELDS if name in row}


def build_state(
    row: dict[str, Any],
    foe_row: dict[str, Any] | None,
    sets: dict[tuple[str, str, str], list[str]],
) -> dict[str, Any]:
    """Player-perspective state (engine schema) for one validation decision."""
    side, battle = row["actor_side"], row["battle_id"]
    foe_side = "p2" if side == "p1" else "p1"
    player_bench = [
        {
            "species": species,
            "hp": row["bench_hp"].get(species, 1.0),
            "status": row["bench_status"].get(species, "none"),
            "moves": sets.get((battle, side, species), []),
        }
        for species in row["available_switches"]
    ]
    if foe_row is not None:
        foe_bench = [
            {
                "species": species,
                "hp": foe_row["bench_hp"].get(species, 1.0),
                "status": foe_row["bench_status"].get(species, "none"),
            }
            for species in foe_row["available_switches"]
        ]
        foe_last_move = foe_row["active_last_move"]
    else:
        # No decision row for the opponent this turn: assume the rest of the team is healthy.
        others = [s for s in row["opponent_team_species"] if s != row["opponent_species"]]
        foe_bench = [{"species": s, "hp": 1.0, "status": "none"} for s in others[: row["opponent_remaining"] - 1]]
        foe_last_move = "none"
    state = {
        "turn_number": row["turn_number"],
        "weather": row["weather"],
        "terrain": row["terrain"],
        "player": {
            "active": {
                "species": row["active_species"],
                "hp": row["active_hp"],
                "status": row["active_status"],
                "boosts": {stat: row[f"active_{stat}_boost"] for stat in BOOSTS},
                "moves": sets.get((battle, side, row["active_species"]), []),
                "revealed_moves": row["active_revealed_moves"],
            },
            "bench": player_bench,
            "side_conditions": {name: row[f"own_{name}"] for name in HAZARDS},
        },
        "opponent": {
            "active": {
                "species": row["opponent_species"],
                "hp": row["opponent_hp"],
                "status": row["opponent_status"],
                "boosts": {stat: row[f"opponent_{stat}_boost"] for stat in BOOSTS},
                "last_move": foe_last_move,
                "revealed_moves": row["opponent_revealed_moves"],
            },
            "bench": foe_bench,
            "side_conditions": {name: row[f"opponent_{name}"] for name in HAZARDS},
        },
        "_foe_side": foe_side,
    }
    player_history = _history(row)
    if player_history is not None:
        state["player"]["history"] = player_history
        foe_history = _history(foe_row) or {
            # No foe row this turn: its last action is still known from ours.
            "last_action_type": row.get("opponent_last_action_type", "none"),
            "last_action_target": row.get("opponent_last_action_target", "none"),
        }
        state["opponent"]["history"] = foe_history
    return state


def _strongest_attack(state: dict[str, Any]) -> list[tuple[str, str]]:
    me = Mon.from_dict(state["player"]["active"])
    foe = Mon.from_dict(state["opponent"]["active"])
    moves = state["player"]["active"]["moves"]
    ranked = sorted(moves, key=lambda move: damage_fraction(me, foe, move, state["weather"]), reverse=True)
    return [("move", move) for move in ranked]


def _ranker_as_player(state: dict[str, Any], ranker: RankerPredictor) -> list[tuple[str, str]]:
    # The ranker "predicts" the player, i.e. imitates typical play.
    predictions = ranker.predict(player_choice_view(state), top_k=1000)
    return [(p["action_type"], p["target"]) for p in predictions]


def sample_decisions(
    rows: list[dict[str, Any]], sample: int, seed: int
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], tuple[str, str]]], random.Random, int]:
    """The decisions ``evaluate`` scores: (row, state, actual action), the random generator
    in the state ``evaluate`` continues from, and the number of eligible decisions."""
    sets = movesets(rows)
    index = {(r["battle_id"], r["actor_side"], r["turn_number"]): r for r in rows}
    rng = random.Random(seed)
    # Only decisions where the player's actual choice is a legal action we can represent.
    candidates = []
    for row in rows:
        foe_side = "p2" if row["actor_side"] == "p1" else "p1"
        state = build_state(row, index.get((row["battle_id"], foe_side, row["turn_number"])), sets)
        actual = (row["label_action_type"], row["label_target"])
        if actual in player_actions(state) and len(player_actions(state)) > 1:
            candidates.append((row, state, actual))
    picked = rng.sample(candidates, min(sample, len(candidates)))
    return picked, rng, len(candidates)


def evaluate(rows: list[dict[str, Any]], sample: int, seed: int, model_dir: Path) -> dict[str, Any]:
    picked, rng, eligible = sample_decisions(rows, sample, seed)
    ranker = RankerPredictor(model_dir)
    # The engine as served: fitted weights and the unseen-move model, if present.
    weights_path = model_dir / WEIGHTS_FILE
    recommender = Recommender(
        predictor=ranker,
        weights=ScoreWeights.load(weights_path) if weights_path.exists() else None,
        unseen=load_if_present(model_dir),
    )
    methods = ("engine", "random", "strongest_attack", "ranker_as_player")
    hits = {m: {"top1": 0, "top3": 0} for m in methods}
    by_type = {m: defaultdict(lambda: {"n": 0, "top1": 0}) for m in methods}
    high_rated = {m: {"n": 0, "top1": 0} for m in methods}
    engine_switch_rate = 0

    for row, state, actual in picked:
        clean = {k: v for k, v in state.items() if not k.startswith("_")}
        actions = player_actions(clean)
        result = recommender.recommend(clean)
        rankings = {
            "engine": [(r["action_type"], r["target"]) for r in result["recommendations"]],
            "random": rng.sample(actions, len(actions)),
            "strongest_attack": _strongest_attack(clean) + [a for a in actions if a[0] == "switch"],
            "ranker_as_player": [a for a in _ranker_as_player(clean, ranker) if a in actions],
        }
        engine_switch_rate += rankings["engine"][0][0] == "switch"
        for method, ranking in rankings.items():
            top1 = bool(ranking) and ranking[0] == actual
            hits[method]["top1"] += top1
            hits[method]["top3"] += actual in ranking[:3]
            by_type[method][actual[0]]["n"] += 1
            by_type[method][actual[0]]["top1"] += top1
            if (row.get("actor_rating") or 0) >= 1500:
                high_rated[method]["n"] += 1
                high_rated[method]["top1"] += top1

    n = len(picked)
    return {
        "decisions": n,
        "eligible_decisions": eligible,
        "seed": seed,
        "agreement": {
            m: {"top1": round(hits[m]["top1"] / n, 4), "top3": round(hits[m]["top3"] / n, 4)} for m in methods
        },
        "top1_by_actual_action_type": {
            m: {t: round(v["top1"] / v["n"], 4) for t, v in by_type[m].items()} for m in methods
        },
        "top1_rating_1500_plus": {
            m: round(v["top1"] / v["n"], 4) if v["n"] else None for m, v in high_rated.items()
        },
        "high_rated_decisions": high_rated["engine"]["n"],
        "actual_switch_rate": round(sum(a[0] == "switch" for _, _, a in picked) / n, 4),
        "engine_switch_rate": round(engine_switch_rate / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/recommender_validation.json"))
    args = parser.parse_args()
    report = evaluate(load_rows(args.data), args.sample, args.seed, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
