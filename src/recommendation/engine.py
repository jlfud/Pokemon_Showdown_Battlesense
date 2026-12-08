"""Expected-value action recommendation for the player's next turn.

For every legal player action (each known move of the active Pokemon and each
switch to a living bench Pokemon), the engine simulates one turn against each
likely opponent action, scores the resulting position, and weights the scores
by the opponent-action probabilities from the v2 ranker:

    EV(a) = sum over opponent actions o of P(o) * score(a, o)

Scores are in "Pokemon units": 1.0 is one full-HP Pokemon of material.

Input is a battle state from the player's point of view; see
``examples/recommend_state.json``.  Run with:

    python -m src.recommendation.engine examples/recommend_state.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.data.game_data import base_stats, move_entry
from src.recommendation.outcomes import (
    BOOST_STATS,
    Mon,
    Side,
    damage_fraction,
    effective_stat,
    entry_hazard_damage,
    simulate_turn,
)
from src.recommendation.unseen_moves import UNSEEN_FILE, UnseenMoveModel


# Relative value of each status condition (scaled by ScoreWeights.status).
STATUS_VALUE = {"slp": 0.35, "tox": 0.25, "par": 0.2, "brn": 0.2, "psn": 0.12, "frz": 0.35}
OPPONENT_MOVE_FLOOR = 0.02  # ignore predicted opponent moves below this probability for threat estimates
# Parts of a position's value, each "player minus opponent"; see position_components.
COMPONENTS = ("hp", "alive", "boosts", "status", "hazards", "threat")
WEIGHTS_FILE = "recommender_weights.json"
# Smallest probability the player-choice prior gives an action the ranker does not list.
PRIOR_FLOOR = 1e-3


@dataclass(frozen=True)
class ScoreWeights:
    """Weights on the position components, in units of one full-HP Pokemon (hp = 1).

    ``prior`` weights log P(a typical player picks this action), from the ranker
    applied to the player's own side.  It changes the ranking score only, not
    ``expected_value``.  The defaults are the original hand-set values.
    """

    hp: float = 1.0
    alive: float = 0.5
    boosts: float = 0.06
    status: float = 1.0
    hazards: float = 1.0
    threat: float = 0.25
    prior: float = 0.0

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, name) for name in COMPONENTS])

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoreWeights":
        return cls(**{name: float(data[name]) for name in (*COMPONENTS, "prior") if name in data})

    @classmethod
    def load(cls, path: Path) -> "ScoreWeights":
        with path.open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle)["weights"])


class OpponentPredictor(Protocol):
    def predict(self, state: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]: ...


HISTORY_FIELDS = (
    "active_turns_in",
    "last_action_type",
    "last_action_target",
    "previous_active",
    "times_entered",
    "voluntary_actions",
    "voluntary_switches",
)


def _history_row(predicted: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Ranker history fields from each side's optional ``history`` block (see the README)."""
    row: dict[str, Any] = {}
    history = predicted.get("history")
    if history:
        row.update({name: history[name] for name in HISTORY_FIELDS if name in history})
    other_history = other.get("history")
    if other_history:
        for name in ("last_action_type", "last_action_target"):
            if name in other_history:
                row[f"opponent_{name}"] = other_history[name]
    return row


def opponent_view(state: dict[str, Any]) -> dict[str, Any]:
    """Flat ranker row where ``active_*`` is the opponent (the side being predicted)."""
    player, opponent = state["player"], state["opponent"]
    opp_active, my_active = opponent["active"], player["active"]
    opp_bench = [mon for mon in opponent.get("bench", []) if float(mon.get("hp", 1.0)) > 0]
    my_bench = [mon for mon in player.get("bench", []) if float(mon.get("hp", 1.0)) > 0]
    row: dict[str, Any] = {
        "turn_number": state.get("turn_number", 1),
        "active_species": opp_active["species"],
        "active_hp": float(opp_active.get("hp", 1.0)),
        "active_status": opp_active.get("status", "none"),
        "active_last_move": opp_active.get("last_move", "none"),
        "active_revealed_moves": list(opp_active.get("revealed_moves", [])),
        "opponent_species": my_active["species"],
        "opponent_hp": float(my_active.get("hp", 1.0)),
        "opponent_status": my_active.get("status", "none"),
        # The opponent has only seen the moves the player has actually used.
        "opponent_revealed_moves": list(my_active.get("revealed_moves", [])),
        "team_remaining": 1 + len(opp_bench),
        "opponent_remaining": 1 + len(my_bench),
        "weather": state.get("weather", "none"),
        "terrain": state.get("terrain", "none"),
        "available_switches": [mon["species"] for mon in opp_bench],
        "bench_hp": {mon["species"]: float(mon.get("hp", 1.0)) for mon in opp_bench},
        "bench_status": {mon["species"]: mon.get("status", "none") for mon in opp_bench},
        **_history_row(opponent, player),
    }
    for stat in BOOST_STATS:
        row[f"active_{stat}_boost"] = int((opp_active.get("boosts") or {}).get(stat, 0))
        row[f"opponent_{stat}_boost"] = int((my_active.get("boosts") or {}).get(stat, 0))
    for hazard in ("stealth_rock", "spikes", "toxic_spikes", "sticky_web"):
        # "own" hazards are on the predicted side's field.
        row[f"own_{hazard}"] = int((opponent.get("side_conditions") or {}).get(hazard, 0))
        row[f"opponent_{hazard}"] = int((player.get("side_conditions") or {}).get(hazard, 0))
    return row


def player_actions(state: dict[str, Any]) -> list[tuple[str, str]]:
    """Legal player actions: the active Pokemon's moves (if it can act) and living switches."""
    active = state["player"]["active"]
    actions: list[tuple[str, str]] = []
    if float(active.get("hp", 1.0)) > 0:
        actions.extend(("move", move) for move in dict.fromkeys(active.get("moves", [])))
    actions.extend(
        ("switch", mon["species"])
        for mon in state["player"].get("bench", [])
        if float(mon.get("hp", 1.0)) > 0
    )
    return actions


def player_choice_view(state: dict[str, Any]) -> dict[str, Any]:
    """Ranker row that predicts the *player's* action, i.e. what a typical player would pick.

    The sides are swapped so the player sits in the predicted slot.  The player's
    full moveset counts as revealed, since the player knows their own moves.
    """
    swapped = {
        **state,
        "player": {**state["opponent"], "active": {**state["opponent"]["active"], "moves": []}},
        "opponent": {**state["player"], "active": {**state["player"]["active"], "last_move": "none"}},
    }
    row = opponent_view(swapped)
    row["active_revealed_moves"] = list(state["player"]["active"].get("moves", []))
    return row


def _hp_total(side: Side) -> float:
    return sum(mon.hp for mon in side.team())


def _alive_count(side: Side) -> float:
    return float(sum(mon.alive for mon in side.team()))


def _boost_score(mon: Mon) -> float:
    return float(sum(mon.boosts.get(stat, 0) for stat in BOOST_STATS)) if mon.alive else 0.0


def _status_score(side: Side) -> float:
    return sum(STATUS_VALUE.get(mon.status, 0.0) for mon in side.team() if mon.alive)


def _hazard_score(side: Side) -> float:
    """Expected chip the side's hazards will deal to its living bench as they switch in."""
    return sum(entry_hazard_damage(mon, side.hazards) for mon in side.bench if mon.alive) / 2


# Stand-in attacks (physical, special) used when a Pokemon's moves are unknown.
STAB_PROXIES = {
    "NORMAL": ("Body Slam", "Hyper Voice"),
    "FIRE": ("Fire Punch", "Flamethrower"),
    "WATER": ("Liquidation", "Surf"),
    "GRASS": ("Seed Bomb", "Energy Ball"),
    "ELECTRIC": ("Thunder Punch", "Thunderbolt"),
    "ICE": ("Ice Punch", "Ice Beam"),
    "FIGHTING": ("Brick Break", "Aura Sphere"),
    "POISON": ("Poison Jab", "Sludge Bomb"),
    "GROUND": ("Earthquake", "Earth Power"),
    "FLYING": ("Drill Peck", "Air Slash"),
    "PSYCHIC": ("Zen Headbutt", "Psychic"),
    "BUG": ("X-Scissor", "Bug Buzz"),
    "ROCK": ("Rock Slide", "Power Gem"),
    "GHOST": ("Shadow Claw", "Shadow Ball"),
    "DRAGON": ("Dragon Claw", "Dragon Pulse"),
    "DARK": ("Crunch", "Dark Pulse"),
    "STEEL": ("Iron Head", "Flash Cannon"),
    "FAIRY": ("Play Rough", "Moonblast"),
}


def stab_proxies(mon: Mon) -> list[str]:
    """One stand-in STAB attack per type, physical or special by the higher attacking stat."""
    stats = base_stats(mon.species) or {"atk": 1, "spa": 0}
    index = 0 if stats["atk"] >= stats["spa"] else 1
    return [STAB_PROXIES[t][index] for t in mon.types if t in STAB_PROXIES]


def unseen_move_proxies(attacker: Mon, type_weights: dict[str, float]) -> list[tuple[str, float]]:
    """Stand-in attacks for a move nobody has seen: one per type, physical or special
    by the attacker's higher boosted attacking stat, with the type's weight."""
    index = 0 if effective_stat(attacker, "atk") >= effective_stat(attacker, "spa") else 1
    return [(STAB_PROXIES[t][index], weight) for t, weight in type_weights.items() if t in STAB_PROXIES]


def _threat(attacker: Mon, defender: Mon, movesets: dict[str, list[str]], weather: str) -> float:
    if not attacker.alive or not defender.alive:
        return 0.0
    moves = movesets.get(attacker.species) or stab_proxies(attacker)
    if not moves:
        return 0.0
    return min(defender.hp, max(damage_fraction(attacker, defender, move, weather) for move in moves))


def position_components(
    player: Side,
    opponent: Side,
    player_movesets: dict[str, list[str]],
    opponent_movesets: dict[str, list[str]],
    weather: str,
) -> np.ndarray:
    """The parts of a position's value (see COMPONENTS), each player minus opponent."""
    return np.array(
        [
            _hp_total(player) - _hp_total(opponent),
            _alive_count(player) - _alive_count(opponent),
            _boost_score(player.active) - _boost_score(opponent.active),
            _status_score(opponent) - _status_score(player),
            _hazard_score(opponent) - _hazard_score(player),
            # Who threatens whom on the field next turn.
            _threat(player.active, opponent.active, player_movesets, weather)
            - _threat(opponent.active, player.active, opponent_movesets, weather),
        ]
    )


def position_value(
    player: Side,
    opponent: Side,
    player_movesets: dict[str, list[str]],
    opponent_movesets: dict[str, list[str]],
    weather: str,
    weights: ScoreWeights = ScoreWeights(),
) -> float:
    """Static evaluation of a position from the player's perspective."""
    components = position_components(player, opponent, player_movesets, opponent_movesets, weather)
    return float(weights.vector() @ components)


def known_movesets(side: dict[str, Any]) -> dict[str, list[str]]:
    """Moves known for each Pokemon on a side: full ``moves`` if given, else ``revealed_moves``."""
    movesets = {}
    for mon in [side["active"], *side.get("bench", [])]:
        moves = mon.get("moves") or mon.get("revealed_moves") or []
        if moves:
            movesets[mon["species"]] = list(moves)
    return movesets


class Recommender:
    """Ranks the player's legal actions by expected value against the predicted opponent.

    ``weights`` sets how a position is scored.  When omitted and the ranker is
    loaded from ``model_dir``, fitted weights are read from
    ``model_dir/recommender_weights.json`` if that file exists (see
    ``src.recommendation.fit_weights``); otherwise the hand-set defaults are used.

    ``unseen`` adds a chance that the opponent uses a move the ranker never
    considered (see ``src.recommendation.unseen_moves``).  Like the weights, it
    is read from ``model_dir`` only when the ranker is loaded from there.
    """

    def __init__(
        self,
        predictor: OpponentPredictor | None = None,
        model_dir: Path = Path("models"),
        weights: ScoreWeights | None = None,
        unseen: UnseenMoveModel | None = None,
    ):
        if predictor is None:
            from src.models.predict_ranker import RankerPredictor

            predictor = RankerPredictor(model_dir)
            if weights is None and (model_dir / WEIGHTS_FILE).exists():
                weights = ScoreWeights.load(model_dir / WEIGHTS_FILE)
            if unseen is None and (model_dir / UNSEEN_FILE).exists():
                unseen = UnseenMoveModel.load(model_dir / UNSEEN_FILE)
        self.predictor = predictor
        self.weights = weights or ScoreWeights()
        self.unseen = unseen

    def opponent_distribution(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        predictions = self.predictor.predict(opponent_view(state), top_k=1000)
        if float(state["opponent"]["active"].get("hp", 1.0)) <= 0:
            predictions = self._replacements(state, predictions)
        total = sum(prediction["probability"] for prediction in predictions)
        if total <= 0:
            return []
        distribution = [{**prediction, "probability": prediction["probability"] / total} for prediction in predictions]
        return self._with_unseen_move(state, distribution)

    @staticmethod
    def _replacements(state: dict[str, Any], predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """A fainted opponent can only be replaced: keep the predicted switches,
        or spread evenly over the living bench if none were predicted."""
        living = [mon["species"] for mon in state["opponent"].get("bench", []) if float(mon.get("hp", 1.0)) > 0]
        switches = [p for p in predictions if p["action_type"] == "switch" and p["target"] in living]
        if switches:
            return switches
        return [{"action_type": "switch", "target": species, "probability": 1.0} for species in living]

    def _with_unseen_move(self, state: dict[str, Any], distribution: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Move some probability to stand-in attacks for a move the ranker never considered."""
        active = state["opponent"]["active"]
        if self.unseen is None or not any(p["action_type"] == "move" for p in distribution):
            return distribution
        tables = getattr(self.predictor, "tables", None)
        usual = tables.top_moves(active["species"], self.unseen.move_k) if tables is not None else []
        chance = self.unseen.damaging_probability(active["species"], list(active.get("revealed_moves", [])), usual)
        if chance <= 0:
            return distribution
        attacker = Mon.from_dict(active)
        unseen = [
            {"action_type": "move", "target": move, "probability": chance * weight, "unseen": True}
            for move, weight in unseen_move_proxies(attacker, self.unseen.type_weights)
        ]
        return [{**p, "probability": p["probability"] * (1 - chance)} for p in distribution] + unseen

    def player_choice_log_probs(self, state: dict[str, Any], actions: list[tuple[str, str]]) -> np.ndarray:
        """log P(a typical player picks each action), from the ranker on the player's side."""
        predictions = self.predictor.predict(player_choice_view(state), top_k=1000)
        probability = {(p["action_type"], p["target"]): p["probability"] for p in predictions}
        listed = [probability.get(action, 0.0) for action in actions]
        total = sum(listed) or 1.0
        return np.array([math.log(max(p / total, PRIOR_FLOOR)) for p in listed])

    def evaluate_actions(
        self, state: dict[str, Any], actions: list[tuple[str, str]] | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Simulate every (player action, opponent action) pair once.

        ``actions`` limits the player actions evaluated (default: all legal ones).

        Returns the opponent distribution and, per legal player action, the
        expected change in each position component (``components``), the change
        against each opponent action (``responses``), and outcome statistics.
        Scores for any weights are then dot products, so this is the expensive
        step and weight fitting reuses its output.
        """
        weather = state.get("weather", "none")
        player = Side.from_dict(state["player"])
        opponent = Side.from_dict(state["opponent"])
        player.bench = [mon for mon in player.bench if mon.alive]
        opponent.bench = [mon for mon in opponent.bench if mon.alive]

        distribution = self.opponent_distribution(state)
        if not distribution:
            raise ValueError("The opponent predictor returned no actions")
        player_movesets = known_movesets(state["player"])
        opponent_movesets = known_movesets(state["opponent"])
        opponent_active = opponent.active.species
        predicted_moves = [
            p["target"]
            for p in distribution
            if p["action_type"] == "move" and p["probability"] >= OPPONENT_MOVE_FLOOR and not p.get("unseen")
        ]
        opponent_movesets[opponent_active] = list(
            dict.fromkeys([*opponent_movesets.get(opponent_active, []), *predicted_moves])
        )
        baseline = position_components(player, opponent, player_movesets, opponent_movesets, weather)

        evaluated = []
        for action in actions if actions is not None else player_actions(state):
            components = np.zeros(len(COMPONENTS))
            dealt = taken = ko_dealt = ko_taken = 0.0
            responses = []
            for prediction in distribution:
                opponent_action = (prediction["action_type"], prediction["target"])
                probability = prediction["probability"]
                response = np.zeros(len(COMPONENTS))
                for weight, result in simulate_turn(player, opponent, action, opponent_action, weather):
                    after = position_components(
                        result.player, result.opponent, player_movesets, opponent_movesets, weather
                    )
                    response += weight * (after - baseline)
                    dealt += probability * weight * result.damage_dealt
                    taken += probability * weight * result.damage_taken
                    ko_dealt += probability * weight * float(_fainted(opponent, result.opponent))
                    ko_taken += probability * weight * float(_fainted(player, result.player))
                components += probability * response
                responses.append((response, prediction))
            evaluated.append(
                {
                    "action": action,
                    "components": components,
                    "responses": responses,
                    "expected_damage_dealt": dealt,
                    "expected_damage_taken": taken,
                    "ko_probability": ko_dealt,
                    "fainted_probability": ko_taken,
                }
            )
        return distribution, evaluated

    def recommend(self, state: dict[str, Any], top_k: int | None = None) -> dict[str, Any]:
        distribution, evaluated = self.evaluate_actions(state)
        vector = self.weights.vector()
        actions = [item["action"] for item in evaluated]
        prior = (
            self.player_choice_log_probs(state, actions)
            if self.weights.prior and actions
            else np.zeros(len(actions))
        )

        recommendations = []
        for item, log_prior in zip(evaluated, prior):
            expected = float(vector @ item["components"])
            worst_response, worst = min(item["responses"], key=lambda pair: float(vector @ pair[0]))
            recommendations.append(
                {
                    "action_type": item["action"][0],
                    "target": item["action"][1],
                    "score": round(expected + self.weights.prior * float(log_prior), 4),
                    "expected_value": round(expected, 4),
                    "expected_damage_dealt": round(item["expected_damage_dealt"], 4),
                    "expected_damage_taken": round(item["expected_damage_taken"], 4),
                    "ko_probability": round(item["ko_probability"], 4),
                    "fainted_probability": round(item["fainted_probability"], 4),
                    "worst_case": {
                        "opponent_action": _describe(worst),
                        "probability": round(worst["probability"], 4),
                        "score": round(float(vector @ worst_response), 4),
                    },
                }
            )
        recommendations.sort(key=lambda item: item["score"], reverse=True)
        for rank, item in enumerate(recommendations, start=1):
            item["rank"] = rank
        shown = [p for p in distribution if not p.get("unseen")]
        unseen_total = sum(p["probability"] for p in distribution if p.get("unseen"))
        if unseen_total > 0:
            shown.append({"action_type": "move", "target": "an unrevealed attack", "probability": unseen_total})
        top_opponent = sorted(shown, key=lambda p: p["probability"], reverse=True)[:5]
        return {
            "recommended": recommendations[0] if recommendations else None,
            "recommendations": recommendations[:top_k] if top_k else recommendations,
            "opponent_predictions": [
                {
                    "action_type": p["action_type"],
                    "target": p["target"],
                    "probability": round(p["probability"], 4),
                }
                for p in top_opponent
            ],
        }


def _describe(prediction: dict[str, Any]) -> str:
    if prediction.get("unseen"):
        entry = move_entry(prediction["target"])
        kind = entry["type"] if entry else "unknown"
        return f"move an unrevealed {kind}-type attack"
    return f"{prediction['action_type']} {prediction['target']}"


def _fainted(before: Side, after: Side) -> bool:
    alive_before = {mon.species for mon in before.team() if mon.alive}
    return any(mon.species in alive_before and not mon.alive for mon in after.team())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("state", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    with args.state.open(encoding="utf-8") as handle:
        state = json.load(handle)
    print(json.dumps(Recommender(model_dir=args.model_dir).recommend(state, top_k=args.top_k), indent=2))


if __name__ == "__main__":
    main()
