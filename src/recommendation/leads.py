"""Lead recommendation at team preview.

Before turn 1 both players see each other's six species.  The recommender
picks the player's lead in three steps:

1. Lead rates.  From the training replays, each species' rate of leading when
   it is on a team (smoothed).  The opponent's lead distribution over their
   previewed six is the rates normalised to sum to one.
2. Matchup value.  For each of the player's six against each opposing lead,
   the engine evaluates turn 1 and takes the player's best move's expected
   value.  These are averaged over the opponent's lead distribution.
3. Score.  ``value + prior × log P(a typical player leads with it)``, like the
   in-battle score.  ``prior`` is fitted on the validation split by agreement
   with the leads players actually chose.

Build the rates, then fit the prior weight:

    python -m src.recommendation.leads build --raw data/raw_50k/gen8ou_battles.jsonl
    python -m src.recommendation.leads fit --raw data/raw_50k/gen8ou_battles.jsonl --battles 400
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.data.parse_logs import _canonical_team_species
from src.data.prepare_dataset import read_jsonl, split_for_battle
from src.data.game_data import move_entry
from src.recommendation.engine import Recommender, stab_proxies
from src.recommendation.outcomes import Mon


LEAD_FILE = "lead_model.json"
SIDES = ("p1", "p2")
SMOOTHING = 6.0  # pseudo-teams pulling a species' lead rate towards 1/6
MIN_RATE = 1e-3


# ---- Replay parsing ---------------------------------------------------------


def _species(details: str) -> str:
    return details.split(",", 1)[0].strip()


def _mon_key(ident: str) -> str:
    """"p1a: Lando" -> "p1: Lando": a Pokemon's identity regardless of slot letter."""
    side, _, nickname = ident.partition(":")
    return f"{side.strip()[:2]}: {nickname.strip()}"


@dataclass
class LeadExample:
    """One side of one battle at team preview, with the lead it chose."""

    battle_id: str
    team: list[str]
    opponent_team: list[str]
    lead: str  # team-preview name
    lead_forme: str  # forme that came out, e.g. Urshifu-Rapid-Strike for Urshifu-*
    opponent_lead: str
    moves: dict[str, list[str]] = field(default_factory=dict)  # every move the side used, per preview name
    formes: dict[str, str] = field(default_factory=dict)  # preview name -> forme seen in battle


def lead_examples(record: dict[str, Any]) -> list[LeadExample]:
    """Both sides' team previews and leads from one replay; empty if either is missing."""
    preview: dict[str, list[str]] = {side: [] for side in SIDES}
    leads: dict[str, str] = {}
    nicknames: dict[str, str] = {}  # "p1a: Lando" -> preview name
    formes: dict[str, dict[str, str]] = {side: {} for side in SIDES}
    moves: dict[str, dict[str, list[str]]] = {side: defaultdict(list) for side in SIDES}
    for line in record.get("log", "").split("\n"):
        parts = line.split("|")[1:]
        if not parts:
            continue
        event = parts[0]
        if event == "poke" and len(parts) >= 3 and parts[1] in SIDES:
            preview[parts[1]].append(_species(parts[2]))
        elif event in ("switch", "drag", "replace") and len(parts) >= 3:
            side = parts[1][:2]
            if side not in SIDES:
                continue
            forme = _species(parts[2])
            name = _canonical_team_species(forme, preview[side])
            nicknames[_mon_key(parts[1])] = name
            formes[side].setdefault(name, forme)
            if side not in leads:
                leads[side] = name
        elif event == "move" and len(parts) >= 3:
            side, key = parts[1][:2], _mon_key(parts[1])
            if side in SIDES and key in nicknames and not any(p.startswith("[from]") for p in parts[3:]):
                if parts[2] != "Struggle" and parts[2] not in moves[side][nicknames[key]]:
                    moves[side][nicknames[key]].append(parts[2])
    if any(len(preview[side]) != 6 or side not in leads or leads[side] not in preview[side] for side in SIDES):
        return []
    return [
        LeadExample(
            battle_id=record["id"],
            team=preview[side],
            opponent_team=preview[other],
            lead=leads[side],
            lead_forme=formes[side][leads[side]],
            opponent_lead=leads[other],
            moves=dict(moves[side]),
            formes=formes[side],
        )
        for side, other in (("p1", "p2"), ("p2", "p1"))
    ]


def split_examples(raw: Path, split: str) -> Iterable[LeadExample]:
    """Lead examples from one split, one copy per battle ID (the raw download repeats replays)."""
    seen: set[str] = set()
    for record in read_jsonl(raw):
        battle_id = record.get("id")
        if not battle_id or battle_id in seen or split_for_battle(battle_id) != split:
            continue
        seen.add(battle_id)
        yield from lead_examples(record)


# ---- Lead rates -------------------------------------------------------------


class LeadRates:
    """How often each species leads when it is on a team, from training replays."""

    def __init__(self, on_team: Counter | None = None, led: Counter | None = None, formes: dict | None = None):
        self.on_team: Counter = on_team or Counter()
        self.led: Counter = led or Counter()
        # Forme counts for wildcard preview names such as "Urshifu-*".
        self.formes: dict[str, Counter] = formes or defaultdict(Counter)

    def add(self, example: LeadExample) -> None:
        self.on_team.update(example.team)
        self.led[example.lead] += 1
        for name, forme in example.formes.items():
            if name.endswith("-*"):
                self.formes[name][forme] += 1

    def _preview_name(self, species: str) -> str:
        """A battle forme such as Urshifu-Rapid-Strike counts under its preview name Urshifu-*."""
        if species in self.on_team:
            return species
        for name, counts in self.formes.items():
            if species in counts:
                return name
        return species

    def rate(self, species: str) -> float:
        species = self._preview_name(species)
        prior = 1 / 6
        return max(MIN_RATE, (self.led[species] + SMOOTHING * prior) / (self.on_team[species] + SMOOTHING))

    def probabilities(self, team: list[str]) -> np.ndarray:
        rates = np.array([self.rate(species) for species in team])
        return rates / rates.sum()

    def resolve(self, species: str) -> str:
        """The usual forme for a wildcard preview name; other names unchanged."""
        if species.endswith("-*") and self.formes.get(species):
            return self.formes[species].most_common(1)[0][0]
        return species.removesuffix("-*")

    def to_dict(self) -> dict[str, Any]:
        return {
            "on_team": dict(self.on_team),
            "led": dict(self.led),
            "formes": {name: dict(counts) for name, counts in self.formes.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LeadRates":
        return cls(
            Counter(data["on_team"]),
            Counter(data["led"]),
            defaultdict(Counter, {name: Counter(counts) for name, counts in data.get("formes", {}).items()}),
        )


# ---- Recommendation ---------------------------------------------------------


def _team(side: dict[str, Any]) -> list[dict[str, Any]]:
    team = side.get("team") or []
    if not team:
        raise ValueError("each side needs a non-empty 'team'")
    return [{"species": mon["species"], **mon} for mon in team]


class LeadRecommender:
    """Ranks the player's possible leads; see the module docstring."""

    def __init__(self, recommender: Recommender, rates: LeadRates, prior: float = 0.0, max_opponent_leads: int = 6):
        self.recommender = recommender
        self.rates = rates
        self.prior = prior
        self.max_opponent_leads = max_opponent_leads

    @classmethod
    def load(cls, recommender: Recommender, model_dir: Path) -> "LeadRecommender":
        with (model_dir / LEAD_FILE).open(encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(recommender, LeadRates.from_dict(data["rates"]), float(data.get("prior", 0.0)))

    def matchup_value(self, mine: list[dict[str, Any]], lead: int, theirs: list[dict[str, Any]], their_lead: int,
                      weather: str = "none") -> tuple[float, str]:
        """Expected value of the player's best turn-1 move with ``mine[lead]`` out against ``theirs[their_lead]``."""
        def mon(entry: dict[str, Any], resolve: bool) -> dict[str, Any]:
            species = self.rates.resolve(entry["species"]) if resolve else entry["species"]
            return {"species": species, "hp": float(entry.get("hp", 1.0)), "status": entry.get("status", "none"),
                    "moves": list(entry.get("moves") or [])}

        active = mon(mine[lead], True)
        if not active["moves"]:
            active["moves"] = stab_proxies(Mon(active["species"]))
        opponent_active = mon(theirs[their_lead], True)
        state = {
            "turn_number": 1,
            "weather": weather,
            "terrain": "none",
            "player": {
                "active": {**active, "boosts": {}, "revealed_moves": []},
                "bench": [mon(m, True) for i, m in enumerate(mine) if i != lead],
            },
            "opponent": {
                "active": {"species": opponent_active["species"], "hp": opponent_active["hp"],
                           "status": opponent_active["status"], "boosts": {}, "last_move": "none",
                           "revealed_moves": []},
                "bench": [{k: v for k, v in mon(m, True).items() if k != "moves"}
                          for i, m in enumerate(theirs) if i != their_lead],
            },
        }
        actions = [("move", move) for move in dict.fromkeys(active["moves"])]
        _, evaluated = self.recommender.evaluate_actions(state, actions=actions)
        vector = self.recommender.weights.vector()
        values = [(float(vector @ item["components"]), item["action"][1]) for item in evaluated]
        return max(values) if values else (0.0, "")

    def lead_values(self, mine: list[dict[str, Any]], theirs: list[dict[str, Any]],
                    weather: str = "none") -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Per player lead: expected value over the opponent's lead distribution, plus
        the opponent lead probabilities and each lead's best move against their likeliest lead."""
        their_probabilities = self.rates.probabilities([m["species"] for m in theirs])
        order = np.argsort(-their_probabilities)[: self.max_opponent_leads]
        weights = their_probabilities[order] / their_probabilities[order].sum()
        values = np.zeros(len(mine))
        best_moves = []
        for lead in range(len(mine)):
            for rank, (their_lead, weight) in enumerate(zip(order, weights)):
                value, move = self.matchup_value(mine, lead, theirs, int(their_lead), weather)
                values[lead] += weight * value
                if rank == 0:
                    best_moves.append(move)
        return values, their_probabilities, best_moves

    def recommend(self, state: dict[str, Any]) -> dict[str, Any]:
        mine, theirs = _team(state["player"]), _team(state["opponent"])
        weather = state.get("weather", "none")
        values, their_probabilities, best_moves = self.lead_values(mine, theirs, weather)
        my_probabilities = self.rates.probabilities([m["species"] for m in mine])
        leads = [
            {
                "species": mon["species"],
                "score": round(float(value + self.prior * math.log(p)), 4),
                "expected_value": round(float(value), 4),
                "lead_rate": round(float(p), 4),
                "best_move": (move_entry(move) or {}).get("name", move),
            }
            for mon, value, p, move in zip(mine, values, my_probabilities, best_moves)
        ]
        leads.sort(key=lambda item: item["score"], reverse=True)
        for rank, item in enumerate(leads, start=1):
            item["rank"] = rank
        opponent_leads = sorted(
            ({"species": m["species"], "probability": round(float(p), 4)} for m, p in zip(theirs, their_probabilities)),
            key=lambda item: item["probability"],
            reverse=True,
        )
        return {"recommended": leads[0], "leads": leads, "opponent_leads": opponent_leads}


# ---- Building and fitting ---------------------------------------------------


def build(raw: Path, model_dir: Path) -> LeadRates:
    rates = LeadRates()
    for example in split_examples(raw, "train"):
        rates.add(example)
    path = model_dir / LEAD_FILE
    existing = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**existing, "rates": rates.to_dict()}, indent=1))
    print(f"{sum(rates.led.values())} training leads, {len(rates.on_team)} species -> {path}")
    return rates


def opponent_lead_accuracy(rates: LeadRates, examples: Iterable[LeadExample]) -> dict[str, float]:
    """How well the lead rates alone predict real leads (the same as the opponent model)."""
    top1 = top2 = log_loss = n = 0.0
    for example in examples:
        probabilities = rates.probabilities(example.team)
        order = list(np.argsort(-probabilities))
        index = example.team.index(example.lead)
        top1 += order[0] == index
        top2 += index in order[:2]
        log_loss -= math.log(probabilities[index])
        n += 1
    return {"examples": int(n), "top1": top1 / n, "top2": top2 / n, "log_loss": log_loss / n,
            "uniform_top1": 1 / 6, "uniform_log_loss": math.log(6)}


def fit(raw: Path, model_dir: Path, battles: int, seed: int = 0) -> dict[str, Any]:
    """Fit ``prior`` on validation: the weight whose top pick matches real leads most often."""
    path = model_dir / LEAD_FILE
    data = json.loads(path.read_text())
    rates = LeadRates.from_dict(data["rates"])
    examples = list(split_examples(raw, "val"))
    accuracy = opponent_lead_accuracy(rates, examples)
    print("lead rates on validation:", json.dumps(accuracy))

    random.Random(seed).shuffle(examples)
    sample = examples[: 2 * battles]
    leader = LeadRecommender(Recommender(model_dir=model_dir), rates)
    rows = []
    for count, example in enumerate(sample, start=1):
        # Moves the player used in the battle stand in for the moveset the extension would know.
        mine = [{"species": example.formes.get(s, s), "moves": example.moves.get(s, [])} for s in example.team]
        theirs = [{"species": s} for s in example.opponent_team]
        values, _, _ = leader.lead_values(mine, theirs)
        log_prior = np.log(rates.probabilities(example.team))
        rows.append((values, log_prior, example.team.index(example.lead)))
        if count % 50 == 0:
            print(f"  {count}/{len(sample)} sides evaluated", flush=True)

    def agreement(weight: float) -> tuple[float, float]:
        top1 = top2 = 0
        for values, log_prior, chosen in rows:
            order = list(np.argsort(-(values + weight * log_prior)))
            top1 += order[0] == chosen
            top2 += chosen in order[:2]
        return top1 / len(rows), top2 / len(rows)

    grid = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    table = {w: agreement(w) for w in grid}
    best = max(grid, key=lambda w: (table[w][0], table[w][1]))
    prior_only = sum(np.argmax(lp) == c for _, lp, c in rows) / len(rows)
    report = {
        "sides_evaluated": len(rows),
        "lead_rates_validation": accuracy,
        "engine_only_top1": table[0.0][0],
        "prior_only_top1": prior_only,
        "agreement_by_prior": {str(w): {"top1": t1, "top2": t2} for w, (t1, t2) in table.items()},
        "prior": best,
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps({**data, "prior": best, "fit": report}, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "agreement_by_prior"}, indent=1))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "fit"])
    parser.add_argument("--raw", type=Path, default=Path("data/raw_50k/gen8ou_battles.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--battles", type=int, default=400, help="validation battles to evaluate when fitting")
    args = parser.parse_args()
    if args.command == "build":
        build(args.raw, args.model_dir)
    else:
        fit(args.raw, args.model_dir, args.battles)


if __name__ == "__main__":
    main()
