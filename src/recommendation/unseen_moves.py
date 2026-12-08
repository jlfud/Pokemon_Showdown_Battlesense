"""How likely the opponent is to use a move the ranker never considered, and what it might be.

The ranker only scores a handful of candidate moves per Pokemon: the ones
already revealed plus the species' most common moves.  Anything else (an
off-meta set such as a physical Bulk Up Thundurus-Therian) gets no probability,
so the engine treated it as harmless.  This module estimates the chance of such
an *unseen move* from real decisions and describes it as a mix of stand-in
attacks, which the engine simulates like any other opponent action.

The chance depends on, all measured on the "fit" half of the validation battles
(the half ``fit_weights`` fits on; the test split is not used):

* how many moves are revealed (four revealed means the set is fully known);
* whether a revealed move is already outside the species' usual moves, which
  marks an unusual set;
* the species itself: observed over expected misses, shrunk toward 1.

About 40% of unseen moves are status moves, which the engine leaves to the
ranker's distribution.  The damaging rest is a mix over attack types (weighted
by how often each type appeared among unseen moves), physical or special by
the attacker's higher boosted attacking stat.

    python -m src.recommendation.unseen_moves --data data/processed_50k_hist/val.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UNSEEN_FILE = "unseen_moves.json"
FULL_MOVESET = 4
SPECIES_SMOOTHING = 5.0  # in expected unseen moves: species evidence counts once it passes ~5
MAX_PROBABILITY = 0.5
MIN_TYPE_WEIGHT = 0.02  # types rarer than this are folded into the rest, to keep simulations few


def _key(revealed: int, off_meta: bool) -> str:
    return f"{min(revealed, FULL_MOVESET - 1)}:{int(off_meta)}"


@dataclass
class UnseenMoveModel:
    rates: dict[str, float]  # base chance by _key(revealed, off_meta)
    species_factor: dict[str, float]
    status_share: float
    type_weights: dict[str, float]  # upper-case type -> share of damaging unseen moves
    move_k: int

    def probability(self, species: str, revealed: list[str], usual_moves: list[str]) -> float:
        """Chance the next move is outside the revealed moves and the species' usual moves."""
        if len(set(revealed)) >= FULL_MOVESET:
            return 0.0
        off_meta = any(move not in usual_moves for move in revealed)
        base = self.rates.get(_key(len(set(revealed)), off_meta), 0.0)
        return min(MAX_PROBABILITY, base * self.species_factor.get(species, 1.0))

    def damaging_probability(self, species: str, revealed: list[str], usual_moves: list[str]) -> float:
        return self.probability(species, revealed, usual_moves) * (1.0 - self.status_share)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rates": self.rates,
            "species_factor": self.species_factor,
            "status_share": self.status_share,
            "type_weights": self.type_weights,
            "move_k": self.move_k,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnseenMoveModel":
        return cls(
            rates={k: float(v) for k, v in data["rates"].items()},
            species_factor={k: float(v) for k, v in data["species_factor"].items()},
            status_share=float(data["status_share"]),
            type_weights={k: float(v) for k, v in data["type_weights"].items()},
            move_k=int(data["move_k"]),
        )

    @classmethod
    def load(cls, path: Path) -> "UnseenMoveModel":
        with path.open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def load_if_present(model_dir: Path) -> UnseenMoveModel | None:
    path = model_dir / UNSEEN_FILE
    return UnseenMoveModel.load(path) if path.exists() else None


def build(rows: list[dict[str, Any]], tables: Any, move_k: int) -> tuple[UnseenMoveModel, dict[str, Any]]:
    """Estimate the model from decision rows (opponent move decisions with < 4 revealed moves)."""
    from src.data.game_data import move_info

    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_species: list[tuple[str, str, bool]] = []
    categories: Counter[str] = Counter()
    types: Counter[str] = Counter()
    for row in rows:
        if row["label_action_type"] != "move":
            continue
        revealed = list(dict.fromkeys(row["active_revealed_moves"]))
        if len(revealed) >= FULL_MOVESET:
            continue
        usual = tables.top_moves(row["active_species"], move_k)
        key = _key(len(revealed), any(move not in usual for move in revealed))
        missed = row["label_target"] not in {*revealed, *usual}
        counts[key][0] += missed
        counts[key][1] += 1
        per_species.append((row["active_species"], key, missed))
        if missed:
            info = move_info(row["label_target"])
            category = info["category"] if info else "Status"
            categories[category] += 1
            if category != "Status":
                types[info["type"].upper()] += 1

    rates = {key: misses / total for key, (misses, total) in sorted(counts.items())}
    observed: Counter[str] = Counter()
    expected: Counter[str] = Counter()
    for species, key, missed in per_species:
        observed[species] += missed
        expected[species] += rates[key]
    species_factor = {
        species: round((observed[species] + SPECIES_SMOOTHING) / (expected[species] + SPECIES_SMOOTHING), 4)
        for species in sorted(expected)
    }
    total_types = sum(types.values()) or 1
    kept = {t: n / total_types for t, n in types.items() if n / total_types >= MIN_TYPE_WEIGHT}
    kept_total = sum(kept.values()) or 1
    model = UnseenMoveModel(
        rates={key: round(rate, 5) for key, rate in rates.items()},
        species_factor=species_factor,
        status_share=round(categories["Status"] / (sum(categories.values()) or 1), 4),
        type_weights={t: round(w / kept_total, 4) for t, w in sorted(kept.items(), key=lambda kv: -kv[1])},
        move_k=move_k,
    )
    summary = {
        "decisions": len(per_species),
        "unseen_moves": sum(misses for misses, _ in counts.values()),
        "by_revealed_and_off_meta": {key: {"unseen": m, "decisions": n} for key, (m, n) in sorted(counts.items())},
        "categories": dict(categories),
    }
    return model, summary


def main() -> None:
    from src.evaluation.evaluate_recommender import load_rows
    from src.models.predict_ranker import RankerPredictor
    from src.recommendation.fit_weights import _half

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    predictor = RankerPredictor(args.model_dir)
    rows = [row for row in load_rows(args.data) if _half(row["battle_id"]) == "fit"]
    model, summary = build(rows, predictor.tables, predictor.move_k)
    output = args.model_dir / UNSEEN_FILE
    output.write_text(json.dumps({**model.to_dict(), "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "rates": model.rates, "status_share": model.status_share,
                      "type_weights": model.type_weights}, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
