"""Per-decision recommender ablation with paired tests and battle-clustered intervals.

Scores the same sampled decisions as ``evaluate_recommender`` (same data, sample
size and seed) under every configuration of interest, and keeps one result per
decision so methods can be compared on the same decisions:

- deployed:          fitted weights + player-choice prior (as the extension runs)
- fitted_engine:     the engine alone, with weights fitted without the prior
- hand_set:          the engine alone, with the original hand-set weights
- prior_only:        only the player-choice prior
- random, strongest_attack, ranker_as_player: the baselines in evaluate_recommender

Statistics, for every method and pair, overall and by the player's action type:

- 95% intervals from a cluster bootstrap that resamples whole battles, since
  decisions from one battle are correlated;
- for pairs, McNemar's exact test on the decisions where exactly one method
  matched (treats decisions as independent), and a battle-bootstrap interval
  for the difference.

    python -m src.evaluation.ablation_test --data <dir>/test.jsonl --sample 4000 \\
        --output results/final/metrics/recommender_ablation_test.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from src.evaluation import evaluate_recommender as er
from src.models.predict_ranker import RankerPredictor
from src.recommendation.engine import WEIGHTS_FILE, Recommender, ScoreWeights, player_actions
from src.recommendation.unseen_moves import load_if_present


FIT_REPORT = Path("results/metrics/recommender_weights_fit.json")
METHODS = ("deployed", "fitted_engine", "hand_set", "prior_only", "random", "strongest_attack", "ranker_as_player")
PAIRS = (
    ("deployed", "prior_only"),
    ("deployed", "fitted_engine"),
    ("deployed", "ranker_as_player"),
    ("fitted_engine", "hand_set"),
    ("fitted_engine", "strongest_attack"),
    ("hand_set", "strongest_attack"),
    ("hand_set", "random"),
    ("fitted_engine", "random"),
    ("hand_set", "ranker_as_player"),
    ("strongest_attack", "random"),
)


def _ranking(actions: list[tuple[str, str]], scores: np.ndarray) -> list[tuple[str, str]]:
    """Highest score first; ties keep the engine's action order, as ``Recommender.recommend`` does."""
    order = sorted(range(len(actions)), key=lambda i: round(float(scores[i]), 4), reverse=True)
    return [actions[i] for i in order]


def score_decisions(rows: list[dict[str, Any]], sample: int, seed: int, model_dir: Path,
                    fitted_engine: ScoreWeights) -> tuple[list[dict[str, Any]], int]:
    picked, rng, eligible = er.sample_decisions(rows, sample, seed)
    ranker = RankerPredictor(model_dir)
    deployed = ScoreWeights.load(model_dir / WEIGHTS_FILE)
    recommender = Recommender(predictor=ranker, weights=deployed, unseen=load_if_present(model_dir))
    configs = {
        "deployed": deployed,
        "fitted_engine": fitted_engine,
        "hand_set": ScoreWeights(),
        "prior_only": ScoreWeights(hp=0.0, alive=0.0, boosts=0.0, status=0.0, hazards=0.0, threat=0.0, prior=1.0),
    }
    results = []
    for count, (row, state, actual) in enumerate(picked, start=1):
        clean = {k: v for k, v in state.items() if not k.startswith("_")}
        actions = player_actions(clean)
        _, evaluated = recommender.evaluate_actions(clean)
        engine_actions = [item["action"] for item in evaluated]
        components = np.array([item["components"] for item in evaluated])
        log_prior = recommender.player_choice_log_probs(clean, engine_actions)
        rankings = {
            name: _ranking(engine_actions, components @ weights.vector() + weights.prior * log_prior)
            for name, weights in configs.items()
        }
        # Same order of random draws as evaluate_recommender, so "random" matches its run.
        rankings["random"] = rng.sample(actions, len(actions))
        rankings["strongest_attack"] = er._strongest_attack(clean) + [a for a in actions if a[0] == "switch"]
        rankings["ranker_as_player"] = [a for a in er._ranker_as_player(clean, ranker) if a in actions]
        results.append(
            {
                "battle_id": row["battle_id"],
                "actor_side": row["actor_side"],
                "turn_number": row["turn_number"],
                "actual_type": actual[0],
                "legal_actions": len(actions),
                "top1": {m: bool(r) and r[0] == actual for m, r in rankings.items()},
                "top3": {m: actual in r[:3] for m, r in rankings.items()},
                "deployed_pick_type": rankings["deployed"][0][0],
            }
        )
        if count % 500 == 0:
            print(f"  {count}/{len(picked)} decisions", flush=True)
    return results, eligible


def _battle_sums(results: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Per battle: number of decisions, and matches per method (columns in METHODS order)."""
    battles: dict[str, list[int]] = defaultdict(lambda: [0] * (len(METHODS) + 1))
    for result in results:
        sums = battles[result["battle_id"]]
        sums[0] += 1
        for column, method in enumerate(METHODS, start=1):
            sums[column] += result[key][method]
    table = np.array(list(battles.values()), dtype=float)
    return table[:, 0], table[:, 1:]


def summarize(results: list[dict[str, Any]], boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    if not results:
        return {"decisions": 0}
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"decisions": len(results), "battles": len({r["battle_id"] for r in results})}
    for key in ("top1", "top3"):
        counts, hits = _battle_sums(results, key)
        draws = rng.integers(0, len(counts), size=(boot, len(counts)))
        boot_counts = counts[draws].sum(axis=1)
        boot_rates = hits[draws].sum(axis=1) / boot_counts[:, None]  # boot x methods
        point = hits.sum(axis=0) / counts.sum()
        methods = {}
        for column, method in enumerate(METHODS):
            low, high = np.percentile(boot_rates[:, column], [2.5, 97.5])
            methods[method] = {"rate": round(float(point[column]), 4),
                               "ci95_battle_bootstrap": [round(float(low), 4), round(float(high), 4)]}
        pairs = {}
        for a, b in PAIRS:
            ia, ib = METHODS.index(a), METHODS.index(b)
            only_a = sum(r[key][a] and not r[key][b] for r in results)
            only_b = sum(r[key][b] and not r[key][a] for r in results)
            difference = boot_rates[:, ia] - boot_rates[:, ib]
            low, high = np.percentile(difference, [2.5, 97.5])
            pairs[f"{a} - {b}"] = {
                "difference": round(float(point[ia] - point[ib]), 4),
                "ci95_battle_bootstrap": [round(float(low), 4), round(float(high), 4)],
                "only_first_matched": only_a,
                "only_second_matched": only_b,
                "mcnemar_exact_p": float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0,
            }
        out[key] = {"methods": methods, "pairs": pairs}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--fit-report", type=Path, default=FIT_REPORT,
                        help="fit_weights output holding the engine-only fitted weights")
    parser.add_argument("--sample", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fit_report = json.loads(args.fit_report.read_text())
    fitted_engine = ScoreWeights.from_dict(fit_report["weights"]["fitted_engine_only"])
    results, eligible = score_decisions(er.load_rows(args.data), args.sample, args.seed, args.model_dir, fitted_engine)
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "data": str(args.data),
        "seed": args.seed,
        "eligible_decisions": eligible,
        "fitted_engine_weights_from": str(args.fit_report),
        "notes": [
            "Same sampled decisions as evaluate_recommender with this data, sample size and seed.",
            "Intervals resample whole battles (2,000 draws); McNemar treats decisions as independent.",
            "Agreement with real players is a proxy for good play, not a measure of it.",
        ],
        "overall": summarize(results),
        "by_actual_action_type": {
            kind: summarize([r for r in results if r["actual_type"] == kind]) for kind in ("move", "switch")
        },
        "deployed_switch_rate": round(sum(r["deployed_pick_type"] == "switch" for r in results) / len(results), 4),
        "actual_switch_rate": round(sum(r["actual_type"] == "switch" for r in results) / len(results), 4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    per_decision = args.output.with_name(args.output.stem + "_decisions.jsonl")
    per_decision.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    print(json.dumps(report["overall"]["top1"]["methods"], indent=1))
    print(f"Wrote {args.output} and {per_decision}")


if __name__ == "__main__":
    main()
