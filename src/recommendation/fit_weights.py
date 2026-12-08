"""Fit the recommender's score weights to real player choices.

The engine scores each legal action as a weighted sum of expected changes in
position components (see ``engine.COMPONENTS``), optionally plus ``prior`` times
log P(a typical player picks it).  Every part is fixed once a decision has been
simulated, so the weights can be fitted as a conditional-logit choice model:

    P(player picks a) = softmax over legal actions of  theta . features(a)

maximizing the likelihood of the action the player actually took.  The fitted
theta is rescaled so the hp weight is 1, which keeps ``expected_value`` in
"Pokemon units".

Validation battles are split in half by battle id: weights are fitted on one
half and agreement is measured on the other, so the reported gain is not
measured on the decisions used to fit.  The test split is not used.

    python -m src.recommendation.fit_weights            # writes models/recommender_weights.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.evaluation.evaluate_recommender import build_state, load_rows, movesets
from src.models.predict_ranker import RankerPredictor
from src.recommendation.unseen_moves import load_if_present
from src.recommendation.engine import COMPONENTS, WEIGHTS_FILE, Recommender, ScoreWeights, player_actions

FEATURES = (*COMPONENTS, "prior")
L2 = 1e-3  # light ridge penalty on the fitted coefficients


def _half(battle_id: str) -> str:
    return "fit" if int(hashlib.sha1(battle_id.encode()).hexdigest(), 16) % 2 == 0 else "check"


def eligible_decisions(rows: list[dict[str, Any]]) -> dict[str, list[tuple[dict[str, Any], tuple[str, str]]]]:
    """Player-perspective states whose actual action is legal and not forced, by half."""
    sets = movesets(rows)
    index = {(r["battle_id"], r["actor_side"], r["turn_number"]): r for r in rows}
    halves: dict[str, list[tuple[dict[str, Any], tuple[str, str]]]] = {"fit": [], "check": []}
    for row in rows:
        foe_side = "p2" if row["actor_side"] == "p1" else "p1"
        state = build_state(row, index.get((row["battle_id"], foe_side, row["turn_number"])), sets)
        state = {k: v for k, v in state.items() if not k.startswith("_")}
        actual = (row["label_action_type"], row["label_target"])
        actions = player_actions(state)
        if actual in actions and len(actions) > 1:
            halves[_half(row["battle_id"])].append((state, actual))
    return halves


def featurize(
    recommender: Recommender, decisions: list[tuple[dict[str, Any], tuple[str, str]]]
) -> list[tuple[np.ndarray, int]]:
    """Per decision: an (actions x FEATURES) matrix and the index of the player's action."""
    featurized = []
    for state, actual in decisions:
        _, evaluated = recommender.evaluate_actions(state)
        actions = [item["action"] for item in evaluated]
        components = np.array([item["components"] for item in evaluated])
        prior = recommender.player_choice_log_probs(state, actions)
        featurized.append((np.column_stack([components, prior]), actions.index(actual)))
    return featurized


def _negative_log_likelihood(theta: np.ndarray, data: list[tuple[np.ndarray, int]]) -> tuple[float, np.ndarray]:
    loss = L2 * float(theta @ theta)
    gradient = 2 * L2 * theta
    for features, label in data:
        utility = features @ theta
        utility -= utility.max()
        probabilities = np.exp(utility)
        probabilities /= probabilities.sum()
        loss -= float(np.log(probabilities[label]))
        gradient -= features[label] - probabilities @ features
    return loss / len(data), gradient / len(data)


def fit(data: list[tuple[np.ndarray, int]], use_prior: bool) -> ScoreWeights:
    """Maximum-likelihood weights, rescaled so hp = 1."""
    mask = np.array([use_prior or name != "prior" for name in FEATURES])
    reduced = [(features[:, mask], label) for features, label in data]
    start = np.append(ScoreWeights().vector(), 1.0)[mask]
    result = minimize(_negative_log_likelihood, start, args=(reduced,), jac=True, method="L-BFGS-B")
    theta = np.zeros(len(FEATURES))
    theta[mask] = result.x
    hp = theta[FEATURES.index("hp")]
    if hp <= 0:
        raise ValueError(f"Fitted hp weight is {hp:.4f}; the components no longer mean 'more HP is better'")
    return ScoreWeights(**{name: float(value / hp) for name, value in zip(FEATURES, theta)})


def agreement(data: list[tuple[np.ndarray, int]], weights: ScoreWeights) -> dict[str, float]:
    theta = np.append(weights.vector(), weights.prior)
    top1 = top3 = 0
    for features, label in data:
        order = np.argsort(-(features @ theta), kind="stable")
        top1 += order[0] == label
        top3 += label in order[:3]
    return {"top1": round(top1 / len(data), 4), "top3": round(top3 / len(data), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--fit-sample", type=int, default=4000)
    parser.add_argument("--check-sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/recommender_weights_fit.json"))
    args = parser.parse_args()

    started = time.perf_counter()
    halves = eligible_decisions(load_rows(args.data))
    rng = random.Random(args.seed)
    fit_decisions = rng.sample(halves["fit"], min(args.fit_sample, len(halves["fit"])))
    check_decisions = rng.sample(halves["check"], min(args.check_sample, len(halves["check"])))

    recommender = Recommender(predictor=RankerPredictor(args.model_dir), unseen=load_if_present(args.model_dir))
    fit_data = featurize(recommender, fit_decisions)
    check_data = featurize(recommender, check_decisions)
    print(f"Simulated {len(fit_data)} + {len(check_data)} decisions in {time.perf_counter() - started:.0f}s")

    candidates = {
        "hand_set_defaults": ScoreWeights(),
        "fitted_engine_only": fit(fit_data, use_prior=False),
        "fitted_with_prior": fit(fit_data, use_prior=True),
        "prior_only": ScoreWeights(**{name: 0.0 for name in COMPONENTS}, prior=1.0),
    }
    report = {
        "fitted_at": datetime.now(timezone.utc).isoformat(),
        "data": str(args.data),
        "fit_decisions": len(fit_data),
        "check_decisions": len(check_data),
        "seed": args.seed,
        "notes": [
            "Weights are fitted on half of the validation battles and agreement is measured on the other half.",
            "Agreement with real players is a proxy for good play, not a measure of it.",
            "The test split is not used.",
        ],
        "weights": {name: weights.to_dict() for name, weights in candidates.items()},
        "agreement_check_half": {name: agreement(check_data, weights) for name, weights in candidates.items()},
        "agreement_fit_half": {name: agreement(fit_data, weights) for name, weights in candidates.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    chosen = candidates["fitted_with_prior"]
    weights_path = args.model_dir / WEIGHTS_FILE
    weights_path.write_text(
        json.dumps(
            {
                "weights": chosen.to_dict(),
                "agreement_check_half": report["agreement_check_half"]["fitted_with_prior"],
                "fitted_at": report["fitted_at"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: report[k] for k in ("weights", "agreement_check_half")}, indent=2))
    print(f"Wrote {args.output} and {weights_path}")


if __name__ == "__main__":
    main()
