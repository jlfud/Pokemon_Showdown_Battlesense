"""Tests for fitting the recommender's score weights to player choices."""

import json

import numpy as np

from src.recommendation.engine import COMPONENTS, ScoreWeights
from src.recommendation.fit_weights import FEATURES, agreement, fit


def _synthetic_choices(true_theta, decisions=3000, actions=5, seed=0):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(decisions):
        features = rng.normal(size=(actions, len(FEATURES)))
        utility = features @ true_theta
        probabilities = np.exp(utility - utility.max())
        probabilities /= probabilities.sum()
        data.append((features, int(rng.choice(actions, p=probabilities))))
    return data


def test_fit_recovers_weights_up_to_hp_scale():
    true = ScoreWeights(hp=2.0, alive=1.0, boosts=0.0, status=0.5, hazards=0.0, threat=1.0, prior=1.5)
    true_theta = np.append(true.vector(), true.prior)
    fitted = fit(_synthetic_choices(true_theta), use_prior=True)
    assert fitted.hp == 1.0
    for name in FEATURES:
        assert abs(getattr(fitted, name) - getattr(true, name) / true.hp) < 0.15, name


def test_fit_without_prior_leaves_prior_at_zero():
    true_theta = np.append(ScoreWeights().vector(), 2.0)
    fitted = fit(_synthetic_choices(true_theta, decisions=500), use_prior=False)
    assert fitted.prior == 0.0


def test_fitted_weights_beat_defaults_on_their_own_choices():
    true = ScoreWeights(hp=1.0, alive=0.0, boosts=2.0, status=0.0, hazards=0.0, threat=0.0, prior=0.0)
    data = _synthetic_choices(np.append(true.vector(), true.prior))
    assert agreement(data, fit(data, use_prior=False))["top1"] > agreement(data, ScoreWeights())["top1"]


def test_weights_round_trip_through_file(tmp_path):
    weights = ScoreWeights(hp=1.0, alive=0.3, boosts=0.2, status=2.6, hazards=2.1, threat=0.4, prior=0.85)
    path = tmp_path / "recommender_weights.json"
    path.write_text(json.dumps({"weights": weights.to_dict()}))
    assert ScoreWeights.load(path) == weights
    assert len(weights.vector()) == len(COMPONENTS)
