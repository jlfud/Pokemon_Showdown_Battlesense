"""Tests for lead recommendation at team preview."""

import json
from collections import Counter
from pathlib import Path

import pytest

from src.recommendation.engine import Recommender
from src.recommendation.leads import LeadRates, LeadRecommender, lead_examples
from tests.test_recommendation import FixedPredictor


LOG = "\n".join(
    [
        "|poke|p1|Blacephalon|",
        "|poke|p1|Landorus-Therian, M|",
        "|poke|p1|Garchomp, M|",
        "|poke|p1|Weavile, F|",
        "|poke|p1|Heatran, F|",
        "|poke|p1|Tapu Lele|",
        "|poke|p2|Ferrothorn, M|",
        "|poke|p2|Slowbro, M|",
        "|poke|p2|Clefable, M|",
        "|poke|p2|Tyranitar, M|",
        "|poke|p2|Urshifu-*|",
        "|poke|p2|Zapdos|",
        "|teampreview",
        "|start",
        "|switch|p1a: Lando|Landorus-Therian, M|100/100",
        "|switch|p2a: Fist|Urshifu-Rapid-Strike, M|100/100",
        "|turn|1",
        "|move|p1a: Lando|U-turn|p2a: Fist",
        "|switch|p1a: Chomp|Garchomp, M|100/100",
        "|move|p2a: Fist|Surging Strikes|p1a: Chomp",
        "|turn|2",
        "|move|p1a: Chomp|Earthquake|p2a: Fist",
        "|move|p1a: Chomp|Earthquake|p2a: Fist|[from]move: Sleep Talk",
    ]
)


def test_lead_examples_read_preview_leads_and_moves():
    p1, p2 = lead_examples({"id": "b1", "log": LOG})
    assert p1.lead == "Landorus-Therian" and p1.opponent_lead == "Urshifu-*"
    assert p2.lead == "Urshifu-*" and p2.lead_forme == "Urshifu-Rapid-Strike"
    assert p1.moves == {"Landorus-Therian": ["U-turn"], "Garchomp": ["Earthquake"]}  # called moves skipped
    assert len(p1.team) == 6 and p1.opponent_team[4] == "Urshifu-*"
    assert lead_examples({"id": "b2", "log": "|poke|p1|Garchomp|"}) == []


def test_lead_rates_normalise_over_the_team_and_resolve_formes():
    rates = LeadRates()
    for example in lead_examples({"id": "b1", "log": LOG}):
        rates.add(example)
    team = ["Landorus-Therian", "Garchomp", "Weavile", "Heatran", "Tapu Lele", "Blacephalon"]
    probabilities = rates.probabilities(team)
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[0] == probabilities.max()  # the one that led
    assert rates.resolve("Urshifu-*") == "Urshifu-Rapid-Strike"
    assert rates.rate("Urshifu-Rapid-Strike") == rates.rate("Urshifu-*")
    assert LeadRates.from_dict(json.loads(json.dumps(rates.to_dict()))).rate("Garchomp") == rates.rate("Garchomp")


def _leader(prior=0.0):
    predictor = FixedPredictor([{"action_type": "move", "target": "Earthquake", "probability": 1.0}])
    rates = LeadRates(Counter({"Garchomp": 10, "Heatran": 10}), Counter({"Garchomp": 1, "Heatran": 9}))
    return LeadRecommender(Recommender(predictor=predictor), rates, prior=prior)


def test_recommend_ranks_all_six_and_reports_opponent_leads():
    result = _leader().recommend(json.loads(Path("examples/lead_state.json").read_text()))
    assert len(result["leads"]) == 6
    assert result["recommended"] == result["leads"][0]
    assert [item["rank"] for item in result["leads"]] == list(range(1, 7))
    scores = [item["score"] for item in result["leads"]]
    assert scores == sorted(scores, reverse=True)
    assert result["opponent_leads"][0]["species"] == "Heatran"  # highest lead rate
    assert sum(item["probability"] for item in result["opponent_leads"]) == pytest.approx(1.0, abs=1e-3)


def test_prior_favours_the_usual_lead():
    state = {
        "player": {"team": [{"species": "Garchomp", "moves": ["Earthquake"]}, {"species": "Heatran", "moves": ["Earthquake"]}]},
        "opponent": {"team": [{"species": "Garchomp"}, {"species": "Heatran"}]},
    }
    assert _leader(prior=100.0).recommend(state)["recommended"]["species"] == "Heatran"


def test_empty_team_is_rejected():
    with pytest.raises(ValueError):
        _leader().recommend({"player": {"team": []}, "opponent": {"team": [{"species": "Heatran"}]}})
