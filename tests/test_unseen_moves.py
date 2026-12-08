"""Tests for the unseen-move estimate and its use in the engine."""

import pytest

from src.recommendation.engine import Recommender, unseen_move_proxies
from src.recommendation.outcomes import Mon
from src.recommendation.unseen_moves import UnseenMoveModel, build
from tests.test_recommendation import FixedPredictor, _state

MODEL = UnseenMoveModel(
    rates={"0:0": 0.06, "1:0": 0.04, "1:1": 0.2, "2:0": 0.02, "2:1": 0.1, "3:0": 0.01, "3:1": 0.05},
    species_factor={"Rare": 2.0},
    status_share=0.4,
    type_weights={"FIGHTING": 0.5, "GROUND": 0.5},
    move_k=10,
)


class Tables:
    def __init__(self, usual):
        self.usual = usual

    def top_moves(self, species, k):
        return self.usual.get(species, [])[:k]


def test_probability_grows_with_off_meta_reveals_and_rare_species():
    usual = ["Thunderbolt", "Nasty Plot"]
    assert MODEL.probability("Common", ["Thunderbolt"], usual) == pytest.approx(0.04)
    assert MODEL.probability("Common", ["Bulk Up"], usual) == pytest.approx(0.2)
    assert MODEL.probability("Rare", ["Bulk Up"], usual) == pytest.approx(0.4)
    assert MODEL.damaging_probability("Rare", ["Bulk Up"], usual) == pytest.approx(0.24)


def test_full_moveset_leaves_no_unseen_move():
    assert MODEL.probability("Rare", ["A", "B", "C", "D"], []) == 0.0


def test_proxies_follow_the_boosted_attacking_stat():
    special = Mon(species="Thundurus-Therian")  # base SpA 145 > Atk 105
    physical = Mon(species="Thundurus-Therian", boosts={"atk": 2})
    assert unseen_move_proxies(special, MODEL.type_weights) == [("Aura Sphere", 0.5), ("Earth Power", 0.5)]
    assert unseen_move_proxies(physical, MODEL.type_weights) == [("Brick Break", 0.5), ("Earthquake", 0.5)]


def test_build_counts_moves_outside_revealed_and_usual():
    rows = [
        {"label_action_type": "move", "label_target": "Thunderbolt", "active_revealed_moves": [], "active_species": "X"},
        {"label_action_type": "move", "label_target": "Brick Break", "active_revealed_moves": [], "active_species": "X"},
        {"label_action_type": "move", "label_target": "Bulk Up", "active_revealed_moves": [], "active_species": "X"},
        {"label_action_type": "move", "label_target": "Thunderbolt", "active_revealed_moves": [], "active_species": "X"},
        {"label_action_type": "switch", "label_target": "Y", "active_revealed_moves": [], "active_species": "X"},
    ]
    model, summary = build(rows, Tables({"X": ["Thunderbolt"]}), move_k=10)
    assert model.rates == {"0:0": 0.5}
    assert model.status_share == 0.5
    assert model.type_weights == {"FIGHTING": 1.0}
    assert summary["unseen_moves"] == 2


def test_engine_adds_unseen_attacks_and_keeps_probabilities_summing_to_one():
    state = _state()
    state["opponent"]["active"]["revealed_moves"] = ["Bulk Up"]
    predictor = FixedPredictor([
        {"action_type": "move", "target": "Magma Storm", "probability": 0.7},
        {"action_type": "switch", "target": "Toxapex", "probability": 0.3},
    ])
    predictor.tables = Tables({"Heatran": ["Magma Storm"]})
    with_unseen = Recommender(predictor=predictor, unseen=MODEL)
    distribution = with_unseen.opponent_distribution(state)
    unseen = [p for p in distribution if p.get("unseen")]
    assert sum(p["probability"] for p in distribution) == pytest.approx(1.0)
    assert sum(p["probability"] for p in unseen) == pytest.approx(0.2 * 0.6)
    shown = with_unseen.recommend(state)["opponent_predictions"]
    assert {"action_type": "move", "target": "an unrevealed attack", "probability": 0.12} in shown


def test_engine_without_unseen_model_is_unchanged():
    predictor = FixedPredictor([{"action_type": "move", "target": "Magma Storm", "probability": 1.0}])
    distribution = Recommender(predictor=predictor).opponent_distribution(_state())
    assert distribution == [{"action_type": "move", "target": "Magma Storm", "probability": 1.0}]
