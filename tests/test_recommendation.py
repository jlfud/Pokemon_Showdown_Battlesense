"""Tests for the one-turn simulator and expected-value recommender."""

import json
from pathlib import Path

import pytest

from src.recommendation.engine import Recommender, opponent_view, player_actions
from src.recommendation.outcomes import Mon, Side, damage_fraction, entry_hazard_damage, simulate_turn


EXAMPLE = Path("examples/recommend_state.json")


class FixedPredictor:
    """Stand-in for the ranker: returns a fixed opponent distribution."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.seen = None

    def predict(self, state, top_k=3):
        self.seen = state
        return self.predictions[:top_k]


def _state():
    return json.loads(EXAMPLE.read_text())


def _side(active, bench=(), hazards=None):
    return Side(active=active, bench=list(bench), hazards={"stealth_rock": 0, "spikes": 0, "toxic_spikes": 0, "sticky_web": 0, **(hazards or {})})


def test_type_effectiveness_drives_damage():
    garchomp, heatran = Mon("Garchomp"), Mon("Heatran")
    assert damage_fraction(garchomp, heatran, "Earthquake") > 3 * damage_fraction(garchomp, heatran, "Scale Shot")
    assert damage_fraction(garchomp, Mon("Corviknight"), "Earthquake") == 0.0
    assert damage_fraction(garchomp, heatran, "Swords Dance") == 0.0


def test_stealth_rock_damage_scales_with_rock_weakness():
    rocks = {"stealth_rock": 1}
    assert entry_hazard_damage(Mon("Charizard"), rocks) == pytest.approx(0.5)
    assert entry_hazard_damage(Mon("Ferrothorn"), rocks) == pytest.approx(0.0625)


def test_faster_pokemon_ko_prevents_slower_move():
    player = _side(Mon("Garchomp", hp=1.0))
    opponent = _side(Mon("Heatran", hp=0.2))
    [(probability, result)] = simulate_turn(player, opponent, ("move", "Earthquake"), ("move", "Magma Storm"))
    assert probability == 1.0
    assert not result.opponent.active.alive
    assert result.damage_taken == 0.0


def test_switch_happens_before_attack_and_takes_hazards():
    player = _side(Mon("Garchomp"), bench=[Mon("Corviknight")], hazards={"stealth_rock": 1})
    opponent = _side(Mon("Heatran"))
    [(_, result)] = simulate_turn(player, opponent, ("switch", "Corviknight"), ("move", "Earth Power"))
    assert result.player.active.species == "Corviknight"
    assert result.damage_taken == 0.0  # Flying type is immune to Earth Power
    assert result.player.active.hp == pytest.approx(1 - 1 / 8)


def test_protect_blocks_damage():
    player = _side(Mon("Garchomp"))
    opponent = _side(Mon("Heatran"))
    [(_, result)] = simulate_turn(player, opponent, ("move", "Earthquake"), ("move", "Protect"))
    assert result.damage_dealt == 0.0


def test_player_actions_skip_fainted_bench():
    actions = player_actions(_state())
    assert ("move", "Earthquake") in actions
    assert ("switch", "Corviknight") in actions
    assert ("switch", "Dragapult") not in actions
    assert len(actions) == 7


def test_opponent_view_puts_opponent_in_active_slot():
    row = opponent_view(_state())
    assert row["active_species"] == "Heatran"
    assert row["opponent_species"] == "Garchomp"
    assert row["opponent_revealed_moves"] == ["Earthquake"]
    assert row["own_spikes"] == 1 and row["opponent_stealth_rock"] == 1
    assert row["team_remaining"] == 5 and row["opponent_remaining"] == 4


def test_recommends_super_effective_ko_move():
    predictor = FixedPredictor(
        [
            {"action_type": "move", "target": "Magma Storm", "probability": 0.5},
            {"action_type": "switch", "target": "Landorus-Therian", "probability": 0.3},
            {"action_type": "move", "target": "Earth Power", "probability": 0.2},
        ]
    )
    result = Recommender(predictor=predictor).recommend(_state())
    assert predictor.seen["active_species"] == "Heatran"
    best = result["recommended"]
    assert (best["action_type"], best["target"]) == ("move", "Earthquake")
    assert best["ko_probability"] > 0.5
    values = [item["expected_value"] for item in result["recommendations"]]
    assert values == sorted(values, reverse=True)
    assert sum(p["probability"] for p in result["opponent_predictions"]) == pytest.approx(1.0)


def test_switch_recommended_when_staying_in_loses():
    state = _state()
    state["player"]["active"].update({"species": "Ferrothorn", "hp": 0.3, "moves": ["Power Whip", "Leech Seed", "Spikes", "Knock Off"]})
    state["opponent"]["active"].update({"species": "Heatran", "hp": 1.0})
    predictor = FixedPredictor([{"action_type": "move", "target": "Magma Storm", "probability": 1.0}])
    best = Recommender(predictor=predictor).recommend(state)["recommended"]
    assert best["action_type"] == "switch"
    assert best["target"] in {"Toxapex", "Clefable"}  # both resist Fire


@pytest.mark.skipif(not Path("models/v2_ranker_model.json").exists(), reason="ranker not trained")
def test_end_to_end_with_trained_ranker():
    result = Recommender().recommend(_state())
    assert result["recommended"] is not None
    assert len(result["recommendations"]) == 7


def test_fainted_opponent_can_only_switch():
    state = _state()
    state["player"]["active"].update(hp=0.0, moves=[])
    state["opponent"]["active"]["hp"] = 0.0
    predictor = FixedPredictor(
        [
            {"action_type": "move", "target": "Magma Storm", "probability": 0.6},
            {"action_type": "switch", "target": "Ferrothorn", "probability": 0.4},
        ]
    )
    result = Recommender(predictor=predictor).recommend(state)
    assert [(p["action_type"], p["target"]) for p in result["opponent_predictions"]] == [("switch", "Ferrothorn")]
    assert all(item["action_type"] == "switch" for item in result["recommendations"])

    # Nothing predicted for the bench: spread evenly over the living bench.
    result = Recommender(predictor=FixedPredictor(predictor.predictions[:1])).recommend(state)
    assert len(result["opponent_predictions"]) == 4
