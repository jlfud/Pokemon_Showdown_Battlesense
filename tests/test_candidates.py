import math
import unittest

from src.models.candidates import (
    FEATURE_NAMES,
    FrequencyTables,
    candidate_actions,
    candidate_features,
)


def _row(**overrides):
    row = {
        "battle_id": "b1",
        "turn_number": 5,
        "active_species": "Garchomp",
        "active_hp": 0.8,
        "active_status": "none",
        "active_last_move": "Earthquake",
        "active_revealed_moves": ["Earthquake"],
        "opponent_species": "Corviknight",
        "opponent_hp": 1.0,
        "opponent_status": "none",
        "opponent_revealed_moves": ["Brave Bird"],
        "team_remaining": 6,
        "opponent_remaining": 6,
        "available_switches": ["Heatran", "Toxapex"],
        "bench_hp": {"Heatran": 0.5, "Toxapex": 1.0},
        "bench_status": {"Heatran": "none", "Toxapex": "tox"},
        "label_action_type": "move",
        "label_target": "Earthquake",
    }
    for stat in ("atk", "def", "spa", "spd", "spe"):
        row[f"active_{stat}_boost"] = 0
        row[f"opponent_{stat}_boost"] = 0
    for hazard in ("stealth_rock", "spikes", "toxic_spikes", "sticky_web"):
        row[f"own_{hazard}"] = 0
        row[f"opponent_{hazard}"] = 0
    row.update(overrides)
    return row


def _tables(*rows):
    tables = FrequencyTables()
    for row in rows:
        tables.add(row)
    return tables


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.tables = _tables(
            _row(label_target="Earthquake"),
            _row(label_target="Swords Dance"),
            _row(label_target="Scale Shot"),
            _row(label_action_type="switch", label_target="Heatran"),
        )

    def test_candidates_combine_revealed_and_common_moves_with_bench(self):
        actions = candidate_actions(_row(), self.tables, move_k=10)
        self.assertEqual(
            actions,
            [
                ("move", "Earthquake"),
                ("move", "Swords Dance"),
                ("move", "Scale Shot"),
                ("switch", "Heatran"),
                ("switch", "Toxapex"),
            ],
        )

    def test_full_revealed_moveset_excludes_other_moves(self):
        revealed = ["Earthquake", "Fire Fang", "Stealth Rock", "Dragon Tail"]
        actions = candidate_actions(_row(active_revealed_moves=revealed), self.tables)
        self.assertEqual([target for kind, target in actions if kind == "move"], revealed)

    def test_out_of_fold_tables_remove_only_that_fold(self):
        fold = _tables(_row(label_target="Swords Dance"))
        out_of_fold = self.tables - fold
        self.assertEqual(out_of_fold.move_species["Garchomp"]["Swords Dance"], 0)
        self.assertEqual(out_of_fold.move_species["Garchomp"]["Earthquake"], 1)
        self.assertEqual(out_of_fold.switch_species["Garchomp"]["Heatran"], 1)

    def test_features_cover_matchups_and_leave_other_kind_missing(self):
        actions = [("move", "Earthquake"), ("switch", "Heatran")]
        move_row, switch_row = candidate_features(_row(), actions, self.tables)
        self.assertEqual(len(move_row), len(FEATURE_NAMES))
        feature = dict(zip(FEATURE_NAMES, move_row))
        self.assertEqual(feature["move_is_last"], 1.0)
        self.assertEqual(feature["move_effectiveness"], 0.0)  # Ground vs Flying
        self.assertTrue(math.isnan(feature["switch_hp"]))
        feature = dict(zip(FEATURE_NAMES, switch_row))
        self.assertEqual(feature["is_switch"], 1.0)
        self.assertEqual(feature["switch_hp"], 0.5)
        self.assertEqual(feature["switch_threatened"], 0.5)  # Flying/Steel vs Fire/Steel
        self.assertTrue(math.isnan(feature["move_is_last"]))


if __name__ == "__main__":
    unittest.main()


class SwitchFeatureTests(unittest.TestCase):
    """Switch-target features added for the 50k-battle ranker."""

    def _features(self, tables, row=None):
        row = row or _row()
        actions = candidate_actions(row, tables, move_k=10)
        vectors = candidate_features(row, actions, tables)
        return {action: dict(zip(FEATURE_NAMES, vector)) for action, vector in zip(actions, vectors)}

    def test_rate_when_available_prefers_the_pokemon_players_pick(self):
        # Against Corviknight, players with both on the bench always pick Heatran.
        switch = dict(label_action_type="switch", label_target="Heatran")
        tables = _tables(*[_row(**switch) for _ in range(20)])
        features = self._features(tables)
        heatran, toxapex = features[("switch", "Heatran")], features[("switch", "Toxapex")]
        self.assertGreater(
            heatran["switch_rate_available_vs_opponent"], toxapex["switch_rate_available_vs_opponent"]
        )
        self.assertEqual(heatran["switch_rank_by_available_rate"], 0.0)
        self.assertEqual(toxapex["switch_rank_by_available_rate"], 1.0)

    def test_matchup_features_reflect_types(self):
        features = self._features(_tables(_row()))
        heatran = features[("switch", "Heatran")]
        # Heatran (Fire/Steel) resists Corviknight's Flying and Steel attacks.
        self.assertGreaterEqual(heatran["switch_resisted_attack_types"], 2.0)
        self.assertEqual(heatran["switch_option_count"], 2.0)
        self.assertIn(heatran["switch_outspeeds_opponent"], (0.0, 0.5, 1.0))

    def test_move_rows_leave_switch_features_missing(self):
        features = self._features(_tables(_row()))
        earthquake = features[("move", "Earthquake")]
        self.assertTrue(math.isnan(earthquake["switch_rate_available_vs_opponent"]))

    def test_old_table_files_without_availability_still_load(self):
        artifact = _tables(_row()).to_dict()
        del artifact["available_vs_opponent"], artifact["available_species"]
        tables = FrequencyTables.from_dict(artifact)
        self.assertEqual(len(tables.available_vs_opponent), 0)


class HistoryFeatureTests(unittest.TestCase):
    def _features(self, row):
        tables = _tables(_row())
        actions = candidate_actions(row, tables, move_k=10)
        vectors = candidate_features(row, actions, tables)
        return {action: dict(zip(FEATURE_NAMES, vector)) for action, vector in zip(actions, vectors)}

    def test_history_fields_become_features(self):
        row = _row(
            active_turns_in=3,
            last_action_type="switch",
            opponent_last_action_type="move",
            voluntary_actions=6,
            voluntary_switches=3,
            previous_active="Toxapex",
            times_entered={"Heatran": 2, "Toxapex": 1},
        )
        features = self._features(row)
        earthquake = features[("move", "Earthquake")]
        self.assertEqual(earthquake["active_turns_in"], 3.0)
        self.assertEqual(earthquake["last_action_was_switch"], 1.0)
        self.assertEqual(earthquake["opponent_last_action_was_switch"], 0.0)
        self.assertAlmostEqual(earthquake["player_switch_rate_so_far"], (3 + 4 * 0.25) / (6 + 4))
        self.assertEqual(features[("switch", "Toxapex")]["switch_is_previous_active"], 1.0)
        self.assertEqual(features[("switch", "Heatran")]["switch_is_previous_active"], 0.0)
        self.assertEqual(features[("switch", "Heatran")]["switch_times_entered"], 2.0)

    def test_rows_without_history_leave_it_missing(self):
        features = self._features(_row())
        earthquake = features[("move", "Earthquake")]
        for name in ("active_turns_in", "last_action_was_switch", "player_switch_rate_so_far"):
            self.assertTrue(math.isnan(earthquake[name]), name)
        self.assertTrue(math.isnan(features[("switch", "Heatran")]["switch_is_previous_active"]))


class DangerFeatureTests(unittest.TestCase):
    def _features(self, row):
        tables = _tables(_row())
        actions = candidate_actions(row, tables, move_k=10)
        vectors = candidate_features(row, actions, tables)
        return {action: dict(zip(FEATURE_NAMES, vector)) for action, vector in zip(actions, vectors)}

    def test_low_hp_active_is_in_ko_range(self):
        healthy = self._features(_row(active_hp=1.0))[("move", "Earthquake")]
        weak = self._features(_row(active_hp=0.05))[("move", "Earthquake")]
        self.assertEqual(weak["active_in_ko_range"], 1.0)
        self.assertEqual(healthy["opponent_best_damage"], weak["opponent_best_damage"])
        self.assertGreater(healthy["opponent_best_damage"], 0.0)

    def test_speed_boost_changes_who_moves_first(self):
        slow = self._features(_row(active_spe_boost=-6))[("move", "Earthquake")]
        fast = self._features(_row(active_spe_boost=6))[("move", "Earthquake")]
        self.assertEqual(slow["active_outspeeds"], 0.0)
        self.assertEqual(fast["active_outspeeds"], 1.0)

    def test_move_damage_respects_immunity(self):
        # Corviknight is Flying: Earthquake does nothing.
        features = self._features(_row())
        self.assertEqual(features[("move", "Earthquake")]["move_damage"], 0.0)
        self.assertEqual(features[("move", "Earthquake")]["move_kos"], 0.0)
