"""The extension's history port (extension/state.js) must match the parser.

Each training row holds the history at the start of its turn; the extension
computes it from the protocol log up to that turn's ``|turn|`` line.  This runs
the JS on every such prefix and compares field by field.
"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from src.data.parse_logs import parse_battle
from src.recommendation.engine import HISTORY_FIELDS, opponent_view, player_choice_view
from tests.test_parse_logs import REPLAY

ROOT = Path(__file__).resolve().parents[1]

# Adds an Eject Button, a drag and a faint-then-replacement on top of REPLAY.
LONG_REPLAY = REPLAY + """|-damage|p1a: Heatran|60/100
|upkeep
|turn|4
|switch|p1a: Landorus|Landorus-Therian, M|100/100
|move|p2a: Ferrothorn|Power Whip|p1a: Landorus
|-damage|p1a: Landorus|40/100
|-enditem|p1a: Landorus|Eject Button
|switch|p1a: Heatran|Heatran, F|60/100
|upkeep
|turn|5
|move|p2a: Ferrothorn|Whirlwind|p1a: Heatran
|drag|p1a: Landorus|Landorus-Therian, M|40/100
|move|p1a: Landorus|Earthquake|p2a: Ferrothorn
|upkeep
|turn|6
|move|p1a: Landorus|Stealth Rock|p2a: Ferrothorn
|move|p2a: Ferrothorn|Gyro Ball|p1a: Landorus
|-damage|p1a: Landorus|0 fnt
|faint|p1a: Landorus
|upkeep
|switch|p1a: Heatran|Heatran, F|60/100
|turn|7
|move|p1a: Heatran|Magma Storm|p2a: Ferrothorn
"""


def js_history(lines: list[str]) -> dict:
    script = (
        "const {historyFromLog} = require(process.argv[1]);"
        "let input = ''; process.stdin.on('data', (d) => (input += d));"
        "process.stdin.on('end', () => console.log(JSON.stringify(historyFromLog(JSON.parse(input)))));"
    )
    result = subprocess.run(
        ["node", "-e", script, str(ROOT / "extension" / "state.js")],
        input=json.dumps(lines),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ExtensionHistoryParityTests(unittest.TestCase):
    def check(self, log: str) -> None:
        rows = parse_battle({"id": "t", "formatid": "gen8ou", "rating": 1400, "log": log})
        lines = log.splitlines()
        turn_lines = {int(line.split("|")[2]): i for i, line in enumerate(lines) if line.startswith("|turn|")}
        self.assertTrue(rows)
        for row in rows:
            prefix = lines[: turn_lines[row["turn_number"]] + 1]
            history = js_history(prefix)[row["actor_side"]]
            foe = js_history(prefix)["p2" if row["actor_side"] == "p1" else "p1"]
            where = f"turn {row['turn_number']} {row['actor_side']}"
            for name in HISTORY_FIELDS:
                expected = row[name]
                actual = history[name]
                if name == "times_entered":
                    actual = {species: actual.get(species, 0) for species in expected}
                self.assertEqual(actual, expected, f"{name} at {where}")
            self.assertEqual(foe["last_action_type"], row["opponent_last_action_type"], where)
            self.assertEqual(foe["last_action_target"], row["opponent_last_action_target"], where)

    def test_matches_parser_on_short_replay(self):
        self.check(REPLAY)

    def test_matches_parser_with_forced_switches(self):
        self.check(LONG_REPLAY)

    def test_eject_button_and_drag_are_not_voluntary(self):
        history = js_history(LONG_REPLAY.splitlines())["p1"]
        # Voluntary p1 actions: U-turn, Magma Storm, Taunt, the turn-4 switch, Earthquake,
        # Stealth Rock, Magma Storm.  Only the turn-4 switch was a deliberate switch.
        self.assertEqual((history["voluntary_actions"], history["voluntary_switches"]), (7, 1))
        self.assertEqual(history["times_entered"], {"Landorus-Therian": 3, "Heatran": 3})
        self.assertEqual(history["previous_active"], "Landorus-Therian")
        self.assertEqual(history["active_turns_in"], 1)


class EngineHistoryTests(unittest.TestCase):
    STATE = {
        "turn_number": 5,
        "player": {
            "active": {"species": "Heatran", "moves": ["Magma Storm"]},
            "bench": [{"species": "Landorus-Therian"}],
            "history": {
                "active_turns_in": 2,
                "last_action_type": "move",
                "last_action_target": "Magma Storm",
                "previous_active": "Landorus-Therian",
                "times_entered": {"Landorus-Therian": 1},
                "voluntary_actions": 4,
                "voluntary_switches": 0,
            },
        },
        "opponent": {
            "active": {"species": "Ferrothorn"},
            "bench": [{"species": "Zapdos"}],
            "history": {
                "active_turns_in": 1,
                "last_action_type": "switch",
                "last_action_target": "Ferrothorn",
                "previous_active": "Zapdos",
                "times_entered": {"Zapdos": 2},
                "voluntary_actions": 4,
                "voluntary_switches": 2,
            },
        },
    }

    def test_opponent_view_uses_each_sides_history(self):
        row = opponent_view(self.STATE)
        self.assertEqual(row["active_turns_in"], 1)
        self.assertEqual(row["previous_active"], "Zapdos")
        self.assertEqual(row["times_entered"], {"Zapdos": 2})
        self.assertEqual((row["voluntary_actions"], row["voluntary_switches"]), (4, 2))
        self.assertEqual((row["opponent_last_action_type"], row["opponent_last_action_target"]), ("move", "Magma Storm"))

    def test_player_choice_view_swaps_history(self):
        row = player_choice_view(self.STATE)
        self.assertEqual(row["active_turns_in"], 2)
        self.assertEqual(row["last_action_target"], "Magma Storm")
        self.assertEqual(row["opponent_last_action_type"], "switch")

    def test_missing_history_leaves_fields_out(self):
        state = {**self.STATE, "player": {**self.STATE["player"]}, "opponent": {**self.STATE["opponent"]}}
        del state["player"]["history"], state["opponent"]["history"]
        row = opponent_view(state)
        for name in (*HISTORY_FIELDS, "opponent_last_action_type"):
            self.assertNotIn(name, row)


if __name__ == "__main__":
    unittest.main()
