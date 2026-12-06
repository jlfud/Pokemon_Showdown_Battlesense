"""Simplified one-turn Gen 8 battle simulation for scoring candidate actions.

This is a deliberately small expected-value model, not a full simulator.  It
uses base stats with a standard spread (level 100, 31 IVs, 84 EVs, neutral
nature), the Gen 8 damage formula with the average damage roll, accuracy and
multi-hit averages, STAB, type effectiveness, weather, burn, paralysis,
priority, speed order, Protect, drain, recoil, healing, stat boosts, status
moves and entry hazards.  Items, abilities, terrain, crits and secondary
effects are ignored.

HP is always a fraction of the Pokemon's maximum HP (0.0-1.0).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from src.data.game_data import base_stats, effectiveness, move_entry, species_types, to_id


LEVEL = 100
AVERAGE_ROLL = 0.925
BOOST_STATS = ("atk", "def", "spa", "spd", "spe")
HAZARDS = ("stealth_rock", "spikes", "toxic_spikes", "sticky_web")
HAZARD_MAX = {"stealth_rock": 1, "spikes": 3, "toxic_spikes": 2, "sticky_web": 1}
SIDE_CONDITION_TO_HAZARD = {
    "stealthrock": "stealth_rock",
    "spikes": "spikes",
    "toxicspikes": "toxic_spikes",
    "stickyweb": "sticky_web",
}
SPIKES_DAMAGE = {0: 0.0, 1: 1 / 8, 2: 1 / 6, 3: 1 / 4}
STATUS_IMMUNE_TYPES = {
    "brn": {"FIRE"},
    "par": {"ELECTRIC"},
    "tox": {"POISON", "STEEL"},
    "psn": {"POISON", "STEEL"},
}
STATUS_CHIP = {"tox": 1 / 8, "psn": 1 / 8, "brn": 1 / 16}
# Average number of hits for 2-5 hit moves in Gen 8.
MULTIHIT_2_TO_5 = 3.1


@dataclass
class Mon:
    species: str
    hp: float = 1.0
    status: str = "none"
    boosts: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Mon":
        return cls(
            species=data["species"],
            hp=float(data.get("hp", 1.0)),
            status=data.get("status", "none") or "none",
            boosts={stat: int(value) for stat, value in (data.get("boosts") or {}).items()},
        )

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def types(self) -> tuple[str, ...]:
        return species_types(self.species)


@dataclass
class Side:
    active: Mon
    bench: list[Mon]
    hazards: dict[str, int]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Side":
        hazards = {name: int((data.get("side_conditions") or {}).get(name, 0)) for name in HAZARDS}
        return cls(
            active=Mon.from_dict(data["active"]),
            bench=[Mon.from_dict(mon) for mon in data.get("bench", [])],
            hazards=hazards,
        )

    def team(self) -> list[Mon]:
        return [self.active, *self.bench]

    def living(self) -> int:
        return sum(mon.alive for mon in self.team())


def _stat(species: str, stat: str) -> float:
    stats = base_stats(species) or {"hp": 80, "atk": 80, "def": 80, "spa": 80, "spd": 80, "spe": 80}
    if stat == "hp":
        return 2 * stats["hp"] + 162.0
    return 2 * stats[stat] + 57.0


def _boost_multiplier(stage: int) -> float:
    stage = max(-6, min(6, stage))
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


def effective_stat(mon: Mon, stat: str) -> float:
    value = _stat(mon.species, stat) * _boost_multiplier(mon.boosts.get(stat, 0))
    if stat == "spe" and mon.status == "par":
        value *= 0.5
    return value


def _accuracy(entry: dict[str, Any]) -> float:
    accuracy = entry.get("accuracy", 100)
    return 1.0 if accuracy is True else float(accuracy) / 100


def _hits(entry: dict[str, Any]) -> float:
    multihit = entry.get("multihit")
    if multihit is None:
        return 1.0
    if isinstance(multihit, (list, tuple)):
        return MULTIHIT_2_TO_5 if tuple(multihit) == (2, 5) else sum(multihit) / 2
    return float(multihit)


def _weather_modifier(move_type: str, weather: str) -> float:
    weather = to_id(weather or "none")
    if weather in {"sunnyday", "sun", "desolateland"}:
        return {"FIRE": 1.5, "WATER": 0.5}.get(move_type, 1.0)
    if weather in {"raindance", "rain", "primordialsea"}:
        return {"WATER": 1.5, "FIRE": 0.5}.get(move_type, 1.0)
    return 1.0


def damage_fraction(attacker: Mon, defender: Mon, move: str, weather: str = "none") -> float:
    """Expected damage as a fraction of the defender's max HP (accuracy included)."""
    entry = move_entry(move)
    if entry is None or entry.get("category") == "Status":
        return 0.0
    defender_max = _stat(defender.species, "hp")
    if entry.get("damage") == "level":
        return _accuracy(entry) * LEVEL / defender_max * float(effectiveness(entry["type"].upper(), defender.types) > 0)
    power = float(entry.get("basePower") or 0) or 80.0  # weight/HP-based moves
    physical = entry["category"] == "Physical"
    offense_stat = entry.get("overrideOffensiveStat") or ("atk" if physical else "spa")
    offense_mon = defender if entry.get("overrideOffensivePokemon") == "target" else attacker
    defense_stat = entry.get("overrideDefensiveStat") or ("def" if physical else "spd")
    attack = effective_stat(offense_mon, offense_stat)
    defense = effective_stat(defender, defense_stat)
    base = (2 * LEVEL / 5 + 2) * power * attack / defense / 50 + 2
    move_type = entry["type"].upper()
    modifier = AVERAGE_ROLL * _weather_modifier(move_type, weather)
    modifier *= 1.5 if move_type in attacker.types else 1.0
    modifier *= effectiveness(move_type, defender.types)
    if physical and attacker.status == "brn":
        modifier *= 0.5
    return base * modifier * _hits(entry) * _accuracy(entry) / defender_max


def entry_hazard_damage(mon: Mon, hazards: dict[str, int]) -> float:
    damage = 0.0
    if hazards.get("stealth_rock"):
        damage += effectiveness("ROCK", mon.types) / 8
    if "FLYING" not in mon.types:
        damage += SPIKES_DAMAGE[min(3, hazards.get("spikes", 0))]
    return damage


def _status_immune(mon: Mon, status: str) -> bool:
    return bool(STATUS_IMMUNE_TYPES.get(status, set()) & set(mon.types))


def _priority(action: tuple[str, str]) -> float:
    kind, target = action
    if kind == "switch":
        return 10.0
    entry = move_entry(target)
    return float(entry.get("priority", 0)) if entry else 0.0


@dataclass
class TurnResult:
    player: Side
    opponent: Side
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    events: list[str] = field(default_factory=list)


def _switch(side: Side, target: str) -> None:
    for index, mon in enumerate(side.bench):
        if mon.species == target and mon.alive:
            outgoing = side.active
            outgoing.boosts = {}
            side.active = mon
            side.bench[index] = outgoing
            side.active.hp = max(0.0, side.active.hp - entry_hazard_damage(side.active, side.hazards))
            if side.hazards.get("toxic_spikes") and side.active.status == "none":
                if "POISON" not in side.active.types and "FLYING" not in side.active.types:
                    side.active.status = "tox" if side.hazards["toxic_spikes"] >= 2 else "psn"
            return
    raise ValueError(f"{target} is not a living bench Pokemon")


def _use_move(
    user: Side, target: Side, move: str, weather: str, protected: bool, result: TurnResult, is_player: bool
) -> bool:
    """Apply one move; returns True when the move was a successful Protect."""
    attacker, defender = user.active, target.active
    if not attacker.alive:
        return False
    entry = move_entry(move)
    if entry is None:
        return False
    act = {"slp": 1 / 3, "par": 0.75}.get(attacker.status, 1.0)
    if entry.get("stallingMove"):
        return True
    accuracy = _accuracy(entry)
    hits_target = entry.get("target") not in {"self", "allySide", "allyTeam"}
    if hits_target and protected:
        return False

    dealt = 0.0
    if entry.get("category") != "Status" and defender.alive:
        dealt = min(defender.hp, act * damage_fraction(attacker, defender, move, weather))
        defender.hp -= dealt
        if is_player:
            result.damage_dealt += dealt
        else:
            result.damage_taken += dealt
        ratio = _stat(defender.species, "hp") / _stat(attacker.species, "hp")
        if entry.get("drain"):
            numerator, denominator = entry["drain"]
            attacker.hp = min(1.0, attacker.hp + dealt * ratio * numerator / denominator)
        if entry.get("recoil"):
            numerator, denominator = entry["recoil"]
            attacker.hp = max(0.0, attacker.hp - dealt * ratio * numerator / denominator)

    if entry.get("heal"):
        numerator, denominator = entry["heal"]
        attacker.hp = min(1.0, attacker.hp + act * numerator / denominator)

    self_boosts = (
        entry.get("boosts") if entry.get("target") == "self" else None
    ) or (entry.get("self") or {}).get("boosts") or (entry.get("selfBoost") or {}).get("boosts")
    if self_boosts and attacker.alive:
        for stat, change in self_boosts.items():
            if stat in BOOST_STATS:
                attacker.boosts[stat] = max(-6, min(6, attacker.boosts.get(stat, 0) + round(change * act)))
    elif entry.get("boosts") and hits_target and defender.alive and act * accuracy >= 0.5:
        for stat, change in entry["boosts"].items():
            if stat in BOOST_STATS:
                defender.boosts[stat] = max(-6, min(6, defender.boosts.get(stat, 0) + change))

    status = entry.get("status")
    if status and defender.alive and defender.status == "none" and not _status_immune(defender, status):
        if act * accuracy >= 0.5:
            defender.status = status

    hazard = SIDE_CONDITION_TO_HAZARD.get(to_id(entry.get("sideCondition") or ""))
    if hazard and act * accuracy >= 0.5:
        target.hazards[hazard] = min(HAZARD_MAX[hazard], target.hazards.get(hazard, 0) + 1)
    if to_id(move) in {"rapidspin", "defog", "courtchange"} and act >= 0.5:
        user.hazards = {name: 0 for name in HAZARDS}
        if to_id(move) == "defog":
            target.hazards = {name: 0 for name in HAZARDS}
    return False


def _run_order(
    player: Side,
    opponent: Side,
    player_action: tuple[str, str],
    opponent_action: tuple[str, str],
    weather: str,
    player_first: bool,
) -> TurnResult:
    player, opponent = copy.deepcopy(player), copy.deepcopy(opponent)
    result = TurnResult(player, opponent)
    # Switches always happen before moves.
    if player_action[0] == "switch":
        _switch(player, player_action[1])
    if opponent_action[0] == "switch":
        _switch(opponent, opponent_action[1])

    movers = []
    if player_action[0] == "move":
        movers.append((True, player_action[1]))
    if opponent_action[0] == "move":
        movers.append((False, opponent_action[1]))
    if len(movers) == 2 and not player_first:
        movers.reverse()

    protected = {True: False, False: False}
    for is_player, move in movers:
        user, target = (player, opponent) if is_player else (opponent, player)
        if _use_move(user, target, move, weather, protected[not is_player], result, is_player):
            protected[is_player] = True

    for side in (player, opponent):
        mon = side.active
        if mon.alive and mon.status in STATUS_CHIP:
            mon.hp = max(0.0, mon.hp - STATUS_CHIP[mon.status])
    return result


def simulate_turn(
    player: Side,
    opponent: Side,
    player_action: tuple[str, str],
    opponent_action: tuple[str, str],
    weather: str = "none",
) -> list[tuple[float, TurnResult]]:
    """Possible results of one turn with their probabilities (speed ties split 50/50)."""
    player_priority, opponent_priority = _priority(player_action), _priority(opponent_action)
    if player_priority != opponent_priority:
        return [(1.0, _run_order(player, opponent, player_action, opponent_action, weather, player_priority > opponent_priority))]
    # Speed is compared after switches, using whoever will be on the field.
    player_mon = _incoming(player, player_action)
    opponent_mon = _incoming(opponent, opponent_action)
    player_speed, opponent_speed = effective_stat(player_mon, "spe"), effective_stat(opponent_mon, "spe")
    if player_speed != opponent_speed:
        return [(1.0, _run_order(player, opponent, player_action, opponent_action, weather, player_speed > opponent_speed))]
    return [
        (0.5, _run_order(player, opponent, player_action, opponent_action, weather, True)),
        (0.5, _run_order(player, opponent, player_action, opponent_action, weather, False)),
    ]


def _incoming(side: Side, action: tuple[str, str]) -> Mon:
    if action[0] == "switch":
        for mon in side.bench:
            if mon.species == action[1]:
                return mon
    return side.active
