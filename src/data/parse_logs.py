"""Parse Pokemon Showdown singles logs into turn-level action examples.

The parser creates at most one example per side per turn.  Features are copied
from the state at the ``|turn|`` marker, before either player's choice is
revealed.  Forced replacements, pivot-move switches, item- or ability-forced
switches, and moves the player did not select (lock-ins, reflected or copied
moves) are state updates, not training labels.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


SIDES = ("p1", "p2")
BOOST_STATS = ("atk", "def", "spa", "spd", "spe")
HAZARD_LIMITS = {
    "stealth_rock": 1,
    "spikes": 3,
    "toxic_spikes": 2,
    "sticky_web": 1,
}
# Item and ability activations that force the holder out mid-turn.
FORCED_SWITCH_ITEMS = {"Eject Button", "Eject Pack"}
FORCED_SWITCH_ABILITIES = {"ability: Emergency Exit", "ability: Wimp Out"}
# ``[from]`` sources whose move still belongs to the user's own moveset.
OWN_MOVE_SOURCES = {"lockedmove", "Sleep Talk"}


@dataclass
class PokemonState:
    species: str = "unknown"
    nickname: str = "unknown"
    hp: float = -1.0
    status: str = "none"
    boosts: dict[str, int] = field(
        default_factory=lambda: {stat: 0 for stat in BOOST_STATS}
    )
    last_move: str = "none"


@dataclass
class BattleState:
    active: dict[str, PokemonState] = field(
        default_factory=lambda: {side: PokemonState() for side in SIDES}
    )
    remaining: dict[str, int] = field(default_factory=lambda: {side: 6 for side in SIDES})
    team_size: dict[str, int] = field(default_factory=lambda: {side: 6 for side in SIDES})
    preview: dict[str, list[str]] = field(
        default_factory=lambda: {side: [] for side in SIDES}
    )
    players: dict[str, str] = field(
        default_factory=lambda: {"p1": "unknown", "p2": "unknown"}
    )
    player_ratings: dict[str, float] = field(
        default_factory=lambda: {"p1": -1.0, "p2": -1.0}
    )
    weather: str = "none"
    terrain: str = "none"
    hazards: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            side: {hazard: 0 for hazard in HAZARD_LIMITS} for side in SIDES
        }
    )
    fainted: set[str] = field(default_factory=set)
    fainted_species: dict[str, set[str]] = field(
        default_factory=lambda: {side: set() for side in SIDES}
    )
    needs_replacement: set[str] = field(default_factory=set)
    revealed_moves: dict[str, dict[str, set[str]]] = field(
        default_factory=lambda: {side: {} for side in SIDES}
    )
    # HP and status of Pokemon that have left the field, keyed by team-preview
    # name.  Pokemon never sent out are at full HP with no status.
    bench: dict[str, dict[str, tuple[float, str]]] = field(
        default_factory=lambda: {side: {} for side in SIDES}
    )
    nicknames: dict[str, dict[str, str]] = field(
        default_factory=lambda: {side: {} for side in SIDES}
    )
    # Battle history, all from earlier turns.
    turn: int = 0
    active_since_turn: dict[str, int] = field(default_factory=lambda: {side: 0 for side in SIDES})
    # Times each team-preview Pokemon has entered the field (any switch, drag or replacement).
    times_entered: dict[str, dict[str, int]] = field(
        default_factory=lambda: {side: {} for side in SIDES}
    )
    # The Pokemon most recently switched out by each side.
    previous_active: dict[str, str] = field(default_factory=lambda: {side: "none" for side in SIDES})
    # Each side's last deliberate action (one per turn, as labelled) and running counts.
    last_action: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {side: ("none", "none") for side in SIDES}
    )
    voluntary_actions: dict[str, int] = field(default_factory=lambda: {side: 0 for side in SIDES})
    voluntary_switches: dict[str, int] = field(default_factory=lambda: {side: 0 for side in SIDES})


def _side_from_ident(value: str) -> str | None:
    side = value.strip()[:2]
    return side if side in SIDES else None


def _nickname_from_ident(value: str) -> str:
    return value.split(":", 1)[1].strip() if ":" in value else value.strip()


def _species_from_details(details: str) -> str:
    species = details.split(",", 1)[0].strip()
    return species or "unknown"


def _canonical_team_species(species: str, preview: list[str]) -> str:
    """Map revealed or transformed battle formes back to a team-preview entry."""
    if species in preview:
        return species
    for candidate in preview:
        base = candidate.removesuffix("-*")
        if candidate.endswith("-*") and (
            species == base or species.startswith(f"{base}-")
        ):
            return candidate
        if species.startswith(f"{candidate}-") and species.split("-")[-1] in {
            "Busted",
            "Noice",
        }:
            return candidate
    return species


def _condition(condition: str) -> tuple[float, str, bool]:
    """Return HP fraction, status and fainted flag from a condition string."""
    parts = condition.strip().split()
    hp = -1.0
    status = "none"
    fainted = "fnt" in parts
    if parts:
        hp_part = parts[0]
        if "/" in hp_part:
            numerator, denominator = hp_part.split("/", 1)
            try:
                hp = float(numerator) / float(denominator)
            except (ValueError, ZeroDivisionError):
                hp = -1.0
        elif hp_part == "0":
            hp = 0.0
    for token in parts[1:]:
        if token not in {"fnt"}:
            status = token
            break
    return hp, status, fainted


def _slug(effect: str) -> str:
    value = effect.lower().strip()
    for prefix in ("move: ", "ability: "):
        if value.startswith(prefix):
            value = value[len(prefix) :]
    return value.replace(" ", "").replace("-", "")


def _hazard_name(effect: str) -> str | None:
    normalized = _slug(effect)
    return {
        "stealthrock": "stealth_rock",
        "spikes": "spikes",
        "toxicspikes": "toxic_spikes",
        "stickyweb": "sticky_web",
    }.get(normalized)


def _terrain_name(effect: str) -> str | None:
    normalized = _slug(effect)
    for terrain in ("electricterrain", "grassyterrain", "psychicterrain", "mistyterrain"):
        if normalized == terrain:
            return terrain.removesuffix("terrain")
    return None


def _perspective_features(snapshot: BattleState, actor: str) -> dict[str, Any]:
    opponent = "p2" if actor == "p1" else "p1"
    own = snapshot.active[actor]
    foe = snapshot.active[opponent]
    own_species = _canonical_team_species(own.species, snapshot.preview[actor])
    foe_species = _canonical_team_species(foe.species, snapshot.preview[opponent])
    revealed = sorted(snapshot.revealed_moves[actor].get(own_species, ()))
    available_switches = [
        species
        for species in snapshot.preview[actor]
        if species != own_species and species not in snapshot.fainted_species[actor]
    ]
    bench = {
        species: snapshot.bench[actor].get(species, (1.0, "none"))
        for species in available_switches
    }
    features: dict[str, Any] = {
        "actor_side": actor,
        "actor_player": snapshot.players[actor],
        "actor_rating": snapshot.player_ratings[actor],
        "active_species": own.species,
        "active_hp": own.hp,
        "active_status": own.status,
        "active_last_move": own.last_move,
        "active_revealed_moves": revealed,
        "active_revealed_move_count": len(revealed),
        "opponent_species": foe.species,
        "opponent_hp": foe.hp,
        "opponent_status": foe.status,
        "opponent_revealed_moves": sorted(
            snapshot.revealed_moves[opponent].get(foe_species, ())
        ),
        "team_remaining": snapshot.remaining[actor],
        "opponent_remaining": snapshot.remaining[opponent],
        "weather": snapshot.weather,
        "terrain": snapshot.terrain,
        "team_species": list(snapshot.preview[actor]),
        "opponent_team_species": list(snapshot.preview[opponent]),
        "available_switches": available_switches,
        "bench_hp": {species: hp for species, (hp, _status) in bench.items()},
        "bench_status": {species: status for species, (_hp, status) in bench.items()},
        # History from earlier turns only.
        "active_turns_in": max(0, snapshot.turn - snapshot.active_since_turn[actor]),
        "last_action_type": snapshot.last_action[actor][0],
        "last_action_target": snapshot.last_action[actor][1],
        "opponent_last_action_type": snapshot.last_action[opponent][0],
        "opponent_last_action_target": snapshot.last_action[opponent][1],
        "previous_active": snapshot.previous_active[actor],
        "times_entered": {
            species: snapshot.times_entered[actor].get(species, 0) for species in available_switches
        },
        "voluntary_actions": snapshot.voluntary_actions[actor],
        "voluntary_switches": snapshot.voluntary_switches[actor],
    }
    for stat in BOOST_STATS:
        features[f"active_{stat}_boost"] = own.boosts[stat]
        features[f"opponent_{stat}_boost"] = foe.boosts[stat]
    for hazard in HAZARD_LIMITS:
        features[f"own_{hazard}"] = snapshot.hazards[actor][hazard]
        features[f"opponent_{hazard}"] = snapshot.hazards[opponent][hazard]
    return features


def parse_battle(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one Hugging Face replay record into labeled action examples."""
    log = record.get("log")
    if not isinstance(log, str) or not log:
        return []

    state = BattleState()
    examples: list[dict[str, Any]] = []
    current_turn: int | None = None
    turn_start: BattleState | None = None
    acted: set[str] = set()

    def add_example(side: str, action_type: str, target: str) -> None:
        if current_turn is None or turn_start is None or side in acted:
            return
        example = {
            "battle_id": str(record.get("id", "unknown")),
            "format_id": str(record.get("formatid", "unknown")),
            "battle_rating": float(record.get("rating") or -1.0),
            "turn_number": current_turn,
            **_perspective_features(turn_start, side),
            "label_action_type": action_type,
            "label_action_type_id": 1 if action_type == "switch" else 0,
            "label_target": target,
        }
        examples.append(example)
        acted.add(side)
        state.last_action[side] = (action_type, target)
        state.voluntary_actions[side] += 1
        state.voluntary_switches[side] += action_type == "switch"

    for raw_line in log.splitlines():
        if not raw_line.startswith("|"):
            continue
        parts = raw_line.split("|")[1:]
        if not parts:
            continue
        event = parts[0]

        if event == "player" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if side:
                state.players[side] = parts[2] or "unknown"
                if len(parts) >= 5:
                    try:
                        state.player_ratings[side] = float(parts[4])
                    except ValueError:
                        pass
        elif event == "teamsize" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if side:
                try:
                    state.team_size[side] = int(parts[2])
                    state.remaining[side] = int(parts[2])
                except ValueError:
                    pass
        elif event == "poke" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if side:
                state.preview[side].append(_species_from_details(parts[2]))
                state.team_size[side] = max(state.team_size[side], len(state.preview[side]))
                state.remaining[side] = state.team_size[side]
        elif event == "turn" and len(parts) >= 2:
            try:
                current_turn = int(parts[1])
            except ValueError:
                current_turn = None
            acted = set()
            if current_turn is not None:
                state.turn = current_turn
            turn_start = deepcopy(state) if current_turn is not None else None
        elif event in {"switch", "drag", "replace"} and len(parts) >= 4:
            side = _side_from_ident(parts[1])
            if not side:
                continue
            species = _species_from_details(parts[2])
            is_pivot = any(value.startswith("[from]") for value in parts[4:])
            is_forced = (
                event != "switch"
                or side in state.needs_replacement
                or is_pivot
                or current_turn is None
            )
            if not is_forced:
                add_example(
                    side,
                    "switch",
                    _canonical_team_species(species, state.preview[side]),
                )
            outgoing = state.active[side]
            if event != "replace" and outgoing.species != "unknown":
                outgoing_species = _canonical_team_species(outgoing.species, state.preview[side])
                state.bench[side][outgoing_species] = (outgoing.hp, outgoing.status)
                state.previous_active[side] = outgoing_species
            if event != "replace":
                incoming = _canonical_team_species(species, state.preview[side])
                state.times_entered[side][incoming] = state.times_entered[side].get(incoming, 0) + 1
                state.active_since_turn[side] = current_turn or 0
            state.nicknames[side][_nickname_from_ident(parts[1])] = (
                _canonical_team_species(species, state.preview[side])
            )
            hp, status, fainted = _condition(parts[3])
            state.active[side] = PokemonState(
                species=species,
                nickname=_nickname_from_ident(parts[1]),
                hp=hp,
                status=status,
            )
            state.needs_replacement.discard(side)
            if fainted:
                state.needs_replacement.add(side)
        elif event == "move" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if not side:
                continue
            move = parts[2]
            source = next(
                (
                    value[len("[from]") :].strip()
                    for value in parts[3:]
                    if value.startswith("[from]")
                ),
                None,
            )
            if source is None and side not in state.needs_replacement:
                add_example(side, "move", move)
            if source is None or source in OWN_MOVE_SOURCES:
                species = _canonical_team_species(
                    state.active[side].species, state.preview[side]
                )
                state.revealed_moves[side].setdefault(species, set()).add(move)
                if source != "Sleep Talk":
                    state.active[side].last_move = move
        elif event in {"-damage", "-heal", "-sethp"} and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if side:
                hp, status, fainted = _condition(parts[2])
                if hp >= 0:
                    state.active[side].hp = hp
                if status != "none":
                    state.active[side].status = status
                if fainted:
                    state.needs_replacement.add(side)
        elif event == "-status" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if side:
                state.active[side].status = parts[2]
        elif event == "-curestatus" and len(parts) >= 2:
            side = _side_from_ident(parts[1])
            if not side:
                continue
            if parts[1].strip()[2:3] == ":":
                # "p1: Nickname" names a benched Pokemon, e.g. cured by Heal Bell.
                species = state.nicknames[side].get(_nickname_from_ident(parts[1]))
                if species in state.bench[side]:
                    hp, _status = state.bench[side][species]
                    state.bench[side][species] = (hp, "none")
            else:
                state.active[side].status = "none"
        elif event in {"-boost", "-unboost", "-setboost"} and len(parts) >= 4:
            side = _side_from_ident(parts[1])
            stat = parts[2]
            if side and stat in BOOST_STATS:
                try:
                    amount = int(parts[3])
                except ValueError:
                    continue
                if event == "-setboost":
                    value = amount
                else:
                    delta = amount if event == "-boost" else -amount
                    value = state.active[side].boosts[stat] + delta
                state.active[side].boosts[stat] = min(6, max(-6, value))
        elif event == "-clearboost" and len(parts) >= 2:
            side = _side_from_ident(parts[1])
            if side:
                state.active[side].boosts = {stat: 0 for stat in BOOST_STATS}
        elif event == "-clearallboost":
            for side in SIDES:
                state.active[side].boosts = {stat: 0 for stat in BOOST_STATS}
        elif event == "faint" and len(parts) >= 2:
            side = _side_from_ident(parts[1])
            identity = parts[1].strip()
            if side and identity not in state.fainted:
                state.fainted.add(identity)
                state.fainted_species[side].add(
                    _canonical_team_species(state.active[side].species, state.preview[side])
                )
                state.remaining[side] = max(0, state.remaining[side] - 1)
                state.active[side].hp = 0.0
                state.needs_replacement.add(side)
        elif event == "-enditem" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            activated = not any(value.startswith("[from]") for value in parts[3:])
            if side and activated and parts[2] in FORCED_SWITCH_ITEMS:
                state.needs_replacement.add(side)
        elif event == "-activate" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            if side and parts[2] in FORCED_SWITCH_ABILITIES:
                state.needs_replacement.add(side)
        elif event == "-weather" and len(parts) >= 2:
            weather = _slug(parts[1])
            if weather not in {"", "none"}:
                state.weather = weather
            elif not any(value == "[upkeep]" for value in parts[2:]):
                state.weather = "none"
        elif event == "-fieldstart" and len(parts) >= 2:
            terrain = _terrain_name(parts[1])
            if terrain:
                state.terrain = terrain
        elif event == "-fieldend" and len(parts) >= 2:
            if _terrain_name(parts[1]):
                state.terrain = "none"
        elif event == "-sidestart" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            hazard = _hazard_name(parts[2])
            if side and hazard:
                state.hazards[side][hazard] = min(
                    HAZARD_LIMITS[hazard], state.hazards[side][hazard] + 1
                )
        elif event == "-sideend" and len(parts) >= 3:
            side = _side_from_ident(parts[1])
            hazard = _hazard_name(parts[2])
            if side and hazard:
                state.hazards[side][hazard] = 0

    return examples
