// Converts the Pokemon Showdown client's battle objects into the BattleSense
// player-perspective state (schema: examples/recommend_state.json).
//
// Pure functions only, so they run both in the page and under `node --test`.
(function (root) {
  "use strict";

  const HAZARD_IDS = {
    stealthrock: "stealth_rock",
    spikes: "spikes",
    toxicspikes: "toxic_spikes",
    stickyweb: "sticky_web",
  };
  const BOOST_STATS = ["atk", "def", "spa", "spd", "spe"];

  function toId(text) {
    return String(text || "").toLowerCase().replace(/[^a-z0-9]/g, "");
  }

  // "Garchomp, M, L84" -> "Garchomp"
  function speciesFromDetails(details) {
    return String(details || "").split(",")[0].trim();
  }

  // "250/357 par" -> {hp: 0.70, status: "par"}; "0 fnt" -> {hp: 0, status: "none"}
  function parseCondition(condition) {
    const [hpPart, status] = String(condition || "100/100").trim().split(/\s+/);
    if (hpPart === "0" || status === "fnt") return { hp: 0, status: "none" };
    const [current, max] = hpPart.split("/").map(Number);
    const hp = max > 0 ? current / max : 1;
    return { hp: Math.max(0, Math.min(1, hp)), status: status || "none" };
  }

  function boostsOf(pokemon) {
    const boosts = {};
    for (const stat of BOOST_STATS) {
      const value = pokemon?.boosts?.[stat];
      if (value) boosts[stat] = value;
    }
    return boosts;
  }

  function revealedMoves(pokemon) {
    return (pokemon?.moveTrack || []).map((entry) => entry[0]).filter(Boolean);
  }

  // The client stores lastMove as an id ("magmastorm"); the models use display names.
  function lastMoveName(pokemon) {
    const id = toId(pokemon?.lastMove);
    if (!id) return "none";
    const match = (pokemon.moveTrack || []).find((entry) => toId(entry[0]) === id);
    return match ? match[0] : pokemon.lastMove;
  }

  function hpFraction(pokemon) {
    if (!pokemon || pokemon.fainted) return 0;
    // The client creates team-preview Pokemon with hp 0 until they are seen;
    // fainting is tracked by the `fainted` flag, so hp 0 here means "unseen, full HP".
    if (!pokemon.hp || !pokemon.maxhp) return 1;
    return Math.max(0, Math.min(1, pokemon.hp / pokemon.maxhp));
  }

  function speciesOf(pokemon) {
    return pokemon?.speciesForme || pokemon?.species || "";
  }

  function hazardsOf(side) {
    const hazards = { stealth_rock: 0, spikes: 0, toxic_spikes: 0, sticky_web: 0 };
    for (const [id, condition] of Object.entries(side?.sideConditions || {})) {
      const name = HAZARD_IDS[toId(id)];
      if (name) hazards[name] = Array.isArray(condition) ? Number(condition[1]) || 1 : 1;
    }
    return hazards;
  }

  function terrainOf(battle) {
    for (const entry of battle?.pseudoWeather || []) {
      const name = Array.isArray(entry) ? entry[0] : entry;
      if (/terrain/i.test(name)) return toId(name).replace(/terrain$/, "");
    }
    return "none";
  }

  // The player's own team comes from the server request, which has exact HP and full movesets.
  function playerSide(battle, request) {
    const team = request?.side?.pokemon || [];
    const activeIndex = team.findIndex((mon) => mon.active);
    if (activeIndex < 0) return null;
    const fieldMon = battle?.mySide?.active?.[0];
    const activeMoves = (request.active?.[0]?.moves || [])
      .filter((move) => !move.disabled)
      .map((move) => move.move || move.id);

    const toMon = (mon, isActive) => {
      const { hp, status } = parseCondition(mon.condition);
      const result = { species: speciesFromDetails(mon.details), hp, status, moves: mon.moves || [] };
      if (isActive) {
        if (activeMoves.length && !request.forceSwitch) result.moves = activeMoves;
        if (request.forceSwitch?.[0]) result.moves = [];
        result.boosts = boostsOf(fieldMon);
        result.revealed_moves = revealedMoves(fieldMon);
      }
      return result;
    };

    return {
      active: toMon(team[activeIndex], true),
      bench: team.filter((_, index) => index !== activeIndex).map((mon) => toMon(mon, false)),
      side_conditions: hazardsOf(battle?.mySide),
    };
  }

  // The opponent's side comes from what the client has seen (team preview, reveals).
  function opponentSide(battle) {
    // mySide.foe is the opponent even if the viewpoint was swapped; farSide is the fallback.
    const side = battle?.mySide?.foe || battle?.farSide;
    const active = side?.active?.[0];
    if (!active) return null;
    const activeSpecies = speciesOf(active);
    const bench = (side.pokemon || [])
      .filter((mon) => mon !== active && speciesOf(mon) && speciesOf(mon) !== activeSpecies)
      .map((mon) => ({ species: speciesOf(mon), hp: hpFraction(mon), status: mon.status || "none" }));
    return {
      active: {
        species: activeSpecies,
        hp: hpFraction(active),
        status: active.status || "none",
        boosts: boostsOf(active),
        last_move: lastMoveName(active),
        revealed_moves: revealedMoves(active),
      },
      bench,
      side_conditions: hazardsOf(side),
    };
  }

  /**
   * Returns {state, reason}.  `state` is null when there is nothing to
   * recommend yet (team preview, waiting for the opponent, spectating).
   */
  function buildBattleSenseState(battle, request) {
    if (!battle) return { state: null, reason: "No battle open" };
    if (!request) return { state: null, reason: "Spectating or waiting for the battle to start" };
    if (request.wait) return { state: null, reason: "Waiting for the opponent" };
    if (request.teamPreview) return { state: null, reason: "Team preview" };
    const player = playerSide(battle, request);
    const opponent = opponentSide(battle);
    if (!player || !opponent) return { state: null, reason: "Battle has not started" };
    return {
      state: {
        turn_number: battle.turn || 1,
        weather: toId(battle.weather) || "none",
        terrain: terrainOf(battle),
        player,
        opponent,
      },
      reason: null,
    };
  }

  const api = { buildBattleSenseState, parseCondition, speciesFromDetails, hazardsOf, toId };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BattleSenseState = api;
})(typeof window !== "undefined" ? window : globalThis);
