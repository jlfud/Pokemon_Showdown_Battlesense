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
    // A fainted active leaves the slot empty until its replacement comes in
    // (after a double faint both sides pick at once); keep it as a 0-HP active.
    const active = side?.active?.[0] || (side?.lastPokemon?.fainted ? side.lastPokemon : null);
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

  // ---- Battle history -------------------------------------------------------
  // A port of the history fields in src/data/parse_logs.py, so the ranker sees
  // the same history at serve time as in training.  Keep the two in step.
  const SIDES = ["p1", "p2"];
  const FORCED_SWITCH_ITEMS = new Set(["Eject Button", "Eject Pack"]);
  const FORCED_SWITCH_ABILITIES = new Set(["ability: Emergency Exit", "ability: Wimp Out"]);

  function sideOf(ident) {
    const side = String(ident || "").trim().slice(0, 2);
    return SIDES.includes(side) ? side : null;
  }

  function isFainted(condition) {
    return String(condition || "").trim().split(/\s+/).includes("fnt");
  }

  function hasFrom(values) {
    return values.some((value) => String(value).startsWith("[from]"));
  }

  /**
   * Replays protocol lines ("|switch|p1a: ...|...") and returns, per side, the
   * engine's `history` block as of the latest turn.  Species are keyed by the
   * name in the switch details, which is what the side builders use.
   */
  function historyFromLog(lines) {
    const fresh = () => ({
      activeSpecies: null,
      activeSince: 0,
      timesEntered: {},
      previousActive: "none",
      lastAction: ["none", "none"],
      voluntaryActions: 0,
      voluntarySwitches: 0,
    });
    const sides = { p1: fresh(), p2: fresh() };
    const needsReplacement = new Set();
    let turn = null;
    let acted = new Set();

    const record = (side, type, target) => {
      if (turn === null || acted.has(side)) return;
      acted.add(side);
      const h = sides[side];
      h.lastAction = [type, target];
      h.voluntaryActions += 1;
      if (type === "switch") h.voluntarySwitches += 1;
    };

    for (const line of lines || []) {
      if (typeof line !== "string" || !line.startsWith("|")) continue;
      const parts = line.split("|").slice(1);
      const event = parts[0];
      if (event === "turn" && parts.length >= 2) {
        const value = Number.parseInt(parts[1], 10);
        turn = Number.isNaN(value) ? null : value;
        acted = new Set();
      } else if ((event === "switch" || event === "drag" || event === "replace") && parts.length >= 4) {
        const side = sideOf(parts[1]);
        if (!side) continue;
        const species = speciesFromDetails(parts[2]);
        const forced =
          event !== "switch" || needsReplacement.has(side) || hasFrom(parts.slice(4)) || turn === null;
        if (!forced) record(side, "switch", species);
        const h = sides[side];
        if (event !== "replace") {
          if (h.activeSpecies) h.previousActive = h.activeSpecies;
          h.timesEntered[species] = (h.timesEntered[species] || 0) + 1;
          h.activeSince = turn || 0;
        }
        h.activeSpecies = species;
        needsReplacement.delete(side);
        if (isFainted(parts[3])) needsReplacement.add(side);
      } else if (event === "move" && parts.length >= 3) {
        const side = sideOf(parts[1]);
        if (side && !hasFrom(parts.slice(3)) && !needsReplacement.has(side)) record(side, "move", parts[2]);
      } else if ((event === "-damage" || event === "-heal" || event === "-sethp") && parts.length >= 3) {
        const side = sideOf(parts[1]);
        if (side && isFainted(parts[2])) needsReplacement.add(side);
      } else if (event === "faint" && parts.length >= 2) {
        const side = sideOf(parts[1]);
        if (side) needsReplacement.add(side);
      } else if (event === "-enditem" && parts.length >= 3) {
        const side = sideOf(parts[1]);
        if (side && !hasFrom(parts.slice(3)) && FORCED_SWITCH_ITEMS.has(parts[2])) needsReplacement.add(side);
      } else if (event === "-activate" && parts.length >= 3) {
        const side = sideOf(parts[1]);
        if (side && FORCED_SWITCH_ABILITIES.has(parts[2])) needsReplacement.add(side);
      }
    }

    const result = {};
    for (const side of SIDES) {
      const h = sides[side];
      result[side] = {
        active_turns_in: Math.max(0, (turn || 0) - h.activeSince),
        last_action_type: h.lastAction[0],
        last_action_target: h.lastAction[1],
        previous_active: h.previousActive,
        times_entered: { ...h.timesEntered },
        voluntary_actions: h.voluntaryActions,
        voluntary_switches: h.voluntarySwitches,
      };
    }
    return result;
  }

  // The client keeps every protocol line of the battle in stepQueue.
  function battleLog(battle) {
    return Array.isArray(battle?.stepQueue) ? battle.stepQueue : null;
  }

  /**
   * Team-preview state for /lead (schema: examples/lead_state.json): the
   * player's six from the request, with movesets, and the opponent's previewed
   * species.  Returns null if either side's team is not known yet.
   */
  function buildLeadState(battle, request) {
    const mine = (request?.side?.pokemon || []).map((mon) => ({
      species: speciesFromDetails(mon.details),
      moves: mon.moves || [],
    }));
    const foe = battle?.mySide?.foe || battle?.farSide;
    const theirs = (foe?.pokemon || []).map((mon) => ({ species: speciesOf(mon) })).filter((mon) => mon.species);
    if (!mine.length || !theirs.length) return null;
    return { weather: toId(battle?.weather) || "none", player: { team: mine }, opponent: { team: theirs } };
  }

  /**
   * Returns {state, reason}.  `state` is null when there is nothing to
   * recommend yet (team preview, waiting for the opponent, spectating).
   * During team preview it also returns `leadState` for /lead.
   */
  function buildBattleSenseState(battle, request) {
    if (!battle) return { state: null, reason: "No battle open" };
    if (!request) return { state: null, reason: "Spectating or waiting for the battle to start" };
    if (request.wait) return { state: null, reason: "Waiting for the opponent" };
    if (request.teamPreview) return { state: null, reason: "Team preview", leadState: buildLeadState(battle, request) };
    const player = playerSide(battle, request);
    const opponent = opponentSide(battle);
    if (!player || !opponent) return { state: null, reason: "Battle has not started" };
    const log = battleLog(battle);
    if (log) {
      const history = historyFromLog(log);
      const mine = battle.mySide?.sideid === "p2" ? "p2" : "p1";
      player.history = history[mine];
      opponent.history = history[mine === "p1" ? "p2" : "p1"];
    }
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

  const api = { buildBattleSenseState, buildLeadState, historyFromLog, parseCondition, speciesFromDetails, hazardsOf, toId };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BattleSenseState = api;
})(typeof window !== "undefined" ? window : globalThis);
