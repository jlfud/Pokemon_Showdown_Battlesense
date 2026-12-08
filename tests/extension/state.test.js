// Run with: node --test tests/extension/*.test.js
const test = require("node:test");
const assert = require("node:assert/strict");
const { buildBattleSenseState, buildLeadState, parseCondition } = require("../../extension/state.js");

function mockBattle() {
  const heatran = {
    speciesForme: "Heatran", hp: 72, maxhp: 100, status: "", boosts: { spa: 1 },
    moveTrack: [["Magma Storm", 1]], lastMove: "magmastorm",
  };
  const garchomp = { speciesForme: "Garchomp", hp: 85, maxhp: 100, boosts: { atk: 2 }, moveTrack: [["Earthquake", 1]] };
  return {
    turn: 6,
    weather: "sandstorm",
    pseudoWeather: [["Electric Terrain", 0, 0]],
    tier: "[Gen 8] OU",
    mySide: { active: [garchomp], sideConditions: { stealthrock: ["Stealth Rock", 1, 0, 0] } },
    farSide: {
      active: [heatran],
      pokemon: [
        heatran,
        { speciesForme: "Landorus-Therian", hp: 0, maxhp: 1000, status: "" }, // unseen: client default
        { speciesForme: "Toxapex", hp: 0, maxhp: 100, fainted: true, status: "" },
      ],
      sideConditions: { spikes: ["Spikes", 2, 0, 0] },
    },
  };
}

function mockRequest() {
  return {
    rqid: 12,
    active: [{ moves: [
      { move: "Earthquake", id: "earthquake" },
      { move: "Scale Shot", id: "scaleshot" },
      { move: "Stealth Rock", id: "stealthrock", disabled: true },
    ] }],
    side: { pokemon: [
      { ident: "p1: Garchomp", details: "Garchomp, M", condition: "304/357", active: true, moves: ["earthquake", "scaleshot", "stealthrock", "swordsdance"] },
      { ident: "p1: Corviknight", details: "Corviknight, F", condition: "399/399", active: false, moves: ["bravebird", "roost"] },
      { ident: "p1: Clefable", details: "Clefable, M, L84", condition: "200/394 par", active: false, moves: ["moonblast"] },
      { ident: "p1: Dragapult", details: "Dragapult, M", condition: "0 fnt", active: false, moves: [] },
    ] },
  };
}

test("parseCondition handles HP, status and fainted", () => {
  assert.deepEqual(parseCondition("0 fnt"), { hp: 0, status: "none" });
  const { hp, status } = parseCondition("200/400 par");
  assert.equal(hp, 0.5);
  assert.equal(status, "par");
});

test("builds a player-perspective state from Showdown objects", () => {
  const { state, reason } = buildBattleSenseState(mockBattle(), mockRequest());
  assert.equal(reason, null);
  assert.equal(state.turn_number, 6);
  assert.equal(state.weather, "sandstorm");
  assert.equal(state.terrain, "electric");

  const me = state.player.active;
  assert.equal(me.species, "Garchomp");
  assert.ok(Math.abs(me.hp - 304 / 357) < 1e-9);
  assert.deepEqual(me.moves, ["Earthquake", "Scale Shot"]); // disabled move excluded
  assert.deepEqual(me.boosts, { atk: 2 });
  assert.deepEqual(me.revealed_moves, ["Earthquake"]);
  assert.equal(state.player.bench.length, 3);
  assert.equal(state.player.bench[1].status, "par");
  assert.equal(state.player.bench[2].hp, 0);
  assert.equal(state.player.side_conditions.stealth_rock, 1);

  const foe = state.opponent;
  assert.equal(foe.active.species, "Heatran");
  assert.equal(foe.active.hp, 0.72);
  assert.equal(foe.active.last_move, "Magma Storm"); // id mapped to display name
  assert.deepEqual(foe.active.revealed_moves, ["Magma Storm"]);
  assert.deepEqual(foe.bench.map((m) => [m.species, m.hp]), [["Landorus-Therian", 1], ["Toxapex", 0]]);
  assert.equal(foe.side_conditions.spikes, 2);
});

test("returns no state while waiting, in team preview, or without a battle", () => {
  assert.equal(buildBattleSenseState(null, null).state, null);
  assert.equal(buildBattleSenseState(mockBattle(), { wait: true }).state, null);
  assert.equal(buildBattleSenseState(mockBattle(), { teamPreview: true, side: { pokemon: [] } }).state, null);
});

test("forced switch leaves only switches for the fainted active", () => {
  const request = mockRequest();
  request.forceSwitch = [true];
  request.side.pokemon[0].condition = "0 fnt";
  const { state } = buildBattleSenseState(mockBattle(), request);
  assert.equal(state.player.active.hp, 0);
  assert.deepEqual(state.player.active.moves, []);
});


test("opponent comes from mySide.foe when present", () => {
  const battle = mockBattle();
  const realFoe = battle.farSide;
  battle.farSide = { active: [], pokemon: [] }; // e.g. viewpoint swapped
  battle.mySide.foe = realFoe;
  const { state } = buildBattleSenseState(battle, mockRequest());
  assert.equal(state.opponent.active.species, "Heatran");
});

test("attaches each side's history from the protocol log", () => {
  const battle = mockBattle();
  battle.mySide.sideid = "p2";
  battle.stepQueue = [
    "|switch|p1a: Heatran|Heatran, F|100/100",
    "|switch|p2a: Corviknight|Corviknight, F|100/100",
    "|turn|1",
    "|switch|p2a: Garchomp|Garchomp, M|100/100",
    "|move|p1a: Heatran|Magma Storm|p2a: Garchomp",
    "|turn|2",
  ];
  const { state } = buildBattleSenseState(battle, mockRequest());
  assert.deepEqual(state.player.history, {
    active_turns_in: 1,
    last_action_type: "switch",
    last_action_target: "Garchomp",
    previous_active: "Corviknight",
    times_entered: { Corviknight: 1, Garchomp: 1 },
    voluntary_actions: 1,
    voluntary_switches: 1,
  });
  assert.equal(state.opponent.history.last_action_target, "Magma Storm");
  assert.equal(state.opponent.history.active_turns_in, 2);
});

test("leaves history out when the client has no protocol log", () => {
  const { state } = buildBattleSenseState(mockBattle(), mockRequest());
  assert.equal(state.player.history, undefined);
});

test("team preview returns a lead state with both teams", () => {
  const battle = mockBattle();
  const request = { ...mockRequest(), teamPreview: true };
  const { state, reason, leadState } = buildBattleSenseState(battle, request);
  assert.equal(state, null);
  assert.equal(reason, "Team preview");
  assert.equal(leadState.weather, "sandstorm");
  assert.deepEqual(leadState.player.team.map((m) => m.species), ["Garchomp", "Corviknight", "Clefable", "Dragapult"]);
  assert.deepEqual(leadState.player.team[0].moves, ["earthquake", "scaleshot", "stealthrock", "swordsdance"]);
  assert.deepEqual(leadState.opponent.team, [
    { species: "Heatran" }, { species: "Landorus-Therian" }, { species: "Toxapex" },
  ]);
  assert.equal(buildLeadState({ farSide: { pokemon: [] } }, request), null);
});

test("double faint keeps the fainted opponent as a 0-HP active", () => {
  const battle = mockBattle();
  const heatran = battle.farSide.active[0];
  Object.assign(heatran, { fainted: true, hp: 0 });
  battle.farSide.active = [null]; // the client empties the slot on faint
  battle.farSide.lastPokemon = heatran;
  const request = mockRequest();
  request.forceSwitch = [true];
  request.side.pokemon[0].condition = "0 fnt";
  const { state, reason } = buildBattleSenseState(battle, request);
  assert.equal(reason, null);
  assert.equal(state.opponent.active.species, "Heatran");
  assert.equal(state.opponent.active.hp, 0);
  assert.equal(state.player.active.hp, 0);
});
