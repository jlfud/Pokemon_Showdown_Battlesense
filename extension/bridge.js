// Runs in the page's own JavaScript world so it can read the Showdown client's
// battle objects, which content scripts cannot see.  It never changes the page;
// it only posts the current battle state to content.js.
(function () {
  "use strict";
  const POLL_MS = 1000;
  let lastKey = null;

  function currentRoom() {
    // Classic client (play.pokemonshowdown.com) and the newer Preact client.
    if (window.app?.curRoom) return window.app.curRoom;
    if (window.PS?.room) return window.PS.room;
    return null;
  }

  function poll() {
    const room = currentRoom();
    const battle = room?.battle;
    if (!battle) {
      if (lastKey !== "none") window.postMessage({ type: "battlesense:idle" }, window.location.origin);
      lastKey = "none";
      return;
    }
    // Wait until the turn's animations finish so HP and boosts are final.
    if (battle.atQueueEnd === false) return;
    const request = room.request || room.choices?.request || null;
    const { state, reason, leadState } = window.BattleSenseState.buildBattleSenseState(battle, request);
    const key = JSON.stringify([room.id, battle.turn, request?.rqid ?? null, reason, state, leadState]);
    if (key === lastKey) return;
    lastKey = key;
    window.postMessage(
      { type: "battlesense:state", roomId: room.id, tier: battle.tier || "", state, reason, leadState },
      window.location.origin
    );
  }

  setInterval(() => {
    try {
      poll();
    } catch (error) {
      console.warn("[BattleSense]", error);
    }
  }, POLL_MS);
})();
