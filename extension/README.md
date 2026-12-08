# BattleSense Chrome extension

Shows, during a Pokemon Showdown battle:

- **Recommended** — your best action by expected value, plus the top 5 alternatives
  with EV, chance to KO, and chance your Pokemon faints this turn.
- **Opponent likely to…** — the top 5 predicted opponent actions (v2 ranker).

## Setup

1. Start the local API from the repository root (needs the trained models in `models/`):

   ```bash
   .venv/bin/python -m src.api.server        # http://127.0.0.1:8765
   ```

2. Load the extension in Chrome:
   - Open `chrome://extensions`, turn on **Developer mode**.
   - Click **Load unpacked** and pick this `extension/` folder.

3. Open <https://play.pokemonshowdown.com>, start a Gen 8 OU battle. The panel sits
   in the bottom-right corner; click `–` to collapse it.

## How it works

| File | World | Job |
|---|---|---|
| `state.js` | page | Converts Showdown's `battle` + `request` objects into the BattleSense state (`examples/recommend_state.json`), or at team preview into the lead state (`examples/lead_state.json`). Also replays the battle's protocol log (`battle.stepQueue`) to fill each side's `history` block, a port of the history fields in `src/data/parse_logs.py`. Pure functions, tested with Node; `tests/test_extension_history.py` checks the port against the parser. |
| `bridge.js` | page | Polls the open battle room once a second and posts the state when it changes. Read-only. |
| `content.js` | isolated | Receives states, asks the background worker for a recommendation, draws the panel. |
| `background.js` | service worker | Calls `POST http://127.0.0.1:8765/recommend`, or `/lead` at team preview. |

Your own team (exact HP, full movesets) comes from the server's request
object; the opponent's comes from what the client has seen (team preview,
revealed moves, HP percentages).

## Tests

```bash
node --test tests/extension/*.test.js
```
