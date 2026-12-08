// Service worker: forwards battle states (and team-preview states) from the page
// to the local BattleSense API.
const API_URL = "http://127.0.0.1:8765";

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const endpoints = { "battlesense:recommend": "/recommend", "battlesense:lead": "/lead" };
  const endpoint = endpoints[message?.type];
  if (!endpoint) return false;
  fetch(`${API_URL}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(message.state),
  })
    .then(async (response) => {
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.error || `API returned ${response.status}`);
      sendResponse({ ok: true, result: payload });
    })
    .catch((error) => {
      const offline = error instanceof TypeError; // fetch network failure
      sendResponse({
        ok: false,
        error: offline ? "BattleSense API is not running (python -m src.api.server)" : String(error.message || error),
      });
    });
  return true; // keep the channel open for the async response
});
