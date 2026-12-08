// Isolated-world content script: receives battle states from bridge.js, asks
// the background worker for a recommendation, and renders the overlay panel.
(function () {
  "use strict";
  let requestCounter = 0;

  const panel = document.createElement("div");
  panel.id = "battlesense-panel";
  panel.innerHTML = `
    <div class="bs-header">
      <span class="bs-title">BattleSense</span>
      <button class="bs-toggle" type="button" title="Collapse">–</button>
    </div>
    <div class="bs-body">
      <div class="bs-status">Open a battle to start.</div>
      <div class="bs-section bs-recommend" hidden>
        <div class="bs-label">Recommended</div>
        <div class="bs-best"></div>
        <ol class="bs-actions"></ol>
      </div>
      <div class="bs-section bs-predict" hidden>
        <div class="bs-label">Opponent likely to…</div>
        <ul class="bs-predictions"></ul>
      </div>
    </div>`;
  document.body.appendChild(panel);

  const $ = (selector) => panel.querySelector(selector);
  $(".bs-toggle").addEventListener("click", () => {
    const collapsed = panel.classList.toggle("bs-collapsed");
    $(".bs-toggle").textContent = collapsed ? "+" : "–";
  });

  function setStatus(text, isError = false) {
    $(".bs-status").textContent = text;
    $(".bs-status").classList.toggle("bs-error", isError);
    $(".bs-status").hidden = !text;
  }

  function actionLabel(type, target) {
    return type === "switch" ? `Switch → ${target}` : target;
  }

  function percent(value) {
    return `${Math.round(value * 100)}%`;
  }

  function render(result, tier) {
    const best = result.recommended;
    const warning = /gen ?8/i.test(tier) ? "" : "Trained on Gen 8 OU — other formats may be less accurate.";
    setStatus(warning);

    $(".bs-recommend").hidden = !best;
    if (best) {
      $(".bs-best").textContent = actionLabel(best.action_type, best.target);
      const list = $(".bs-actions");
      list.replaceChildren();
      for (const item of result.recommendations.slice(0, 5)) {
        const row = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = actionLabel(item.action_type, item.target);
        const detail = document.createElement("span");
        detail.className = "bs-detail";
        const parts = [`EV ${item.expected_value >= 0 ? "+" : ""}${item.expected_value.toFixed(2)}`];
        if (item.ko_probability >= 0.05) parts.push(`KO ${percent(item.ko_probability)}`);
        if (item.fainted_probability >= 0.05) parts.push(`faint ${percent(item.fainted_probability)}`);
        detail.textContent = parts.join(" · ");
        row.append(name, detail);
        list.appendChild(row);
      }
    }

    const predictions = result.opponent_predictions || [];
    $(".bs-predict").hidden = predictions.length === 0;
    const list = $(".bs-predictions");
    list.replaceChildren();
    for (const prediction of predictions) {
      const row = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = actionLabel(prediction.action_type, prediction.target);
      const bar = document.createElement("span");
      bar.className = "bs-bar";
      const fill = document.createElement("span");
      fill.style.width = percent(prediction.probability);
      bar.appendChild(fill);
      const value = document.createElement("span");
      value.className = "bs-detail";
      value.textContent = percent(prediction.probability);
      row.append(name, bar, value);
      list.appendChild(row);
    }
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window || event.origin !== window.location.origin) return;
    const data = event.data;
    if (data?.type === "battlesense:idle") {
      $(".bs-recommend").hidden = true;
      $(".bs-predict").hidden = true;
      setStatus("Open a battle to start.");
      return;
    }
    if (data?.type !== "battlesense:state") return;
    if (!data.state) {
      setStatus(data.reason || "Waiting…");
      return;
    }
    const requestId = ++requestCounter;
    setStatus("Thinking…");
    if (!chrome.runtime?.id) {
      // The extension was reloaded or updated; this page still runs the old content script.
      setStatus("BattleSense was reloaded. Refresh this page.", true);
      return;
    }
    try {
      sendRecommend(data, requestId);
    } catch (error) {
      setStatus(`${error.message || error}. Refresh this page.`, true);
    }
  });

  function sendRecommend(data, requestId) {
    chrome.runtime.sendMessage({ type: "battlesense:recommend", state: data.state }, (response) => {
      if (requestId !== requestCounter) return; // a newer turn already started
      if (chrome.runtime.lastError || !response) {
        setStatus(chrome.runtime.lastError?.message || "No response from extension", true);
      } else if (!response.ok) {
        setStatus(response.error, true);
      } else {
        render(response.result, data.tier);
      }
    });
  }
})();
