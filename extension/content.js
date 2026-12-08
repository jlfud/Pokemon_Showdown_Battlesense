// Isolated-world content script: receives battle states from bridge.js, asks
// the background worker for a recommendation (or a lead at team preview), and
// renders the overlay panel.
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

  function signed(value) {
    return `${value >= 0 ? "+" : ""}${value.toFixed(2)}`;
  }

  // Fills the two panel sections: a ranked list of choices and a list of opponent probabilities.
  function renderSections({ label, best, rows, predictLabel, predictions }) {
    $(".bs-recommend .bs-label").textContent = label;
    $(".bs-recommend").hidden = !best;
    if (best) {
      $(".bs-best").textContent = best;
      const list = $(".bs-actions");
      list.replaceChildren();
      for (const [text, detailText] of rows) {
        const row = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = text;
        const detail = document.createElement("span");
        detail.className = "bs-detail";
        detail.textContent = detailText;
        row.append(name, detail);
        list.appendChild(row);
      }
    }

    $(".bs-predict .bs-label").textContent = predictLabel;
    $(".bs-predict").hidden = predictions.length === 0;
    const list = $(".bs-predictions");
    list.replaceChildren();
    for (const [text, probability] of predictions) {
      const row = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = text;
      const bar = document.createElement("span");
      bar.className = "bs-bar";
      const fill = document.createElement("span");
      fill.style.width = percent(probability);
      bar.appendChild(fill);
      const value = document.createElement("span");
      value.className = "bs-detail";
      value.textContent = percent(probability);
      row.append(name, bar, value);
      list.appendChild(row);
    }
  }

  function formatWarning(tier) {
    return /gen ?8/i.test(tier) ? "" : "Trained on Gen 8 OU — other formats may be less accurate.";
  }

  function render(result, tier) {
    setStatus(formatWarning(tier));
    const best = result.recommended;
    renderSections({
      label: "Recommended",
      best: best && actionLabel(best.action_type, best.target),
      rows: (result.recommendations || []).slice(0, 5).map((item) => {
        const parts = [`score ${signed(item.score)}`];
        if (item.ko_probability >= 0.05) parts.push(`KO ${percent(item.ko_probability)}`);
        if (item.fainted_probability >= 0.05) parts.push(`faint ${percent(item.fainted_probability)}`);
        return [actionLabel(item.action_type, item.target), parts.join(" · ")];
      }),
      predictLabel: "Opponent likely to…",
      predictions: (result.opponent_predictions || []).map((p) => [actionLabel(p.action_type, p.target), p.probability]),
    });
  }

  function renderLead(result, tier) {
    setStatus(formatWarning(tier));
    renderSections({
      label: "Lead with",
      best: result.recommended?.species,
      rows: (result.leads || []).map((item) => [
        item.species,
        [`score ${signed(item.score)}`, item.best_move].filter(Boolean).join(" · "),
      ]),
      predictLabel: "Opponent likely leads",
      predictions: (result.opponent_leads || []).slice(0, 5).map((p) => [p.species, p.probability]),
    });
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
    if (!data.state && !data.leadState) {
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
      if (data.state) send("battlesense:recommend", data.state, requestId, (result) => render(result, data.tier));
      else send("battlesense:lead", data.leadState, requestId, (result) => renderLead(result, data.tier));
    } catch (error) {
      setStatus(`${error.message || error}. Refresh this page.`, true);
    }
  });

  function send(type, state, requestId, onResult) {
    chrome.runtime.sendMessage({ type, state }, (response) => {
      if (requestId !== requestCounter) return; // a newer turn already started
      if (chrome.runtime.lastError || !response) {
        setStatus(chrome.runtime.lastError?.message || "No response from extension", true);
      } else if (!response.ok) {
        setStatus(response.error, true);
      } else {
        onResult(response.result);
      }
    });
  }
})();
