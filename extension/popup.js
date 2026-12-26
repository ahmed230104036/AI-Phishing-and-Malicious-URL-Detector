const API_BASE = "http://127.0.0.1:5000";

const urlInput = document.getElementById("url-input");
const scanBtn = document.getElementById("scan-btn");
const resultCard = document.getElementById("result-card");
const verdictPill = document.getElementById("verdict-pill");
const scoreText = document.getElementById("score-text");
const scoreBar = document.getElementById("score-bar");
const latencyText = document.getElementById("latency-text");
const reasonsList = document.getElementById("reasons-list");
const errorBox = document.getElementById("error-box");
const statusDot = document.getElementById("status-dot");

async function scanUrl(targetUrl) {
  errorBox.classList.add("hidden");
  scanBtn.disabled = true;
  scanBtn.textContent = "...";

  try {
    const resp = await fetch(`${API_BASE}/score`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: targetUrl }),
    });
    if (!resp.ok) throw new Error(`API returned ${resp.status}`);
    const data = await resp.json();

    statusDot.className = "dot dot-ok";
    resultCard.classList.remove("hidden");

    const pct = Math.round(data.phishing_probability * 1000) / 10;
    scoreText.textContent = `${pct.toFixed(1)}%`;
    scoreBar.style.width = `${Math.min(100, Math.max(2, pct))}%`;
    latencyText.textContent = `${data.latency_ms} ms`;

    if (data.action === "BLOCK") {
      verdictPill.textContent = "BLOCK";
      verdictPill.className = "pill pill-block";
      scoreBar.style.background = "#dc2626";
    } else if (data.action === "WARN") {
      verdictPill.textContent = "WARN";
      verdictPill.className = "pill pill-warn";
      scoreBar.style.background = "#d97706";
    } else {
      verdictPill.textContent = "ALLOW";
      verdictPill.className = "pill pill-allow";
      scoreBar.style.background = "#16a34a";
    }

    reasonsList.innerHTML = "";
    (data.top_reasons || []).slice(0, 4).forEach((r) => {
      const li = document.createElement("li");
      li.className = r.direction === "risk" ? "risk" : "safe";
      const sign = r.impact > 0 ? "+" : "";
      li.innerHTML = `<span>${r.label} (${r.value})</span><strong>${sign}${r.impact.toFixed(2)}</strong>`;
      reasonsList.appendChild(li);
    });
  } catch (err) {
    statusDot.className = "dot dot-err";
    resultCard.classList.add("hidden");
    errorBox.classList.remove("hidden");
    errorBox.textContent =
      "Cannot reach local BankGuard AI API at http://127.0.0.1:5000. Start it first with: python -m app.flask_api";
  } finally {
    scanBtn.disabled = false;
    scanBtn.textContent = "Scan";
  }
}

scanBtn.addEventListener("click", () => {
  if (urlInput.value.trim()) scanUrl(urlInput.value.trim());
});

urlInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && urlInput.value.trim()) scanUrl(urlInput.value.trim());
});

if (typeof chrome !== "undefined" && chrome.tabs) {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const activeUrl = tabs && tabs[0] && tabs[0].url ? tabs[0].url : "";
    if (activeUrl.startsWith("http")) {
      urlInput.value = activeUrl;
      scanUrl(activeUrl);
    }
  });
}
