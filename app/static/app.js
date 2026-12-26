/* BankGuard AI — Interactive Console Controller */

const state = {
  engine: "hardened",
  batchRows: [],
  batchCsv: "",
  batchFilter: "ALL",
  analyticsLoaded: false,
  featureGroups: {},
};

const GAUGE_CIRCUMFERENCE = 310;

/* ---- THEME & WORKSPACE NAVIGATION ---- */
const savedTheme = localStorage.getItem("bg_theme") || "dark";
document.documentElement.setAttribute("data-theme", savedTheme);

document.getElementById("theme-toggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("bg_theme", next);
});

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".workspace").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `tab-${tabName}`);
  });
  if (tabName === "benchmarks" && !state.analyticsLoaded) {
    loadAnalytics();
  }
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

/* ---- ENGINE SWITCH ---- */
document.querySelectorAll(".engine-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.engine = btn.dataset.engine;
    document.querySelectorAll(".engine-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("active-engine-badge").textContent =
      state.engine === "hardened" ? "Hardened LightGBM" : "Standard LightGBM";
    const curUrl = document.getElementById("url-input").value.trim();
    if (curUrl) inspectSingleUrl(curUrl);
  });
});

/* ---- HELPERS ---- */
function actionColor(action) {
  if (action === "BLOCK") return "var(--danger)";
  if (action === "WARN") return "var(--warn)";
  return "var(--safe)";
}

function actionClass(action) {
  if (action === "BLOCK") return "pill-block";
  if (action === "WARN") return "pill-warn";
  return "pill-allow";
}

function actionDescription(action, pct) {
  if (action === "BLOCK") {
    return `High-confidence phishing signature (${pct}%). Exceeds 50% auto-block threshold — block navigation prior to page render.`;
  }
  if (action === "WARN") {
    return `Suspicious risk score (${pct}%) within cost-optimal band (16% – 50%). Trigger warning banner, step-up MFA, or SOC review.`;
  }
  return `Low lexical & structural risk (${pct}% < 16% cost-optimal threshold). Permitted under retail bank policy.`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderDivergingBars(containerId, items, labelKey = "label", valKey = "value", impactKey = "impact") {
  const el = document.getElementById(containerId);
  if (!items || !items.length) {
    el.innerHTML = `<div class="card-sub">No active signals found.</div>`;
    return;
  }
  const maxAbs = Math.max(...items.map((d) => Math.abs(d[impactKey])), 0.01);
  el.innerHTML = items
    .map((d) => {
      const imp = Number(d[impactKey]);
      const isRisk = imp >= 0;
      const widthPct = Math.min(49, Math.max(3, (Math.abs(imp) / maxAbs) * 48));
      const sign = imp > 0 ? "+" : "";
      const valPart = d[valKey] !== undefined ? ` <span class="shap-val-tag">(${escapeHtml(d[valKey])})</span>` : "";
      return `
        <div class="shap-row">
          <div class="shap-name" title="${escapeHtml(d[labelKey])}">${escapeHtml(d[labelKey])}${valPart}</div>
          <div class="diverging-track">
            <div class="diverging-zero"></div>
            <div class="diverging-bar ${isRisk ? "bar-risk" : "bar-safe"}" style="width:${widthPct}%"></div>
          </div>
          <div class="shap-impact ${isRisk ? "impact-risk" : "impact-safe"}">${sign}${imp.toFixed(2)}</div>
        </div>
      `;
    })
    .join("");
}

/* ---- WORKSPACE 1: SINGLE URL INSPECTOR ---- */
async function inspectSingleUrl(targetUrl) {
  const scanBtn = document.getElementById("scan-url-btn");
  scanBtn.disabled = true;
  scanBtn.textContent = "Scanning...";

  try {
    const resp = await fetch("/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: targetUrl, engine: state.engine }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Scoring failed");

    document.getElementById("api-status-text").textContent = `Online · ${data.latency_ms}ms`;
    document.getElementById("latency-badge").textContent = `Scored in ${data.latency_ms} ms`;

    // 1. Dissector
    const strip = document.getElementById("dissector-strip");
    strip.innerHTML = (data.dissection || [])
      .map(
        (seg) => `
        <div class="seg-block-item seg-${seg.risk}">
          <div class="seg-part">${escapeHtml(seg.part)}</div>
          <div class="seg-text">${escapeHtml(seg.text)}</div>
          <span class="seg-badge">${escapeHtml(seg.badge)}</span>
        </div>
      `
      )
      .join("");

    // 2. Radial Gauge & Verdict
    const prob = Number(data.phishing_probability);
    const pctStr = (prob * 100).toFixed(1);
    const arc = document.getElementById("gauge-arc");
    const offset = GAUGE_CIRCUMFERENCE * (1 - Math.min(1, Math.max(0, prob)));
    arc.style.strokeDashoffset = offset.toFixed(1);
    arc.style.stroke = actionColor(data.action);

    document.getElementById("gauge-pct").textContent = `${pctStr}%`;
    const vBadge = document.getElementById("verdict-badge");
    vBadge.textContent = data.action === "WARN" ? "WARN / STEP-UP MFA" : data.action;
    vBadge.className = `verdict-pill ${actionClass(data.action)}`;
    document.getElementById("verdict-desc").textContent = actionDescription(data.action, pctStr);
    document.getElementById("ruler-pin").style.left = `${Math.min(100, Math.max(0, prob * 100))}%`;

    // 3. Char-CNN Cross-Check
    const cnnPct = (Number(data.char_cnn_probability) * 100).toFixed(1);
    document.getElementById("cnn-score-text").textContent = `${cnnPct}%`;
    const cnnBar = document.getElementById("cnn-score-bar");
    cnnBar.style.width = `${cnnPct}%`;
    cnnBar.style.background = Number(data.char_cnn_probability) >= 0.5 ? "var(--danger)" : "var(--accent)";

    // 4. SHAP Waterfall
    renderDivergingBars("shap-list", data.top_reasons);

    // 5. 33-Feature Matrix
    state.featureGroups = data.feature_groups || {};
    renderTelemetryGrid(document.getElementById("feature-filter").value);
  } catch (err) {
    document.getElementById("api-status-text").textContent = "Error";
    console.error(err);
  } finally {
    scanBtn.disabled = false;
    scanBtn.textContent = "Inspect URL";
  }
}

function renderTelemetryGrid(filterText = "") {
  const q = filterText.trim().toLowerCase();
  const grid = document.getElementById("telemetry-grid");
  const html = Object.entries(state.featureGroups)
    .map(([groupName, items]) => {
      const filtered = q
        ? items.filter((it) => it.label.toLowerCase().includes(q) || it.key.toLowerCase().includes(q))
        : items;
      if (!filtered.length) return "";
      const rows = filtered
        .map((it) => `<div class="feat-item"><span>${escapeHtml(it.label)}</span><strong>${it.value}</strong></div>`)
        .join("");
      return `<div class="feat-group-box"><div class="feat-group-title">${escapeHtml(groupName)}</div>${rows}</div>`;
    })
    .join("");
  grid.innerHTML = html || `<div class="card-sub">No matching signals.</div>`;
}

document.getElementById("scan-url-btn").addEventListener("click", () => {
  const v = document.getElementById("url-input").value.trim();
  if (v) inspectSingleUrl(v);
});

document.getElementById("url-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    const v = e.target.value.trim();
    if (v) inspectSingleUrl(v);
  }
});

document.getElementById("clear-url-btn").addEventListener("click", () => {
  const inp = document.getElementById("url-input");
  inp.value = "";
  inp.focus();
});

document.querySelectorAll(".preset-chip[data-url]").forEach((chip) => {
  chip.addEventListener("click", () => {
    const u = chip.dataset.url;
    document.getElementById("url-input").value = u;
    inspectSingleUrl(u);
  });
});

document.getElementById("toggle-telemetry").addEventListener("click", (e) => {
  const grid = document.getElementById("telemetry-grid");
  const hidden = grid.classList.toggle("hidden");
  e.target.textContent = hidden ? "Show All Signals" : "Hide Signals";
});

document.getElementById("feature-filter").addEventListener("input", (e) => {
  const grid = document.getElementById("telemetry-grid");
  if (grid.classList.contains("hidden")) {
    grid.classList.remove("hidden");
    document.getElementById("toggle-telemetry").textContent = "Hide Signals";
  }
  renderTelemetryGrid(e.target.value);
});

/* ---- WORKSPACE 2: HYBRID EMAIL + URL ---- */
async function runHybridScan() {
  const btn = document.getElementById("run-hybrid-btn");
  btn.disabled = true;
  btn.textContent = "Fusing Signals...";
  try {
    const url = document.getElementById("hyb-url-input").value.trim();
    const email_text = document.getElementById("hyb-email-input").value;
    const resp = await fetch("/score-hybrid", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, email_text, engine: state.engine }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Hybrid scan failed");

    const uPct = (data.url_probability * 100).toFixed(1);
    const ePct = (data.email_probability * 100).toFixed(1);
    const hPct = (data.hybrid_probability * 100).toFixed(1);

    document.getElementById("hyb-url-prob").textContent = `${uPct}%`;
    document.getElementById("hyb-url-bar").style.width = `${uPct}%`;
    document.getElementById("hyb-url-bar").style.background = data.url_probability >= 0.5 ? "var(--danger)" : "var(--accent)";

    document.getElementById("hyb-email-prob").textContent = `${ePct}%`;
    document.getElementById("hyb-email-bar").style.width = `${ePct}%`;
    document.getElementById("hyb-email-bar").style.background = data.email_probability >= 0.5 ? "var(--danger)" : "var(--accent)";

    document.getElementById("hyb-fused-prob").textContent = `${hPct}%`;
    const pill = document.getElementById("hyb-verdict-pill");
    pill.textContent = data.action;
    pill.className = `verdict-pill ${actionClass(data.action)}`;
    document.getElementById("hyb-latency-foot").textContent = `Evaluated in ${data.latency_ms} ms · Char-CNN URL check: ${(data.char_cnn_probability * 100).toFixed(1)}%`;

    const mappedTerms = (data.top_email_terms || []).map((t) => ({
      label: `"${t.term}"`,
      impact: t.contribution,
    }));
    renderDivergingBars("hyb-terms-list", mappedTerms, "label", "unused", "impact");
    renderDivergingBars("hyb-shap-list", data.top_url_reasons);
  } catch (err) {
    console.error(err);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Hybrid Threat Fusion";
  }
}

document.getElementById("run-hybrid-btn").addEventListener("click", runHybridScan);

document.getElementById("hyb-preset-phish").addEventListener("click", () => {
  document.getElementById("hyb-url-input").value = "https://secure-wellsfargo-verify.workers.dev/auth/login";
  document.getElementById("hyb-email-input").value =
    "URGENT SECURITY NOTICE: Your bank account has been temporarily suspended due to unusual wire transfer activity. Please verify your account credentials immediately within 24 hours using the secure link below to prevent permanent closure.";
  runHybridScan();
});

document.getElementById("hyb-preset-safe").addEventListener("click", () => {
  document.getElementById("hyb-url-input").value = "https://www.chase.com/personal/checking/online-banking";
  document.getElementById("hyb-email-input").value =
    "Hi team, attached are the notes and action items from Tuesday's quarterly treasury planning meeting. Let me know if you have updates before Friday afternoon.";
  runHybridScan();
});

/* ---- WORKSPACE 3: BATCH CSV AUDIT ---- */
async function executeBatch(formData, isDemo = false) {
  const demoBtn = document.getElementById("run-demo-batch");
  demoBtn.disabled = true;
  demoBtn.textContent = "Scoring Batch...";
  try {
    const endpoint = `/score-batch?engine=${state.engine}${isDemo ? "&demo=1" : ""}`;
    const resp = await fetch(endpoint, {
      method: "POST",
      body: isDemo ? null : formData,
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Batch failed");

    state.batchRows = data.rows || [];
    state.batchCsv = data.csv_content || "";
    state.batchFilter = "ALL";

    document.getElementById("batch-results-area").classList.remove("hidden");
    document.getElementById("download-batch-csv").classList.remove("hidden");
    document.getElementById("b-total").textContent = data.total.toLocaleString();
    document.getElementById("b-blocked").textContent = data.blocked.toLocaleString();
    document.getElementById("b-warned").textContent = data.warned.toLocaleString();
    document.getElementById("b-allowed").textContent = data.allowed.toLocaleString();
    document.getElementById("batch-time-meta").textContent = `(${data.total} URLs scored in ${data.latency_ms} ms)`;

    renderBatchTable();
  } catch (err) {
    alert(err.message);
  } finally {
    demoBtn.disabled = false;
    demoBtn.textContent = "Audit 200 Held-Out Test URLs";
  }
}

function renderBatchTable() {
  const tbody = document.getElementById("batch-tbody");
  const rows =
    state.batchFilter === "ALL"
      ? state.batchRows
      : state.batchRows.filter((r) => r.action === state.batchFilter);

  tbody.innerHTML = rows
    .map(
      (r, idx) => `
      <tr>
        <td>${idx + 1}</td>
        <td class="url-cell" title="${escapeHtml(r.url)}">${escapeHtml(r.url)}</td>
        <td><strong>${(Number(r.phishing_probability) * 100).toFixed(1)}%</strong></td>
        <td><span class="verdict-pill ${actionClass(r.action)}">${r.action}</span></td>
        <td><button class="link-btn inspect-jump" data-url="${escapeHtml(r.url)}" type="button">Inspect &rarr;</button></td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll(".inspect-jump").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.url;
      document.getElementById("url-input").value = target;
      switchTab("inspector");
      inspectSingleUrl(target);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
}

document.getElementById("run-demo-batch").addEventListener("click", () => executeBatch(null, true));

document.getElementById("csv-file-input").addEventListener("change", (e) => {
  if (e.target.files.length) {
    const fd = new FormData();
    fd.append("file", e.target.files[0]);
    executeBatch(fd, false);
  }
});

const dz = document.getElementById("csv-dropzone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    const fd = new FormData();
    fd.append("file", e.dataTransfer.files[0]);
    executeBatch(fd, false);
  }
});

document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.batchFilter = btn.dataset.filter;
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderBatchTable();
  });
});

document.getElementById("download-batch-csv").addEventListener("click", () => {
  if (!state.batchCsv) return;
  const blob = new Blob([state.batchCsv], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "bankguard_scored_urls.csv";
  a.click();
});

/* ---- WORKSPACE 4: 6-MODEL BENCHMARK & GALLERY ---- */
async function loadAnalytics() {
  try {
    const resp = await fetch("/api/analytics");
    const data = await resp.json();
    state.analyticsLoaded = true;

    const tb = data.business;
    document.getElementById("an-savings").textContent = `$${Math.round(tb.net_savings_vs_no_ai_usd).toLocaleString()}`;
    document.getElementById("an-recall").textContent = `${(tb.champion_at_optimal.recall * 100).toFixed(2)}%`;
    document.getElementById("an-evasion").textContent = `${(data.evasion_summary.mean_hardened * 100).toFixed(1)}%`;
    document.getElementById("an-hours").textContent = `${tb.champion_at_optimal.analyst_hours_saved.toFixed(1)} hrs`;

    const tbody = document.getElementById("benchmark-tbody");
    tbody.innerHTML = (data.models || [])
      .map((m) => {
        const isChamp = m.model.includes("LightGBM");
        const badge = isChamp ? ` <span class="subtle-pill">Champion</span>` : "";
        return `
          <tr>
            <td><strong>${escapeHtml(m.model)}</strong>${badge}</td>
            <td>${Number(m.precision).toFixed(4)}</td>
            <td>${Number(m.recall).toFixed(4)}</td>
            <td><strong>${Number(m.f1).toFixed(4)}</strong></td>
            <td>${Number(m.roc_auc).toFixed(4)}</td>
            <td>${Number(m.pr_auc).toFixed(4)}</td>
            <td>${m.fp} / ${m.fn}</td>
            <td class="mono">${Number(m.latency_ms_per_1k).toFixed(1)} ms</td>
          </tr>
        `;
      })
      .join("");

    const gal = document.getElementById("figures-gallery");
    gal.innerHTML = (data.figures || [])
      .map(
        (fig) => `
        <div class="fig-card" data-src="/figures/${fig.file}" data-title="${escapeHtml(fig.title)}">
          <img src="/figures/${fig.file}" alt="${escapeHtml(fig.title)}" loading="lazy" />
          <div class="fig-caption">${escapeHtml(fig.title)}</div>
        </div>
      `
      )
      .join("");

    gal.querySelectorAll(".fig-card").forEach((card) => {
      card.addEventListener("click", () => {
        document.getElementById("lightbox-img").src = card.dataset.src;
        document.getElementById("lightbox-title").textContent = card.dataset.title;
        document.getElementById("lightbox").classList.remove("hidden");
      });
    });
  } catch (err) {
    console.error(err);
  }
}

document.getElementById("lightbox-close").addEventListener("click", () => {
  document.getElementById("lightbox").classList.add("hidden");
});
document.getElementById("lightbox").addEventListener("click", (e) => {
  if (e.target.id === "lightbox") document.getElementById("lightbox").classList.add("hidden");
});

/* ---- INITIAL BOOT ---- */
window.addEventListener("DOMContentLoaded", () => {
  inspectSingleUrl(document.getElementById("url-input").value.trim());
  runHybridScan();
});
