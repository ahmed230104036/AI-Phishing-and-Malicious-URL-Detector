"""BankGuard AI — Minimalist Fintech Security Console (Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.flask_api import FEATURE_LABELS
from src.features import FEATURE_NAMES, extract_features_df, normalize_url
from src.hybrid_scorer import combine_url_and_email, explain_email_text
from src.train_char_cnn import CharCNN, predict_char_cnn_probs

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="BankGuard AI — URL & Email Threat Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1180px; }
  .bg-header {
    display: flex; align-items: center; justify-content: space-between;
    background: #0f172a; color: #f8fafc; padding: 18px 24px;
    border-radius: 12px; margin-bottom: 20px; border: 1px solid #1e293b;
  }
  .bg-brand { display: flex; align-items: center; gap: 14px; }
  .bg-title { font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; }
  .bg-sub { font-size: 0.85rem; color: #94a3b8; margin: 2px 0 0 0; }
  .bg-tag {
    font-size: 0.75rem; font-weight: 600; color: #38bdf8;
    background: rgba(56, 189, 248, 0.12); padding: 5px 12px;
    border-radius: 999px; border: 1px solid rgba(56, 189, 248, 0.3);
  }
  .verdict-card {
    padding: 16px 20px; border-radius: 10px; background: #ffffff;
    border: 1px solid #e2e8f0; border-left-width: 5px; margin: 12px 0 18px 0;
  }
  .v-allow { border-left-color: #16a34a; background: #f0fdf4; }
  .v-warn  { border-left-color: #d97706; background: #fffbeb; }
  .v-block { border-left-color: #dc2626; background: #fef2f2; }
  .v-label { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; }
  .v-allow .v-label { color: #166534; }
  .v-warn  .v-label { color: #92400e; }
  .v-block .v-label { color: #991b1b; }
  .v-headline { font-size: 1.25rem; font-weight: 700; color: #0f172a; margin-top: 2px; }
  .v-desc { font-size: 0.86rem; color: #475569; margin-top: 4px; }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  .kpi-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px;
  }
  .kpi-title { font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 1.4rem; font-weight: 700; color: #0f172a; margin-top: 4px; }
  .section-note { font-size: 0.85rem; color: #64748b; margin-bottom: 10px; }
</style>
"""

HEADER_HTML = """
<div class="bg-header">
  <div class="bg-brand">
    <svg viewBox="0 0 36 36" width="34" height="34" aria-hidden="true">
      <rect x="2" y="2" width="32" height="32" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="2.2"/>
      <line x1="14" y1="18" x2="23" y2="12.5" stroke="#38bdf8" stroke-width="2"/>
      <line x1="14" y1="18" x2="23" y2="23.5" stroke="#38bdf8" stroke-width="2"/>
      <circle cx="12.5" cy="18" r="3.4" fill="#38bdf8"/>
      <circle cx="24" cy="12" r="2.7" fill="#f8fafc"/>
      <circle cx="24" cy="24" r="2.7" fill="#f8fafc"/>
    </svg>
    <div>
      <div class="bg-title">BankGuard AI</div>
      <div class="bg-sub">Pre-Click Phishing URL &amp; Email Inspection Console</div>
    </div>
  </div>
  <div class="bg-tag">CET433 &middot; Retail Bank Policy Engine</div>
</div>
"""


@st.cache_resource
def load_assets():
    champion = joblib.load(MODELS_DIR / "best_pipeline.joblib")
    hardened = joblib.load(MODELS_DIR / "hardened_pipeline.joblib")
    email_pipe = joblib.load(MODELS_DIR / "email_tfidf_pipeline.joblib")

    char_cnn = CharCNN()
    char_cnn.load_state_dict(torch.load(MODELS_DIR / "char_cnn.pt", map_location="cpu", weights_only=True))
    char_cnn.eval()

    with open(REPORTS_DIR / "analysis_summary.json", encoding="utf-8") as f:
        analysis = json.load(f)
    with open(REPORTS_DIR / "email_tfidf_metrics.json", encoding="utf-8") as f:
        email_metrics = json.load(f)
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    return champion, hardened, email_pipe, char_cnn, analysis, email_metrics, comp_df


def score_single_url(pipe, url: str) -> tuple[float, pd.DataFrame, list[tuple[str, float, float]]]:
    feats = extract_features_df([url])
    prob = float(pipe.predict_proba(feats)[0, 1])

    imputer = pipe.named_steps["imputer"]
    clf = pipe.named_steps["clf"]
    feats_imp = pd.DataFrame(imputer.transform(feats), columns=FEATURE_NAMES)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(feats_imp)
    if isinstance(sv, list):
        sv = sv[1]
    sv_1d = np.asarray(sv).reshape(-1)
    contribs = sorted(
        zip(FEATURE_NAMES, feats_imp.iloc[0].values, sv_1d),
        key=lambda x: abs(x[2]),
        reverse=True,
    )
    return prob, feats, contribs


def render_verdict_card(action: str, prob: float, opt_t: float, subtitle: str = "") -> None:
    if action == "BLOCK":
        css, title, desc = (
            "v-block",
            f"BLOCK — High-Confidence Phishing ({prob:.1%})",
            subtitle or "Exceeds auto-block threshold (50%). Recommended action: block navigation immediately.",
        )
    elif action == "WARN":
        css, title, desc = (
            "v-warn",
            f"WARN / STEP-UP AUTH — Suspicious ({prob:.1%})",
            subtitle or f"Within cost-optimal review band ({opt_t:.0%} – 50%). Recommended action: show warning banner or SOC review.",
        )
    else:
        css, title, desc = (
            "v-allow",
            f"ALLOW — Low Risk ({prob:.1%})",
            subtitle or f"Below cost-optimal threshold ({opt_t:.0%}). Safe to proceed.",
        )
    st.markdown(
        f"""
        <div class="verdict-card {css}">
          <div class="v-label">Bank Policy Decision</div>
          <div class="v-headline">{title}</div>
          <div class="v-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_shap_bars(contribs: list[tuple[str, float, float]], title: str = "Top SHAP Drivers") -> None:
    top7 = contribs[:7][::-1]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    labels = [f"{FEATURE_LABELS.get(f, f)} ({v:.2g})" for f, v, _ in top7]
    vals = [s for _, _, s in top7]
    bar_colors = ["#dc2626" if s > 0 else "#0284c7" for s in vals]
    ax.barh(labels, vals, color=bar_colors, height=0.62)
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_xlabel("SHAP Impact (+ Risk | - Safe)", fontsize=9, color="#475569")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(HEADER_HTML, unsafe_allow_html=True)

    champion, hardened, email_pipe, char_cnn, analysis, email_metrics, comp_df = load_assets()
    opt_t = float(analysis["optimal_threshold"])

    with st.sidebar:
        st.subheader("Engine Configuration")
        engine_choice = st.radio(
            "Active URL Model",
            ["Adversarially Hardened LightGBM", "Standard Champion LightGBM"],
            index=0,
        )
        active_pipe = hardened if "Hardened" in engine_choice else champion
        show_cnn = st.checkbox("Cross-check with 1D Char-CNN", value=True)
        st.divider()
        st.caption("Operational Policy")
        st.write(f"- **Allow:** `< {opt_t:.0%}`")
        st.write(f"- **Warn / Review:** `{opt_t:.0%} – 50%`")
        st.write("- **Auto-Block:** `>= 50%`")
        st.divider()
        st.caption("Chrome Extension")
        st.code("python -m app.flask_api", language="powershell")
        st.caption("Load `extension/` in `chrome://extensions` (Developer Mode) to inspect live browser tabs.")

    tb = analysis["threshold_and_business"]
    st.markdown(
        f"""
        <div class="kpi-row">
          <div class="kpi-card"><div class="kpi-title">Champion F1 (LightGBM)</div><div class="kpi-val">0.9376</div></div>
          <div class="kpi-card"><div class="kpi-title">Char-CNN PR-AUC</div><div class="kpi-val">0.9905</div></div>
          <div class="kpi-card"><div class="kpi-title">Email TF-IDF F1</div><div class="kpi-val">{email_metrics['f1']:.4f}</div></div>
          <div class="kpi-card"><div class="kpi-title">Net Savings (Test Batch)</div><div class="kpi-val">${tb['net_savings_vs_no_ai_usd']:,.0f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_url, tab_hybrid, tab_batch, tab_analytics = st.tabs(
        ["URL Scanner", "Email + URL Hybrid", "Batch CSV Scoring", "Benchmarks & Robustness"]
    )

    # ---- TAB 1: URL SCANNER ----
    with tab_url:
        st.markdown('<div class="section-note">Select a quick example or paste any URL to evaluate before click.</div>', unsafe_allow_html=True)
        if "url_box" not in st.session_state:
            st.session_state["url_box"] = "https://www.chase.com/personal/checking/online-banking"

        p1, p2, p3, p4 = st.columns(4)
        if p1.button("Legitimate Bank", use_container_width=True):
            st.session_state["url_box"] = "https://www.chase.com/personal/checking/online-banking"
        if p2.button("Brand Spoof (.cfd)", use_container_width=True):
            st.session_state["url_box"] = "http://allegro.mynavy.cfd/vpcmr8m3vnd"
        if p3.button("Cloud Subdomain Phish", use_container_width=True):
            st.session_state["url_box"] = "https://secure-wellsfargo-verify.workers.dev/auth/login?session=8821"
        if p4.button("Obfuscated Evasion", use_container_width=True):
            st.session_state["url_box"] = "http://paypal-security-update.top/%6c%6f%67%69%6e/about-us/news/2026/overview.html"

        c_in, c_btn = st.columns([5, 1])
        url_val = c_in.text_input("Target URL", key="url_box", label_visibility="collapsed", placeholder="Paste URL here...")
        run_scan = c_btn.button("Analyze URL", type="primary", use_container_width=True)

        if run_scan or url_val:
            norm = normalize_url(url_val)
            prob, feats_df, contribs = score_single_url(active_pipe, norm)
            action = "BLOCK" if prob >= 0.50 else ("WARN" if prob >= opt_t else "ALLOW")
            cnn_prob = float(predict_char_cnn_probs(char_cnn, [norm])[0]) if show_cnn else None

            render_verdict_card(action, prob, opt_t)

            m1, m2, m3 = st.columns(3)
            m1.metric("LightGBM Risk Score", f"{prob:.2%}")
            if cnn_prob is not None:
                m2.metric("1D Char-CNN Cross-Check", f"{cnn_prob:.2%}")
            else:
                m2.metric("Hostname Entropy", f"{feats_df['hostname_entropy'].iloc[0]:.2f} bits")
            m3.metric("URL Length / Subdomains", f"{int(feats_df['url_length'].iloc[0])} ch / {int(feats_df['subdomain_count'].iloc[0])}")

            plot_shap_bars(contribs, title="Why This URL Received This Score (SHAP)")

            with st.expander("Inspect Extracted Lexical & Host Features"):
                renamed = {FEATURE_LABELS.get(k, k): float(feats_df[k].iloc[0]) for k in FEATURE_NAMES}
                st.dataframe(pd.DataFrame.from_dict(renamed, orient="index", columns=["Value"]), use_container_width=True)

    # ---- TAB 2: EMAIL + URL HYBRID (STRETCH GOAL) ----
    with tab_hybrid:
        st.markdown(
            '<div class="section-note">Stretch Goal: Combine Email-Body TF-IDF scoring with URL analysis to detect social-engineering attacks even on clean-looking links.</div>',
            unsafe_allow_html=True,
        )
        if "hyb_url" not in st.session_state:
            st.session_state["hyb_url"] = "https://secure-wellsfargo-verify.workers.dev/auth/login"
        if "hyb_email" not in st.session_state:
            st.session_state["hyb_email"] = (
                "URGENT SECURITY NOTICE: Your bank account has been temporarily suspended due to unusual wire transfer activity. "
                "Please verify your account credentials immediately within 24 hours by clicking the link below to avoid permanent closure."
            )

        hb1, hb2 = st.columns(2)
        if hb1.button("Load Phishing Bank Email Sample", use_container_width=True):
            st.session_state["hyb_url"] = "https://secure-wellsfargo-verify.workers.dev/auth/login"
            st.session_state["hyb_email"] = (
                "URGENT SECURITY NOTICE: Your bank account has been temporarily suspended due to unusual wire transfer activity. "
                "Please verify your account credentials immediately within 24 hours by clicking the link below to avoid permanent closure."
            )
        if hb2.button("Load Legitimate Update Sample", use_container_width=True):
            st.session_state["hyb_url"] = "https://www.chase.com/personal/checking/online-banking"
            st.session_state["hyb_email"] = (
                "Hello team, attached are the minutes from our Tuesday quarterly review meeting. "
                "Let me know if you have any feedback on the project schedule before Friday afternoon."
            )

        h_url = st.text_input("Link Inside Email", key="hyb_url")
        h_email = st.text_area("Email Body Text", key="hyb_email", height=130)

        if st.button("Run Hybrid Email + URL Inspection", type="primary"):
            norm_u = normalize_url(h_url)
            p_url, _, url_contribs = score_single_url(active_pipe, norm_u)
            p_email, email_terms = explain_email_text(email_pipe, h_email, top_k=7)
            fused = combine_url_and_email(p_url, p_email, opt_t=opt_t)

            render_verdict_card(
                fused["action"],
                fused["hybrid_probability"],
                opt_t,
                subtitle=f"Combined risk from URL ({p_url:.1%}) and Email Text TF-IDF ({p_email:.1%}).",
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("URL Risk (LightGBM)", f"{p_url:.2%}")
            c2.metric("Email Body Risk (TF-IDF)", f"{p_email:.2%}")
            c3.metric("Fused Hybrid Risk", f"{fused['hybrid_probability']:.2%}")

            col_l, col_r = st.columns(2)
            with col_l:
                plot_shap_bars(url_contribs, title="URL SHAP Drivers")
            with col_r:
                st.markdown("**Top Email Text TF-IDF Signals**")
                if email_terms:
                    term_df = pd.DataFrame(email_terms)
                    term_df["Direction"] = np.where(term_df["contribution"] > 0, "Phishing Cue", "Benign Cue")
                    term_df["contribution"] = term_df["contribution"].round(4)
                    st.dataframe(term_df.rename(columns={"term": "Word / N-gram", "contribution": "Weight"}), use_container_width=True)
                else:
                    st.info("Enter email text to see TF-IDF term weights.")

    # ---- TAB 3: BATCH CSV SCORING ----
    with tab_batch:
        st.markdown('<div class="section-note">Upload a CSV containing a `url` column (for example, `data/processed/test.csv`) to score URLs in bulk.</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if "url" not in df_in.columns:
                st.error("The uploaded CSV must include a column named `url`.")
            else:
                feats_batch = extract_features_df(df_in["url"].astype(str))
                probs = active_pipe.predict_proba(feats_batch)[:, 1]
                actions = np.where(probs >= 0.50, "BLOCK", np.where(probs >= opt_t, "WARN", "ALLOW"))
                df_out = df_in.copy()
                df_out["phishing_prob"] = np.round(probs, 4)
                df_out["action"] = actions

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Scored", f"{len(df_out):,}")
                k2.metric("Blocked", f"{int((actions == 'BLOCK').sum()):,}")
                k3.metric("Warned", f"{int((actions == 'WARN').sum()):,}")
                k4.metric("Allowed", f"{int((actions == 'ALLOW').sum()):,}")

                st.dataframe(df_out.head(100), use_container_width=True)
                st.download_button(
                    "Download Scored CSV",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="bankguard_scored_urls.csv",
                    mime="text/csv",
                )

    # ---- TAB 4: BENCHMARKS & ROBUSTNESS ----
    with tab_analytics:
        st.subheader("6-Algorithm Held-Out URL Benchmark (Including Optional 1D Char-CNN)")
        st.dataframe(
            comp_df[["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "fp", "fn", "latency_ms_per_1k"]].round(4),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIG_DIR / "threshold_cost_curve.png"), caption="Business Cost Optimization (t* = 0.16)")
            st.image(str(FIG_DIR / "shap_summary.png"), caption="Global SHAP Summary (LightGBM)")
        with c2:
            st.image(str(FIG_DIR / "evasion_robustness.png"), caption="Adversarial Evasion Before vs. After Hardening")
            st.image(str(FIG_DIR / "pr_roc_curves.png"), caption="ROC & Precision-Recall Curves")


if __name__ == "__main__":
    main()
