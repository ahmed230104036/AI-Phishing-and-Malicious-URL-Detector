"""Generate a 12-slide 10-minute defense presentation (.pptx) with embedded charts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src.generate_docs import TEAM_MEMBERS

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
PRES_DIR = ROOT / "presentation"

NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
ACCENT = RGBColor(0xD9, 0x53, 0x4F)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)


def add_header(slide, title: str, subtitle: str = ""):
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.15), Inches(12.3), Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = subtitle
        r2.font.size = Pt(12)
        r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)


def add_bullets(slide, left: float, top: float, width: float, height: float, bullets: list[str], size: int = 15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = f"• {text}"
        r.font.size = Pt(size)
        r.font.color.rgb = DARK


def main() -> None:
    PRES_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "metrics_summary.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(REPORTS_DIR / "analysis_summary.json", encoding="utf-8") as f:
        analysis = json.load(f)
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")

    tb_biz = analysis["threshold_and_business"]
    ev = analysis["evasion"]
    shap_info = analysis["shap"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    box = s1.shapes.add_textbox(Inches(0.9), Inches(1.2), Inches(11.5), Inches(5.3))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "CET433 — Selected Topics in Cyber | Fall 2026 | Elsewedy University of Technology"
    p.font.size = Pt(14)
    p.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(18)
    p2.text = "BankGuard AI:\nPhishing & Malicious URL Detector for Banks"
    p2.font.size = Pt(36)
    p2.font.bold = True
    p2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p3 = tf.add_paragraph()
    p3.space_before = Pt(14)
    p3.text = "Pre-Click Threat Scoring • Cost-Optimal Policy • SHAP Explainability • Adversarial Hardening"
    p3.font.size = Pt(17)
    p3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    p4 = tf.add_paragraph()
    p4.space_before = Pt(28)
    p4.text = "Instructors: Dr. Mariam Labib & Eng. Maryam Adel\nAuthor: " + " | ".join(f"{m['name']} ({m['id']})" for m in TEAM_MEMBERS)
    p4.font.size = Pt(14)
    p4.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Slide 2: Market Need & Cost Model
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem & Retail Bank Market Case", "Why reactive blocklists fail before the click")
    add_bullets(
        s2, 0.7, 1.4, 11.8, 5.5,
        [
            "Target Customer: Retail bank fraud/SOC teams, email gateways, and browser-extension security vendors.",
            "Problem: Attackers spin up fresh look-alike domains (e.g., .cfd, workers.dev) faster than blocklists update—victims click before signatures exist.",
            "Solution: Pre-click AI scoring (< 1 ms) on lexical, entropy, hosting, and brand-impersonation signals.",
            "Stated Bank Cost Model: Missed phishing (FN) = $250 expected fraud loss; False block (FP) = $15 support/review cost; 4 min SOC time saved per caught threat.",
            "Success Targets: Test F1 >= 0.90, PR-AUC >= 0.97, auditable SHAP error explanations, and evasion hardening.",
        ],
        size=18,
    )

    # Slide 3: Public Data & Leak-Free Protocol
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Public Datasets & Zero-Leakage Protocol", "Strict temporal + domain-disjoint evaluation")
    add_bullets(
        s3, 0.6, 1.35, 5.8, 5.6,
        [
            "4 Verified Sources: PhishTank (timestamps), OpenPhish (live 2026), Buber Legitimate (full paths), UCI PhiUSIIL Benign (CC BY 4.0).",
            "Deduplication & Capping: Removed duplicate URLs/hostnames; capped domains to prevent campaign memorization.",
            "Chronological Phishing Split: Train <= 2026-11-23 | Test >= 2026-11-23 (future campaigns).",
            "Domain-Disjoint Benign Split: Zero registered-domain overlap between Train (18,512) and Test (4,627).",
            "Automated Leakage Check: Exact URL overlap = 0 | Hostname overlap = 0.",
        ],
        size=15,
    )
    s3.shapes.add_picture(str(FIG_DIR / "eda_dataset_overview.png"), Inches(6.55), Inches(1.55), width=Inches(6.3))

    # Slide 4: 33 Features & EDA
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Exploratory Analysis & 33 Lexical URL Features", "Deterministic zero-leakage feature extraction")
    add_bullets(
        s4, 0.6, 1.3, 12.0, 1.9,
        [
            "5 Feature Families: Lengths & tokens | Special symbols & hex encoding | Shannon entropy | Host/TLD/free-cloud flags | Banking keywords & brand impersonation.",
            "Balanced corpus design avoids path-length and HTTP/HTTPS shortcuts while capturing real phishing cues.",
        ],
        size=15,
    )
    s4.shapes.add_picture(str(FIG_DIR / "eda_feature_distributions.png"), Inches(0.8), Inches(3.15), width=Inches(11.7))

    # Slide 5: Pipeline Architecture
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Unified End-to-End Architecture", "From raw URL string to explainable bank action")
    add_bullets(
        s5, 0.8, 1.5, 11.7, 5.2,
        [
            "Step 1 — Split Before Fit: Chronological + domain-disjoint split locked before any preprocessing.",
            "Step 2 — Isolated scikit-learn Pipelines: SimpleImputer (+ StandardScaler for LogReg/MLP) fitted strictly on X_train.",
            "Step 3 — 5-Fold Stratified CV Tuning: Tuned Random Forest, XGBoost, and LightGBM vs. Logistic Regression Baseline & MLP Neural Net.",
            "Step 4 — Cost-Optimal 3-Tier Policy: ALLOW (< 0.16) | WARN / Step-Up Auth (0.16 – 0.50) | AUTO-BLOCK (>= 0.50).",
            "Step 5 — Explain & Harden: SHAP TreeExplainer + Adversarial Evasion augmentation -> Streamlit & Flask Deployment.",
        ],
        size=18,
    )

    # Slide 6: Model Comparison
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Benchmark Results Across 5 Algorithms", "Champion LightGBM improves F1 by +10.66 points over Baseline")
    s6.shapes.add_picture(str(FIG_DIR / "model_comparison.png"), Inches(0.5), Inches(1.35), width=Inches(7.3))
    bullets6 = [
        f"{r['model']}: F1={r['f1']:.4f} | PR-AUC={r['pr_auc']:.4f} (FP={int(r['fp'])}, FN={int(r['fn'])})"
        for _, r in comp_df.iterrows()
    ]
    add_bullets(s6, 7.9, 1.55, 5.0, 5.2, bullets6, size=14)

    # Slide 7: ROC, PR & Confusion Matrices
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Ranking Quality & Error Reduction", "ROC / Precision-Recall curves and Confusion Matrix gains")
    s7.shapes.add_picture(str(FIG_DIR / "pr_roc_curves.png"), Inches(0.45), Inches(1.45), width=Inches(6.5))
    s7.shapes.add_picture(str(FIG_DIR / "confusion_matrices.png"), Inches(7.05), Inches(1.65), width=Inches(5.8))

    # Slide 8: Cost-Optimal Threshold & ROI
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Business Cost Calibration & ROI", "Minimizing total fraud + support cost at t* = 0.16")
    s8.shapes.add_picture(str(FIG_DIR / "threshold_cost_curve.png"), Inches(0.5), Inches(1.4), width=Inches(7.1))
    add_bullets(
        s8, 7.8, 1.55, 5.1, 5.2,
        [
            f"No AI Loss (4,627 URLs): ${tb_biz['no_ai_cost_usd']:,.0f} (1,213 missed attacks).",
            f"Baseline LogReg Cost: ${tb_biz['baseline_at_0_50']['total_cost_usd']:,.0f} (FN=99, FP=354).",
            f"Champion LightGBM (t*=0.16): Recall jumps to 99.01% (only 12 FN!).",
            f"Total Cost Drops to ${tb_biz['champion_at_optimal']['total_cost_usd']:,.0f} -> ${tb_biz['net_savings_vs_no_ai_usd']:,.0f} net savings.",
            f"SOC Efficiency: {tb_biz['champion_at_optimal']['analyst_hours_saved']:.1f} analyst hours saved on test batch.",
        ],
        size=15,
    )

    # Slide 9: SHAP Explainability
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. SHAP Explainability: Global & FN/FP Diagnostics", "Auditable reasons behind missed phishing and false alarms")
    s9.shapes.add_picture(str(FIG_DIR / "shap_summary.png"), Inches(0.45), Inches(1.35), width=Inches(5.7))
    s9.shapes.add_picture(str(FIG_DIR / "shap_fn_fp_cases.png"), Inches(6.25), Inches(1.45), width=Inches(6.6))

    # Slide 10: Evasion & Hardening
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Adversarial Evasion Testing & Hardening", "Defending against URL lengthening & obfuscation")
    s10.shapes.add_picture(str(FIG_DIR / "evasion_robustness.png"), Inches(0.45), Inches(1.4), width=Inches(7.7))
    add_bullets(
        s10, 8.3, 1.6, 4.7, 5.2,
        [
            "Tested 300 phishing URLs across 4 attack types x 4 strengths (16 scenarios).",
            f"Standard LightGBM worst-case detection dropped to {ev['worst_standard_detection']:.1%} under heavy benign path padding.",
            f"Adversarial training lifted worst-case detection to {ev['worst_hardened_detection']:.1%} and mean detection from {ev['mean_standard_detection']:.1%} -> {ev['mean_hardened_detection']:.1%}.",
            f"Clean test recall remained {ev['hardened_clean_test_recall']:.2%}.",
        ],
        size=15,
    )

    # Slide 11: Live Demo & Bonus Extensions
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Live Console, Chrome Extension & Bonus Models", "Stretch Goal (Email TF-IDF) + Optional Deep Learning (1D Char-CNN)")
    add_bullets(
        s11, 0.8, 1.45, 11.7, 5.4,
        [
            "Minimalist Streamlit Console (app/streamlit_app.py): Live URL Scanner + Batch CSV + 1D Char-CNN cross-check + human-readable SHAP bars.",
            "Stretch Goal — Email-Body TF-IDF + URL Hybrid: Trained on 14,009 real emails (Test F1 = 0.9748, PR-AUC = 0.9962) to catch social-engineering text cues.",
            "Optional Model — 1D Char-CNN (PyTorch): Highest raw ranking (ROC-AUC = 0.9962, PR-AUC = 0.9905) directly on raw URLs vs. 10x faster LightGBM + SHAP.",
            "Chrome Extension (Manifest V3 in extension/): Inspects active browser tabs live via CORS-enabled Flask API (POST /score & /score-hybrid).",
            "Quality Assurance: 8/8 automated pytest checks covering features, zero leakage, LightGBM, Char-CNN, Email TF-IDF, Extension, API, and UI.",
        ],
        size=16,
    )

    # Slide 12: Limitations, Ethics & Author
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. Limitations, Ethics & Project Summary", "Transparent risk management and end-to-end ownership")
    add_bullets(
        s12, 0.6, 1.4, 6.2, 5.4,
        [
            "Limitation: Bare compromised domains (e.g., http://www.nepbe.com/) lack lexical cues—mitigated in v2 via async WHOIS domain-age & email TF-IDF.",
            "Ethics & Privacy: Public datasets only; production gateways must hash/strip query PII before logging and keep analyst review for WARN-band alerts.",
            "Maintenance: Weekly retraining on PhishTank/OpenPhish to counter concept drift.",
        ],
        size=15,
    )
    team_bullets = [f"{m['name']} ({m['id']}): {m['role']}" for m in TEAM_MEMBERS]
    add_bullets(s12, 7.0, 1.4, 5.8, 5.4, team_bullets, size=14)

    out_path = PRES_DIR / "Project_Presentation_10Min.pptx"
    prs.save(out_path)
    print(f"Saved presentation: {out_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
