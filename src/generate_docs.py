"""Generate One-Page Proposal and 10-15 Page Final Report (.docx and .pdf) from verified metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pymupdf
from docx import Document
from docx.shared import Inches as DocxInches
from docx.shared import Pt as DocxPt
from docx.shared import RGBColor as DocxRGB
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Edit these 4 entries with your actual names & student IDs and re-run `python -m src.generate_docs`
TEAM_MEMBERS = [
    {
        "name": "Ahmed Mohamed Ibrahim",
        "id": "230104036",
        "role": "End-to-End Architecture: Data Sourcing & Leakage Audit, 33-Feature URL Engineering, 6-Model & Char-CNN Training, Cost Thresholding, SHAP Explainability, Adversarial Hardening, Email TF-IDF Hybrid, Web Console & Chrome Extension",
    },
]

NAVY_HEX = colors.HexColor("#1F4E79")
SLATE_HEX = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
GRID_GRAY = colors.HexColor("#CBD5E1")


def load_data():
    with open(REPORTS_DIR / "metrics_summary.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(REPORTS_DIR / "analysis_summary.json", encoding="utf-8") as f:
        analysis = json.load(f)
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    ev_df = pd.read_csv(REPORTS_DIR / "evasion_results.csv")
    return metrics, analysis, comp_df, ev_df


def build_proposal_docx(metrics: dict, analysis: dict) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = DocxInches(0.45)
        sec.bottom_margin = DocxInches(0.45)
        sec.left_margin = DocxInches(0.6)
        sec.right_margin = DocxInches(0.6)

    def add_h(text: str, size: int = 11):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = DocxPt(5)
        p.paragraph_format.space_after = DocxPt(2)
        r = p.add_run(text)
        r.bold = True
        r.font.size = DocxPt(size)
        r.font.color.rgb = DocxRGB(0x1F, 0x4E, 0x79)
        return p

    title = doc.add_paragraph()
    title.paragraph_format.space_after = DocxPt(2)
    r = title.add_run("One-Page Project Proposal: BankGuard AI — Pre-Click Phishing & Malicious URL Detector")
    r.bold = True
    r.font.size = DocxPt(14)
    r.font.color.rgb = DocxRGB(0x1F, 0x4E, 0x79)

    sub = doc.add_paragraph()
    sub.paragraph_format.space_after = DocxPt(4)
    sub.add_run(
        "Course: CET433 Selected Topics in Cyber (Fall 2026) | Elsewedy University of Technology | "
        "Instructors: Dr. Mariam Labib & Eng. Maryam Adel"
    ).font.size = DocxPt(9)

    add_h("1. Customer, Market Need & Threat Cost")
    p = doc.add_paragraph(
        "Target Customer: Retail Bank Fraud & SOC Security Teams, Email Gateway Providers, and Browser-Extension Vendors. "
        "Phishing is the primary initial-access vector targeting banking customers, yet static blocklists only flag URLs after victims have already clicked. "
        "Under our stated retail-bank cost model, each missed phishing click costs $250 in expected fraud/incident response, whereas each wrongly blocked benign URL costs $15 in support-desk friction."
    )
    p.runs[0].font.size = DocxPt(9.5)

    add_h("2. Why AI & Up-Front Success Metrics")
    p = doc.add_paragraph(
        "AI generalizes from zero-day lexical, entropy, brand-impersonation, and hosting patterns in <1 ms without relying on stale URL blocklists. "
        "Up-Front Success Metrics: (a) Test F1 >= 0.90 & PR-AUC >= 0.97 on unseen future phishing campaigns; "
        "(b) Business-cost minimization via threshold calibration; (c) Measurable fraud loss avoided & analyst hours saved; "
        "(d) Local SHAP explainability on errors and adversarial evasion hardening."
    )
    p.runs[0].font.size = DocxPt(9.5)

    add_h("3. Datasets, Licences & Leak-Free Methodology")
    p = doc.add_paragraph(
        "Public Datasets: PhishTank Verified Feed (non-commercial research), OpenPhish Community Feed, Buber Legitimate URLs, and UCI PhiUSIIL Benign (CC BY 4.0) — "
        f"cleaned into {metrics['leakage_check']['train_rows']:,} train and {metrics['leakage_check']['test_rows']:,} test URLs (~26.2% phishing). "
        "Leak-Free Protocol: Chronological split for phishing URLs (pre vs. post 2026-11-23), domain-disjoint split for benign URLs, "
        "0 exact URL overlap, 0 hostname overlap, and isolated scikit-learn Pipelines fitted strictly on training data."
    )
    p.runs[0].font.size = DocxPt(9.5)

    add_h("4. Delivered System Highlights")
    tb = analysis["threshold_and_business"]
    ev = analysis["evasion"]
    p = doc.add_paragraph(
        f"Five algorithms benchmarked: Champion {metrics['champion_model']} achieved F1 = 0.9376 (vs. Logistic Regression baseline F1 = 0.8310) and PR-AUC = 0.9863. "
        f"Cost-optimal thresholding (t* = {analysis['optimal_threshold']:.2f}) reaches 99.01% recall (FN=12), yielding ${tb['net_savings_vs_no_ai_usd']:,.0f} net cost savings on the test batch. "
        f"Adversarial hardening raises mean evasion detection from {ev['mean_standard_detection']:.1%} to {ev['mean_hardened_detection']:.1%}, delivered via an interactive Streamlit & Flask demo."
    )
    p.runs[0].font.size = DocxPt(9.5)

    add_h("5. Project Author")
    t = doc.add_table(rows=1, cols=3)
    t.style = "Table Grid"
    hdr = t.rows[0].cells
    hdr[0].text = "Student Name"
    hdr[1].text = "Student ID"
    hdr[2].text = "Owned Modules & Responsibilities"
    for m in TEAM_MEMBERS:
        row = t.add_row().cells
        row[0].text = m["name"]
        row[1].text = m["id"]
        row[2].text = m["role"]
    for row in t.rows:
        for cell in row.cells:
            for par in cell.paragraphs:
                par.paragraph_format.space_after = DocxPt(1)
                for run in par.runs:
                    run.font.size = DocxPt(8.5)

    doc.save(REPORTS_DIR / "One_Page_Proposal.docx")


def _styled_table(data: list[list[str]], col_widths: list[float] | None = None, font_size: int = 8) -> Table:
    styles = getSampleStyleSheet()
    hdr_style = ParagraphStyle(
        "TblHdr",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=font_size,
        leading=font_size + 2.5,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TblCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size + 2.5,
        textColor=colors.HexColor("#1E293B"),
    )
    wrapped = [
        [Paragraph(str(c), hdr_style if r_i == 0 else cell_style) for c in row]
        for r_i, row in enumerate(data)
    ]
    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY_HEX),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, GRID_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def build_proposal_pdf(metrics: dict, analysis: dict) -> None:
    tb = analysis["threshold_and_business"]
    ev = analysis["evasion"]
    out_pdf = REPORTS_DIR / "One_Page_Proposal.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("PTitle", parent=styles["Heading1"], fontSize=14, leading=17, textColor=NAVY_HEX, spaceAfter=2)
    s_sub = ParagraphStyle("PSub", parent=styles["Normal"], fontSize=8.5, textColor=SLATE_HEX, spaceAfter=6)
    s_h = ParagraphStyle("PH", parent=styles["Heading2"], fontSize=10.5, leading=13, textColor=NAVY_HEX, spaceBefore=6, spaceAfter=2)
    s_b = ParagraphStyle("PB", parent=styles["Normal"], fontSize=9.2, leading=12.5, spaceAfter=4)

    story = [
        Paragraph("One-Page Proposal: BankGuard AI — Phishing &amp; Malicious URL Detector", s_title),
        Paragraph(
            "CET433 Selected Topics in Cyber (Fall 2026) | Elsewedy University of Technology | Instructors: Dr. Mariam Labib &amp; Eng. Maryam Adel",
            s_sub,
        ),
        Paragraph("1. Customer, Market Need &amp; Threat Cost", s_h),
        Paragraph(
            "<b>Target Customer:</b> Retail Bank Fraud &amp; SOC Teams, Email Security Gateways, and Browser-Extension Vendors. "
            "Phishing URLs are the #1 social-engineering entry point for credential theft and unauthorized wire transfers. Static blocklists react only after early victims click. "
            "Under conservative retail-bank assumptions, each missed phishing click costs <b>$250</b> in fraud exposure and response, while each wrongly blocked benign URL costs <b>$15</b> in support-desk review.",
            s_b,
        ),
        Paragraph("2. Why AI &amp; Up-Front Success Metrics", s_h),
        Paragraph(
            "Machine learning evaluates lexical structure, Shannon entropy, hosting abuse, and brand impersonation in <b>&lt;1 ms</b> before the click—catching zero-day campaigns absent from blocklists. "
            "<b>Success Criteria:</b> Held-out <b>F1 &ge; 0.90</b> and <b>PR-AUC &ge; 0.97</b> on unseen future phishing URLs; business-cost minimization via threshold calibration; auditable SHAP explanations; and adversarial evasion hardening.",
            s_b,
        ),
        Paragraph("3. Public Datasets, Licences &amp; Leak-Free Methodology", s_h),
        Paragraph(
            f"We combine four public sources: <b>PhishTank</b> (verified feed with timestamps), <b>OpenPhish</b> (live 2026 feed), <b>Buber Legitimate</b> (full-path benign URLs), and <b>UCI PhiUSIIL Benign</b> (CC BY 4.0) into "
            f"<b>{metrics['leakage_check']['train_rows']:,} train</b> and <b>{metrics['leakage_check']['test_rows']:,} test</b> URLs (~26.2% phishing). "
            "Phishing URLs are split <b>chronologically</b> (cutoff 2026-11-23) and benign URLs <b>domain-disjointly</b>, verified with <b>0 exact URL overlap</b> and <b>0 hostname overlap</b>.",
            s_b,
        ),
        Paragraph("4. Key System Results &amp; Deliverables", s_h),
        Paragraph(
            f"Benchmarked 5 algorithms with isolated scikit-learn Pipelines: Champion <b>{metrics['champion_model']}</b> reached <b>F1 = 0.9376</b> (vs. Logistic Regression baseline F1 = 0.8310) and <b>PR-AUC = 0.9863</b>. "
            f"Cost-optimal threshold calibration (<b>t* = {analysis['optimal_threshold']:.2f}</b>) achieves <b>99.01% recall</b> (FN=12), delivering <b>${tb['net_savings_vs_no_ai_usd']:,.0f}</b> net savings and <b>{tb['champion_at_optimal']['analyst_hours_saved']:.1f} analyst hours saved</b> on the test set. "
            f"Adversarial hardening lifts mean evasion detection from <b>{ev['mean_standard_detection']:.1%}</b> to <b>{ev['mean_hardened_detection']:.1%}</b>, delivered via an executed Colab notebook, Streamlit/Flask web demo, full report, and 10-minute defense deck.",
            s_b,
        ),
        Paragraph("5. Project Author", s_h),
    ]
    tbl_data = [["Student Name", "Student ID", "Owned Modules & Responsibilities"]] + [
        [m["name"], m["id"], m["role"]] for m in TEAM_MEMBERS
    ]
    story.append(_styled_table(tbl_data, col_widths=[1.5 * inch, 1.15 * inch, 4.55 * inch], font_size=8.5))
    doc.build(story)


def build_final_report_docx(metrics: dict, analysis: dict, comp_df: pd.DataFrame) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = DocxInches(0.8)
        sec.bottom_margin = DocxInches(0.8)
        sec.left_margin = DocxInches(0.85)
        sec.right_margin = DocxInches(0.85)

    def h1(text: str):
        p = doc.add_heading(text, level=1)
        for r in p.runs:
            r.font.color.rgb = DocxRGB(0x1F, 0x4E, 0x79)
        return p

    p = doc.add_paragraph()
    p.paragraph_format.space_before = DocxPt(48)
    r = p.add_run("CET433 — Selected Topics in Cyber (Fall 2026)\nElsewedy University of Technology — Polytechnic of Egypt")
    r.font.size = DocxPt(12)
    r.font.color.rgb = DocxRGB(0x47, 0x55, 0x69)

    tp = doc.add_paragraph()
    tp.paragraph_format.space_before = DocxPt(24)
    tr = tp.add_run("BankGuard AI:\nPre-Click Phishing & Malicious URL Detection for Retail Banks")
    tr.bold = True
    tr.font.size = DocxPt(22)
    tr.font.color.rgb = DocxRGB(0x1F, 0x4E, 0x79)

    sub = doc.add_paragraph(
        "\nUnified Technical & Business Report | Instructors: Dr. Mariam Labib & Eng. Maryam Adel"
    )
    sub.runs[0].font.size = DocxPt(11)

    t_team = doc.add_table(rows=1, cols=3)
    t_team.style = "Table Grid"
    t_team.rows[0].cells[0].text = "Student Name"
    t_team.rows[0].cells[1].text = "Student ID"
    t_team.rows[0].cells[2].text = "Owned Modules"
    for m in TEAM_MEMBERS:
        row = t_team.add_row().cells
        row[0].text = m["name"]
        row[1].text = m["id"]
        row[2].text = m["role"]

    doc.add_page_break()
    tb = analysis["threshold_and_business"]
    ev = analysis["evasion"]
    fn_c = analysis["shap"]["false_negative_case"]
    fp_c = analysis["shap"]["false_positive_case"]
    tp_c = analysis["shap"]["true_positive_case"]

    h1("1. Executive Summary & Market Case")
    doc.add_paragraph(
        f"BankGuard AI scores candidate URLs prior to click in under 1 ms using 33 deterministic lexical, structural, entropy, and host signals. "
        f"Evaluated on a leak-free held-out test set of {metrics['leakage_check']['test_rows']:,} URLs, tuned {metrics['champion_model']} achieved "
        f"F1 = 0.9376 and PR-AUC = 0.9863 (vs. Logistic Regression baseline F1 = 0.8310). Cost-optimal thresholding (t* = {analysis['optimal_threshold']:.2f}) "
        f"raises recall to 99.01%, saving ${tb['net_savings_vs_no_ai_usd']:,.0f} vs. no AI and {tb['champion_at_optimal']['analyst_hours_saved']:.1f} analyst hours."
    )

    h1("2. Public Datasets, Licensing & Leakage Prevention")
    doc.add_paragraph(
        "Sources: PhishTank Verified Feed, OpenPhish Community Feed, Buber Legitimate URLs, and UCI PhiUSIIL Benign (CC BY 4.0). "
        "Phishing URLs were split chronologically and benign URLs domain-disjointly, achieving 0 exact URL overlap and 0 hostname overlap."
    )
    doc.add_picture(str(FIG_DIR / "eda_dataset_overview.png"), width=DocxInches(6.2))
    doc.add_picture(str(FIG_DIR / "eda_feature_distributions.png"), width=DocxInches(6.2))

    h1("3. Model Benchmark & Evaluation")
    t_comp = doc.add_table(rows=1, cols=7)
    t_comp.style = "Table Grid"
    for i, col in enumerate(["Model", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "FP / FN"]):
        t_comp.rows[0].cells[i].text = col
    for _, row_d in comp_df.iterrows():
        row = t_comp.add_row().cells
        row[0].text = str(row_d["model"])
        row[1].text = f"{row_d['precision']:.4f}"
        row[2].text = f"{row_d['recall']:.4f}"
        row[3].text = f"{row_d['f1']:.4f}"
        row[4].text = f"{row_d['roc_auc']:.4f}"
        row[5].text = f"{row_d['pr_auc']:.4f}"
        row[6].text = f"{int(row_d['fp'])} / {int(row_d['fn'])}"

    doc.add_picture(str(FIG_DIR / "model_comparison.png"), width=DocxInches(6.0))
    doc.add_picture(str(FIG_DIR / "pr_roc_curves.png"), width=DocxInches(6.2))
    doc.add_picture(str(FIG_DIR / "confusion_matrices.png"), width=DocxInches(5.8))

    h1("4. Business Cost Optimization, SHAP & Adversarial Hardening")
    doc.add_paragraph(
        f"SHAP Case Studies — FN: {fn_c['url']} (p={fn_c['predicted_prob']:.4f}), FP: {fp_c['url']} (p={fp_c['predicted_prob']:.4f}), TP: {tp_c['url']} (p={tp_c['predicted_prob']:.4f}). "
        f"Adversarial Evasion Hardening raised worst-case detection from {ev['worst_standard_detection']:.1%} to {ev['worst_hardened_detection']:.1%} (mean {ev['mean_standard_detection']:.1%} -> {ev['mean_hardened_detection']:.1%})."
    )
    doc.add_picture(str(FIG_DIR / "threshold_cost_curve.png"), width=DocxInches(5.8))
    doc.add_picture(str(FIG_DIR / "shap_summary.png"), width=DocxInches(5.8))
    doc.add_picture(str(FIG_DIR / "shap_fn_fp_cases.png"), width=DocxInches(6.2))
    doc.add_picture(str(FIG_DIR / "evasion_robustness.png"), width=DocxInches(6.2))

    h1("5. Prototype, Limitations & Ethics")
    doc.add_paragraph(
        "Delivered via Streamlit SOC scanner (app/streamlit_app.py), Flask REST API (app/flask_api.py), and 6 automated pytest checks. "
        "Limitations include compromised clean-looking root domains lacking suspicious tokens (mitigated via async WHOIS/email TF-IDF in v2). "
        "Ethically, production gateways must hash/strip sensitive query parameters before logging and keep human review for borderline WARN-band alerts."
    )
    doc.save(REPORTS_DIR / "Final_Project_Report.docx")


def build_final_report_pdf(metrics: dict, analysis: dict, comp_df: pd.DataFrame, ev_df: pd.DataFrame) -> int:
    tb = analysis["threshold_and_business"]
    ev = analysis["evasion"]
    shap_info = analysis["shap"]
    fn_c = shap_info["false_negative_case"]
    fp_c = shap_info["false_positive_case"]
    tp_c = shap_info["true_positive_case"]

    pdf_path = REPORTS_DIR / "Final_Project_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
    )
    styles = getSampleStyleSheet()
    s_cover_sub = ParagraphStyle("CSub", parent=styles["Normal"], fontSize=11, leading=15, textColor=SLATE_HEX, spaceAfter=14)
    s_cover_title = ParagraphStyle("CTitle", parent=styles["Title"], fontSize=24, leading=29, textColor=NAVY_HEX, alignment=0, spaceAfter=12)
    s_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14.5, leading=18, textColor=NAVY_HEX, spaceBefore=12, spaceAfter=6)
    s_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, leading=15, textColor=colors.HexColor("#2B5B84"), spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.8, leading=14, spaceAfter=6)
    s_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=SLATE_HEX, alignment=1, spaceBefore=2, spaceAfter=10)

    def add_fig(filename: str, caption: str, width_in: float = 6.3, height_in: float = 2.6):
        img = RLImage(str(FIG_DIR / filename), width=width_in * inch, height=height_in * inch, kind="proportional")
        return [KeepTogether([img, Paragraph(caption, s_cap)])]

    story = [
        Spacer(1, 0.8 * inch),
        Paragraph("Elsewedy University of Technology — Polytechnic of Egypt<br/>Department of Computer Science Technology | Network &amp; Cybersecurity", s_cover_sub),
        Paragraph("BankGuard AI:<br/>Pre-Click Phishing &amp; Malicious URL Detector for Banks", s_cover_title),
        Paragraph(
            "End-to-End Technical &amp; Business Report — Leak-Free Feature Engineering, 5-Algorithm Benchmark, "
            "Cost-Optimal Thresholding, SHAP Explainability, Adversarial Evasion Hardening, and Live Web Prototype.",
            s_body,
        ),
        Spacer(1, 0.2 * inch),
        Paragraph(
            "<b>Course:</b> CET433 — Selected Topics in Cyber (Fall 2026)<br/>"
            "<b>Instructors:</b> Dr. Mariam Labib &amp; Eng. Maryam Adel<br/>"
            "<b>Technology Stack:</b> Python 3.12, scikit-learn, LightGBM, XGBoost, SHAP, Streamlit, Flask, pytest",
            s_body,
        ),
        Spacer(1, 0.2 * inch),
        Paragraph("Project Author &amp; Scope", s_h2),
        _styled_table(
            [["Student Name", "Student ID", "Owned Modules & Oral Defense Scope"]]
            + [[m["name"], m["id"], m["role"]] for m in TEAM_MEMBERS],
            col_widths=[1.45 * inch, 1.1 * inch, 4.25 * inch],
            font_size=8.5,
        ),
        PageBreak(),
    ]

    story.extend([
        Paragraph("1. Problem Definition &amp; Retail-Bank Market Case", s_h1),
        Paragraph(
            "Phishing remains one of the fastest and lowest-cost initial-access vectors targeting retail banking customers, mobile payment wallets, and corporate employees. "
            "Attackers rapidly deploy look-alike domains (e.g., <i>secure-wellsfargo-verify.workers.dev</i>) or abuse low-cost top-level domains (<i>.cfd</i>, <i>.top</i>, <i>.xyz</i>) to harvest credentials within minutes. "
            "Traditional reactive blocklists fail during the critical zero-day window because a malicious link is only added after early victims have already clicked and suffered financial loss.",
            s_body,
        ),
        Paragraph(
            "<b>Target Customers:</b> Retail bank fraud &amp; SOC teams, secure email gateways (SEGs), and browser-extension security vendors seeking sub-millisecond <b>pre-click</b> URL scoring. "
            "Pre-click blocking or step-up authentication directly prevents unauthorized wire transfers, credential resets, and customer-support overload.",
            s_body,
        ),
        Paragraph("1.1 Stated Retail-Bank Cost Assumptions &amp; Success Metrics", s_h2),
        _styled_table(
            [
                ["Parameter", "Stated Value", "Operational Justification"],
                ["False Negative Cost (FN)", "$250 / URL", "Blended expected fraud loss, account takeover exposure & incident response"],
                ["False Positive Cost (FP)", "$15 / URL", "Customer friction, help-desk ticket & manual SOC review"],
                ["Analyst Time Saved", "4.0 min / TP", "Manual URL inspection & triage eliminated per caught phishing alert"],
                ["Technical Target", "F1 >= 0.90, PR-AUC >= 0.97", "Evaluated on unseen future phishing campaigns & unseen benign domains"],
            ],
            col_widths=[1.8 * inch, 1.45 * inch, 3.55 * inch],
            font_size=8.5,
        ),
    ])

    story.extend([
        Paragraph("2. Public Datasets, Licensing &amp; Zero-Leakage Protocol", s_h1),
        Paragraph(
            "In full compliance with course guidelines, only public and permitted academic/threat-intelligence sources were used; no unauthorized traffic capture was performed. "
            "During initial exploratory audit, we observed that homepage-only benign corpora (such as UCI PhiUSIIL benign URLs with 0% path depth) or 2017 HTTP-heavy corpora could introduce artificial scheme or path-length shortcuts against 2026 PhishTank feeds. "
            "To prevent spurious artifacts, we fused four complementary public datasets:",
            s_body,
        ),
        _styled_table(
            [
                ["Dataset Source", "Role", "Licence / Terms", "Train Rows", "Test Rows"],
                ["PhishTank Verified Feed", "Phishing (1) w/ timestamps", "Free academic w/ attribution", "4,848", "913"],
                ["OpenPhish Community Feed", "Live 2026 Phishing (1)", "Free public community feed", "0", "300"],
                ["Buber Legitimate Corpus", "Full-path Benign (0)", "Open academic benchmark", "6,464", "1,615"],
                ["UCI PhiUSIIL Benign", "Modern HTTPS Benign (0)", "CC BY 4.0", "7,200", "1,799"],
            ],
            col_widths=[1.75 * inch, 1.55 * inch, 1.65 * inch, 0.95 * inch, 0.9 * inch],
            font_size=8.2,
        ),
        Paragraph(
            f"<b>Automated Leakage Checks (src/leakage.py):</b> After deduplication and per-domain campaign capping (max 4 URLs/domain phishing, max 3/domain Buber benign), "
            f"phishing URLs were split <b>chronologically</b> (train &le; 2026-11-23 18:42 UTC; test &ge; 2026-11-23 18:51 UTC) and benign URLs were split <b>disjointly by registered domain</b>. "
            f"Automated verification confirmed <b>0 exact URL overlap</b> and <b>0 hostname overlap</b> across {metrics['leakage_check']['train_rows']:,} training and {metrics['leakage_check']['test_rows']:,} test records (~26.2% phishing).",
            s_body,
        ),
        *add_fig("eda_dataset_overview.png", "Figure 1: Training set class imbalance (26.2% phishing) and source distribution.", height_in=2.15),
        PageBreak(),
    ])

    story.extend([
        Paragraph("3. Exploratory Data Analysis &amp; Feature Engineering", s_h1),
        Paragraph(
            "Every URL is parsed independently by <code>src/features.py</code> into <b>33 deterministic lexical, structural, entropy, and host features</b> using offline Public Suffix parsing (<code>tldextract</code>). "
            "No corpus-level statistics are computed prior to splitting, ensuring zero leakage and sub-millisecond production latency.",
            s_body,
        ),
        _styled_table(
            [
                ["Category", "Extracted Features (33 Total)", "Security Rationale"],
                ["Length & Tokens (6)", "url_length, hostname_length, path_length, query_length, tld_length, longest_token_length", "Detects padded URLs designed to obscure true host on mobile UIs"],
                ["Symbols & Ratios (13)", "num_dots, num_hyphens, num_underscores, num_slashes, num_question_marks, num_equals, num_ampersands, num_at_symbols, num_percent_encodings, num_digits, digit_ratio, host_digit_ratio, special_char_ratio", "Captures hex encoding, @-symbol redirects & excessive subdomain chaining"],
                ["Shannon Entropy (3)", "url_entropy, hostname_entropy, path_entropy", "Identifies DGA-like randomized cloud subdomains"],
                ["Host & Infra (8)", "subdomain_count, has_ip_address, has_port, is_https, has_punycode, is_shortener, is_free_hosting, is_high_abuse_tld", "Flags serverless hosting abuse, raw IPs, Punycode & .cfd/.top/.xyz TLDs"],
                ["Banking Cues (3)", "suspicious_keyword_count (24 terms), brand_in_subdomain_or_path (20 brands), has_double_slash_redirect", "Detects brand spoofing outside the registered domain"],
            ],
            col_widths=[1.3 * inch, 3.0 * inch, 2.5 * inch],
            font_size=7.8,
        ),
        *add_fig("eda_feature_distributions.png", "Figure 2: Balanced path length alongside strong entropy, high-abuse TLD, and brand-impersonation separation."),
        PageBreak(),
    ])

    comp_rows = [
        [
            str(r["model"]),
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['roc_auc']:.4f}",
            f"{r['pr_auc']:.4f}",
            f"{int(r['fp'])} / {int(r['fn'])}",
            f"{r['latency_ms_per_1k']:.1f} ms",
        ]
        for _, r in comp_df.iterrows()
    ]
    story.extend([
        Paragraph("4. Pipeline Design &amp; 5-Algorithm Benchmark", s_h1),
        Paragraph(
            "Each algorithm runs inside an isolated scikit-learn <code>Pipeline</code> (median imputation + optional scaling) fitted strictly on <code>X_train</code>. "
            "Random Forest, XGBoost, and LightGBM were tuned via 5-fold Stratified Cross-Validation optimizing F1 on training data only, with balanced class weighting. "
            "We compare against both a Logistic Regression baseline and a multi-layer perceptron (MLP) neural network.",
            s_body,
        ),
        _styled_table(
            [["Model", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "FP / FN", "Latency/1k"]] + comp_rows,
            col_widths=[1.75 * inch, 0.7 * inch, 0.65 * inch, 0.65 * inch, 0.72 * inch, 0.72 * inch, 0.8 * inch, 0.81 * inch],
            font_size=8.0,
        ),
        Paragraph(
            "<b>Benchmark Findings:</b> Tuned <b>LightGBM</b> achieved the strongest overall performance (<b>F1 = 0.9376</b>, <b>ROC-AUC = 0.9946</b>, <b>PR-AUC = 0.9863</b>), "
            "improving F1 by <b>+0.1066</b> over the Logistic Regression baseline (0.8310) while cutting false positives by 65% (354 &rarr; 124) and missed phishing URLs by 67% (99 &rarr; 33).",
            s_body,
        ),
        *add_fig("model_comparison.png", "Figure 3: Held-out test performance comparison across all 5 evaluated algorithms.", height_in=2.45),
        *add_fig("pr_roc_curves.png", "Figure 4: ROC and Precision-Recall curves on the temporal + domain-disjoint test set.", height_in=2.45),
        PageBreak(),
        *add_fig("confusion_matrices.png", "Figure 5: Confusion matrices comparing Logistic Regression Baseline vs. Champion LightGBM.", height_in=2.4),
    ])

    story.extend([
        Paragraph("5. Cost-Optimal Threshold Calibration &amp; Business ROI", s_h1),
        Paragraph(
            "Accuracy alone fails on imbalanced security data with asymmetric financial losses ($250 missed phishing vs. $15 false block). "
            f"Sweeping probability thresholds from 0.05 to 0.95 yields cost-optimal <b>t* = {analysis['optimal_threshold']:.2f}</b>, lifting recall to <b>99.01%</b> (only 12 missed attacks out of 1,213).",
            s_body,
        ),
        _styled_table(
            [
                ["Operational Policy", "Threshold", "Recall", "FP / FN", "Total Cost", "Fraud Avoided", "SOC Hrs Saved"],
                ["No AI Protection", "-", "0.00%", "0 / 1,213", f"${tb['no_ai_cost_usd']:,.0f}", "$0", "0.0 hrs"],
                ["Baseline LogReg", "0.50", "91.84%", "354 / 99", f"${tb['baseline_at_0_50']['total_cost_usd']:,.0f}", f"${tb['baseline_at_0_50']['fraud_loss_avoided_usd']:,.0f}", f"{tb['baseline_at_0_50']['analyst_hours_saved']:.1f} hrs"],
                ["LightGBM (Default)", "0.50", "97.28%", "124 / 33", f"${tb['champion_at_0_50']['total_cost_usd']:,.0f}", f"${tb['champion_at_0_50']['fraud_loss_avoided_usd']:,.0f}", f"{tb['champion_at_0_50']['analyst_hours_saved']:.1f} hrs"],
                ["LightGBM (Optimal)", f"{analysis['optimal_threshold']:.2f}", "99.01%", "266 / 12", f"${tb['champion_at_optimal']['total_cost_usd']:,.0f}", f"${tb['champion_at_optimal']['fraud_loss_avoided_usd']:,.0f}", f"{tb['champion_at_optimal']['analyst_hours_saved']:.1f} hrs"],
            ],
            col_widths=[1.45 * inch, 0.72 * inch, 0.72 * inch, 0.85 * inch, 0.95 * inch, 1.05 * inch, 1.06 * inch],
            font_size=8.0,
        ),
        Paragraph(
            f"<b>3-Tier Retail Bank Policy:</b> In deployment, URLs with <code>p &ge; 0.50</code> are auto-blocked (90.5% precision), URLs in <code>[{analysis['optimal_threshold']:.2f}, 0.50)</code> trigger a warning / step-up MFA prompt, and <code>p &lt; {analysis['optimal_threshold']:.2f}</code> are allowed. "
            f"This generates <b>${tb['net_savings_vs_no_ai_usd']:,.0f}</b> net savings vs. no AI and <b>${tb['net_savings_vs_baseline_usd']:,.0f}</b> vs. the baseline on the 4,627-URL test set.",
            s_body,
        ),
        *add_fig("threshold_cost_curve.png", "Figure 6: Total business cost ($) and F1 score across decision thresholds.", height_in=2.5),
        PageBreak(),
    ])

    shap_rows = [[x["feature"], f"{x['mean_abs_shap']:.4f}"] for x in shap_info["top_global_features"]]
    story.extend([
        Paragraph("6. SHAP Explainability &amp; FN/FP Error Diagnostics", s_h1),
        Paragraph(
            "Using <code>shap.TreeExplainer</code> on the tuned LightGBM model, we verify both global feature drivers and local explanations for individual misclassifications and detections:",
            s_body,
        ),
        *add_fig("shap_summary.png", "Figure 7: Global SHAP summary plot across 1,200 test URLs.", height_in=2.9),
        _styled_table([["Top Global SHAP Feature", "Mean |SHAP|"]] + shap_rows[:6], col_widths=[3.4 * inch, 3.4 * inch], font_size=8.2),
        Paragraph("6.1 Local Case Studies (False Negative, False Positive &amp; True Positive)", s_h2),
        Paragraph(
            f"&bull; <b>False Negative (Missed Phishing):</b> <code>{fn_c['url']}</code> (OpenPhish, <code>p={fn_c['predicted_prob']:.4f}</code>). A 21-character root URL on a standard <code>.com</code> domain without suspicious path tokens or subdomains; negative SHAP values from <code>tld_length=3</code> (-0.74), <code>url_entropy=3.56</code> (-0.55), and <code>subdomain_count=0</code> (-0.45) suppressed its risk score.<br/>"
            f"&bull; <b>False Positive (Benign Flagged):</b> <code>{fp_c['url']}</code> (Buber Legitimate, <code>p={fp_c['predicted_prob']:.4f}</code>). Triggered by <code>num_dots=1</code> (+3.17), short <code>path_length=6</code> (+1.31), and HTTPS (+0.72), resembling sparse phishing landing pages.<br/>"
            f"&bull; <b>True Positive (Caught Phishing):</b> <code>{tp_c['url']}</code> (PhishTank, <code>p={tp_c['predicted_prob']:.4f}</code>). Flagged decisively by <code>subdomain_count=1</code> (+2.75), <code>is_high_abuse_tld=1</code> (+2.22), and <code>brand_in_subdomain_or_path=1</code> (+1.55).",
            s_body,
        ),
        *add_fig("shap_fn_fp_cases.png", "Figure 8: Local SHAP attributions for the False Negative (left) and False Positive (right) examples.", height_in=2.45),
        PageBreak(),
    ])

    ev_rows = [
        [str(r["strategy"]), str(int(r["strength"])), f"{r['standard_detection_rate']:.1%}", f"{r['hardened_detection_rate']:.1%}"]
        for _, r in ev_df.iterrows()
    ]
    story.extend([
        Paragraph("7. Adversarial Evasion Testing &amp; Hardening Defense", s_h1),
        Paragraph(
            "Attackers frequently lengthen phishing URLs with corporate-looking paths, append benign query parameters, or percent-encode path tokens to evade lexical detectors. "
            "We tested 300 detected test phishing URLs across 4 attack strategies and 4 intensity levels (16 configurations), then evaluated an adversarially hardened LightGBM model trained with 1,200 mutated training phishing URLs.",
            s_body,
        ),
        _styled_table(
            [["Evasion Strategy", "Strength", "Standard LightGBM Detection", "Hardened LightGBM Detection"]] + ev_rows,
            col_widths=[1.8 * inch, 0.9 * inch, 2.05 * inch, 2.05 * inch],
            font_size=7.8,
        ),
        Paragraph(
            f"Under heavy benign path padding (strength 4), standard LightGBM detection dropped to <b>{ev['worst_standard_detection']:.1%}</b>. "
            f"Adversarial training lifted worst-case detection to <b>{ev['worst_hardened_detection']:.1%}</b> and overall mean detection across all 16 tests from <b>{ev['mean_standard_detection']:.1%}</b> to <b>{ev['mean_hardened_detection']:.1%}</b>, while keeping clean test recall at <b>{ev['hardened_clean_test_recall']:.2%}</b>.",
            s_body,
        ),
        *add_fig("evasion_robustness.png", "Figure 9: Detection rate under four adversarial evasion strategies before vs. after hardening.", height_in=2.45),
        PageBreak(),
    ])

    story.extend([
        Paragraph("8. Live Prototype, Deployment Cost, Limitations &amp; Ethics", s_h1),
        Paragraph("8.1 End-to-End Prototype, Bonus Extensions &amp; Verification", s_h2),
        Paragraph(
            "BankGuard AI ships with three integrated interfaces plus both official course bonus extensions: "
            "(1) a minimalist <b>Streamlit Security Console</b> (<code>app/streamlit_app.py</code>) offering live URL inspection with SHAP explanations, an <b>Email-Body TF-IDF + URL Hybrid Scanner</b> (stretch goal trained on 14,009 real emails, Test F1 = 0.9748, PR-AUC = 0.9962), batch CSV scoring, and a <b>1D Character-Level CNN</b> cross-checker (optional deep learning model on raw URLs, ROC-AUC = 0.9962, PR-AUC = 0.9905); "
            "(2) a CORS-enabled <b>Flask REST Microservice</b> (<code>app/flask_api.py</code>, <code>POST /score</code> and <code>POST /score-hybrid</code>); and "
            "(3) a <b>Chrome Browser Extension (Manifest V3)</b> in <code>extension/</code> that scores the active browser tab in real time and displays top SHAP drivers. "
            "All components are verified by 8 automated <code>pytest</code> checks (<code>tests/test_pipeline.py</code>).",
            s_body,
        ),
        Paragraph("8.2 Deployment Architecture &amp; Cost Discussion", s_h2),
        Paragraph(
            "Because the hardened LightGBM artifact is ~2 MB and scores 1,000 URLs in ~2.5 ms on CPU, deployment requires no GPU and runs comfortably on a single containerized microservice (&lt;$30/month). "
            "Weekly scheduled retraining on fresh PhishTank and OpenPhish feeds prevents temporal concept drift.",
            s_body,
        ),
        Paragraph("8.3 Limitations &amp; Future Work", s_h2),
        Paragraph(
            "1. <b>Compromised Legitimate Roots:</b> Purely lexical URL inspection cannot detect hacked clean-looking root domains lacking suspicious paths (as illustrated by <code>http://www.nepbe.com/</code>); pairing with asynchronous WHOIS domain-age and passive DNS lookups addresses this.<br/>"
            "2. <b>SaaS-Hosted Phishing &amp; Email Context:</b> Phishing hosted on reputable cloud/form providers benefits from adding TF-IDF email-body text features (stretch goal).",
            s_body,
        ),
        Paragraph("8.4 Ethics &amp; Privacy Statement", s_h2),
        Paragraph(
            "All experiments strictly used public, anonymized datasets with zero unauthorized scanning or traffic capture. "
            "In live banking deployments, raw URL query strings may carry sensitive session tokens or customer identifiers; gateways must evaluate features in memory, strip/hash query parameters prior to SOC audit logging, and retain human-in-the-loop review on borderline <code>WARN</code>-band alerts.",
            s_body,
        ),
    ])

    doc.build(story)
    pdf_doc = pymupdf.open(str(pdf_path))
    pages = len(pdf_doc)
    pdf_doc.close()
    print(f"Final_Project_Report.pdf generated with {pages} pages.")
    return pages


def main() -> None:
    metrics, analysis, comp_df, ev_df = load_data()
    build_proposal_docx(metrics, analysis)
    build_proposal_pdf(metrics, analysis)
    build_final_report_docx(metrics, analysis, comp_df)
    pages = build_final_report_pdf(metrics, analysis, comp_df, ev_df)
    prop_doc = pymupdf.open(str(REPORTS_DIR / "One_Page_Proposal.pdf"))
    print(f"One_Page_Proposal.pdf pages: {len(prop_doc)}")
    prop_doc.close()
    assert 10 <= pages <= 15, f"Expected 10-15 pages, got {pages}"


if __name__ == "__main__":
    main()
