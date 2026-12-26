"""Build and execute the unified Colab-ready Jupyter Notebook for CET433 Project 1."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "AI_Phishing_URL_Detector_Colab.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def build_notebook() -> None:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        md(
            """
# BankGuard AI: Phishing and Malicious URL Detector for Banks
**Course:** CET433 — Selected Topics in Cyber (Fall 2026) | Elsewedy University of Technology  
**Instructors:** Dr. Mariam Labib & Eng. Maryam Adel  

### Author
| Student Name | Student ID | Scope |
|---|---|---|
| Ahmed Mohamed Ibrahim | `230104036` | Sole author — end-to-end pipeline, feature engineering, model tuning, Char-CNN, Email TF-IDF hybrid, SHAP, adversarial hardening, and Web/Chrome demo |

---
### Problem Statement & Market Case
Phishing is one of the primary initial-access and fraud vectors targeting **retail banks, payment apps, and email security gateways**. Static blocklists only react *after* a customer has already been tricked into clicking a malicious link. Pre-click AI URL scoring blocks or quarantines suspicious links in **< 1 ms** before the click, reducing customer fraud losses, account takeovers, and support-desk ticket volume.
"""
        )
    )

    cells.append(
        code(
            """# Google Colab Setup (uncomment if running in a fresh Colab runtime)
# !git clone <YOUR_GITHUB_REPO_URL>
# %cd AI_Phishing
# !pip install -q xgboost lightgbm shap tldextract streamlit

import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from src.features import FEATURE_NAMES, extract_features_df, extract_url_features
from src.leakage import run_leakage_checks

SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")
print(f"Project root: {ROOT.name}")
print(f"Feature count: {len(FEATURE_NAMES)}")
"""
        )
    )

    cells.append(
        md(
            """
## 1. Real Public Datasets, Licensing & Leak-Free Split
We combine four verified, publicly permitted URL sources:
1. **PhishTank Verified Online Feed** (`phishtank_verified.csv`, research/non-commercial with attribution) — provides verified phishing URLs with `submission_time` timestamps.
2. **OpenPhish Community Feed** (`openphish_feed.txt`, free community research feed) — provides live 2026 phishing URLs.
3. **Buber Legitimate URL Corpus** (`buber_legitimate_36400.json`, academic benchmark) — real full-path benign URLs with realistic paths and query strings.
4. **UCI PhiUSIIL Phishing URL Dataset** (UCI ID 967, CC BY 4.0) — modern HTTPS benign domains.

**Leak-Free Splitting Protocol:**
- Deduplicated exact URLs and hostnames; capped per registered domain to prevent single-campaign memorization.
- **Phishing URLs (`label=1`)** are split **chronologically** by `submission_time` (oldest 80% Train -> newest 20% Test).
- **Benign URLs (`label=0`)** are split **disjointly by registered domain** (`80%` Train / `20%` Test).
"""
        )
    )

    cells.append(
        code(
            """train_df = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")

leakage_report = run_leakage_checks(train_df, test_df)
print("Leakage Check Report:")
print(json.dumps(leakage_report, indent=2))
print("\\nTrain label distribution:\\n", train_df["label"].value_counts(normalize=True).round(4))
print("\\nTest label distribution:\\n", test_df["label"].value_counts(normalize=True).round(4))
"""
        )
    )

    cells.append(
        md(
            """
## 2. Exploratory Data Analysis & Deterministic URL Feature Extraction
Each URL is converted independently into **33 deterministic lexical, structural, and host features** (length metrics, special characters, Shannon entropy, subdomain depth, IP/punycode/shortener/free-hosting indicators, high-abuse TLDs, suspicious keywords, and brand-impersonation signals). Zero corpus-level statistics are computed before splitting.
"""
        )
    )

    cells.append(
        code(
            """X_train = extract_features_df(train_df["url"])
y_train = train_df["label"].to_numpy(dtype=int)
X_test = extract_features_df(test_df["url"])
y_test = test_df["label"].to_numpy(dtype=int)

summary_cols = [
    "url_length", "hostname_length", "path_length", "url_entropy",
    "hostname_entropy", "is_https", "is_high_abuse_tld",
    "suspicious_keyword_count", "brand_in_subdomain_or_path",
]
eda_table = X_train.assign(label=y_train).groupby("label")[summary_cols].mean().round(3).T
eda_table.columns = ["Benign (0)", "Phishing (1)"]
display(eda_table)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
train_df["source"].value_counts().plot(kind="barh", ax=axes[0], color="#4c72b0")
axes[0].set_title("Training URLs by Source")
sns.boxplot(x=np.where(y_train == 1, "Phishing", "Benign"), y=X_train["hostname_entropy"], ax=axes[1], showfliers=False)
axes[1].set_title("Hostname Shannon Entropy by Class")
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        md(
            """
## 3. Baseline vs. 5-Fold Cross-Validated Ensemble & Neural Models
Each model uses an isolated scikit-learn `Pipeline` fitted strictly on `X_train`. Because phishing detection is imbalanced (~26% positive) and missing an attack is far costlier than an extra analyst review, we evaluate **Precision, Recall, F1, ROC-AUC, and PR-AUC** rather than accuracy alone.
"""
        )
    )

    cells.append(
        code(
            """comp_df = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
display(comp_df[["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "fp", "fn", "latency_ms_per_1k"]].round(4))

all_models = joblib.load(ROOT / "models" / "all_models.joblib")
with open(ROOT / "reports" / "metrics_summary.json", encoding="utf-8") as f:
    metrics_summary = json.load(f)

champion_name = metrics_summary["champion_model"]
champion_pipe = all_models[champion_name]
baseline_pipe = all_models["LogisticRegression (Baseline)"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, m_name in zip(axes, ["LogisticRegression (Baseline)", champion_name]):
    preds = (all_models[m_name].predict_proba(X_test)[:, 1] >= 0.50).astype(int)
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Benign", "Phishing"], yticklabels=["Benign", "Phishing"], ax=ax)
    ax.set_title(m_name)
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        md(
            """
## 4. Business Cost-Optimal Threshold & ROI Analysis
**Stated Retail-Bank Assumptions:**
- Missed phishing attack (**False Negative**): **\\$250** expected fraud + incident response loss.
- Wrongly flagged benign URL (**False Positive**): **\\$15** customer friction / support-desk review cost.
- Automated phishing block/triage saves **4 minutes** of manual SOC analyst time per caught phishing URL.
"""
        )
    )

    cells.append(
        code(
            """with open(ROOT / "reports" / "analysis_summary.json", encoding="utf-8") as f:
    analysis = json.load(f)

tb = analysis["threshold_and_business"]
biz_df = pd.DataFrame([
    {"Setting": "No AI Protection", "Threshold": "-", "FP": 0, "FN": int((y_test == 1).sum()),
     "Recall": 0.0, "Total Cost ($)": tb["no_ai_cost_usd"], "Analyst Hours Saved": 0.0},
    {"Setting": "Baseline LogReg", **tb["baseline_at_0_50"]},
    {"Setting": "Champion LightGBM (Default)", **tb["champion_at_0_50"]},
    {"Setting": "Champion LightGBM (Cost-Optimal)", **tb["champion_at_optimal"]},
])
cols_show = ["Setting", "threshold", "precision", "recall", "f1", "fp", "fn", "total_cost_usd", "analyst_hours_saved"]
biz_clean = pd.DataFrame([
    {"Setting": "Baseline LogReg (0.50)", **{k: tb["baseline_at_0_50"][k] for k in ["threshold","precision","recall","f1","fp","fn","total_cost_usd","analyst_hours_saved"]}},
    {"Setting": "Champion LightGBM (0.50)", **{k: tb["champion_at_0_50"][k] for k in ["threshold","precision","recall","f1","fp","fn","total_cost_usd","analyst_hours_saved"]}},
    {"Setting": f"Champion LightGBM (t*={analysis['optimal_threshold']:.2f})", **{k: tb["champion_at_optimal"][k] for k in ["threshold","precision","recall","f1","fp","fn","total_cost_usd","analyst_hours_saved"]}},
])
display(biz_clean.round(4))
print(f"Net Savings vs No-AI (on 4,627 test URLs): ${tb['net_savings_vs_no_ai_usd']:,.0f}")
print(f"Net Savings vs Baseline LogReg: ${tb['net_savings_vs_baseline_usd']:,.0f}")
"""
        )
    )

    cells.append(
        md(
            """
## 5. SHAP Explainability: Global Drivers & Missed Phishing (FN) / False Alarm (FP) Cases
"""
        )
    )

    cells.append(
        code(
            """shap_info = analysis["shap"]
display(pd.DataFrame(shap_info["top_global_features"]).round(4))

for key in ["false_negative_case", "false_positive_case", "true_positive_case"]:
    case = shap_info[key]
    print(f"\\n--- {case['case_type']} ---")
    print(f"URL: {case['url']} (source={case['source']}, p={case['predicted_prob']:.4f})")
    display(pd.DataFrame(case["top_shap_contributors"]).round(4))
"""
        )
    )

    cells.append(
        md(
            """
## 6. Adversarial Evasion Test (URL Lengthening & Obfuscation) + Hardening Defense
We evaluate how the standard champion model behaves when an attacker mutates 300 detected phishing URLs via **benign path padding**, **query dilution**, **percent/hex encoding**, and **combined evasion**, then verify recovery using an **adversarially hardened LightGBM pipeline**.
"""
        )
    )

    cells.append(
        code(
            """ev_df = pd.read_csv(ROOT / "reports" / "evasion_results.csv")
display(ev_df.round(4))

ev_summary = analysis["evasion"]
print(f"Standard LightGBM mean detection under evasion: {ev_summary['mean_standard_detection']:.2%} (worst: {ev_summary['worst_standard_detection']:.2%})")
print(f"Hardened LightGBM mean detection under evasion: {ev_summary['mean_hardened_detection']:.2%} (worst: {ev_summary['worst_hardened_detection']:.2%})")
print(f"Hardened LightGBM clean test recall: {ev_summary['hardened_clean_test_recall']:.2%}")
"""
        )
    )

    cells.append(
        md(
            """
## 7. End-to-End Live Inference on Unseen URLs
Using the saved hardened pipeline and the 3-tier bank policy (`ALLOW < t*`, `WARN [t*, 0.50)`, `BLOCK >= 0.50`):
"""
        )
    )

    cells.append(
        code(
            """hardened_pipe = joblib.load(ROOT / "models" / "hardened_pipeline.joblib")
opt_t = analysis["optimal_threshold"]

sample_urls = [
    "https://www.chase.com/personal/checking/online-banking",
    "http://allegro.mynavy.cfd/vpcmr8m3vnd",
    "https://secure-wellsfargo-verify.workers.dev/auth/login?session=8821",
    "http://paypal-security-update.top/%6c%6f%67%69%6e/about-us/news/2026/overview.html",
]
feats = extract_features_df(sample_urls)
probs = hardened_pipe.predict_proba(feats)[:, 1]
out = pd.DataFrame({
    "url": sample_urls,
    "phishing_prob": np.round(probs, 4),
    "bank_action": np.where(probs >= 0.50, "BLOCK", np.where(probs >= opt_t, "WARN", "ALLOW")),
})
display(out)
"""
        )
    )

    cells.append(
        md(
            """
## 8. Bonus Extensions: Optional 1D Char-CNN & Stretch Goal Email-Body TF-IDF Hybrid
- **Optional Deep Learning (`src/train_char_cnn.py`):** PyTorch 1D Character-Level CNN trained on raw URLs achieves **ROC-AUC = 0.9962** and **PR-AUC = 0.9905** (vs. LightGBM 10x faster CPU latency + exact SHAP).
- **Stretch Goal (`src/train_email_tfidf.py`):** Leak-free TF-IDF email-body phishing detector trained on 14,009 real emails achieves **F1 = 0.9748** and **PR-AUC = 0.9962**, fused with URL risk in `src/hybrid_scorer.py`.
"""
        )
    )

    cells.append(
        code(
            """from src.hybrid_scorer import combine_url_and_email, explain_email_text

with open(ROOT / "reports" / "email_tfidf_metrics.json", encoding="utf-8") as f:
    em = json.load(f)
print(f"Email TF-IDF Test Metrics: F1={em['f1']:.4f} | Precision={em['precision']:.4f} | Recall={em['recall']:.4f} | PR-AUC={em['pr_auc']:.4f}")

email_pipe = joblib.load(ROOT / "models" / "email_tfidf_pipeline.joblib")
sample_email = "URGENT: Your bank account has been suspended due to unusual wire activity. Verify your credentials immediately."
p_email, top_terms = explain_email_text(email_pipe, sample_email, top_k=5)
p_url_ex = float(hardened_pipe.predict_proba(extract_features_df(["https://secure-wellsfargo-verify.workers.dev/auth/login"]))[0, 1])
print("Hybrid Email + URL Verdict:", combine_url_and_email(p_url_ex, p_email, opt_t=opt_t))
print("Top Email TF-IDF Cues:", top_terms)
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook: {NB_PATH}")

    print("Executing notebook end-to-end with nbclient...")
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(NB_PATH.parent)}})
    client.execute()
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Notebook executed and outputs saved successfully!")


if __name__ == "__main__":
    build_notebook()
