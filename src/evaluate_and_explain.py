"""Run EDA plots, business cost-threshold optimization, SHAP explanations, and evasion tests."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.features import FEATURE_NAMES, extract_features_df

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Stated Retail-Bank Business Cost Assumptions (per 1,000 URLs / per incident)
COST_FN = 250.0  # Expected bank fraud + incident-response cost per missed phishing URL ($)
COST_FP = 15.0   # Support-desk / SOC analyst review + customer friction cost per false block ($)
ANALYST_MINUTES_PER_URL = 4.0  # Manual triage minutes saved per auto-triaged phishing alert

sns.set_theme(style="whitegrid", context="notebook")


def generate_eda_plots(train_df: pd.DataFrame, X_train: pd.DataFrame) -> dict:
    """Create EDA charts for dataset balance, sources, and key feature distributions."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = train_df["label"].value_counts().sort_index()
    axes[0].bar(["Benign (0)", "Phishing (1)"], [counts[0], counts[1]], color=["#2b7bba", "#d9534f"])
    axes[0].set_title("Training Set Class Distribution (Imbalanced)")
    axes[0].set_ylabel("URL Count")
    for i, v in enumerate([counts[0], counts[1]]):
        axes[0].text(i, v + 250, f"{v:,} ({v/len(train_df):.1%})", ha="center", fontweight="bold")

    src_counts = train_df["source"].value_counts()
    axes[1].barh(src_counts.index, src_counts.values, color="#4c72b0")
    axes[1].set_title("Training URLs by Public Source")
    axes[1].set_xlabel("URL Count")
    for i, v in enumerate(src_counts.values):
        axes[1].text(v + 150, i, f"{v:,}", va="center")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_dataset_overview.png", dpi=180)
    plt.close()

    df_plot = X_train.copy()
    df_plot["Class"] = np.where(train_df["label"].values == 1, "Phishing", "Benign")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.boxplot(data=df_plot, x="Class", y="url_length", hue="Class", legend=False,
                palette={"Benign": "#2b7bba", "Phishing": "#d9534f"}, ax=axes[0], showfliers=False)
    axes[0].set_title("URL Length Distribution (Outliers Hidden)")

    sns.boxplot(data=df_plot, x="Class", y="hostname_entropy", hue="Class", legend=False,
                palette={"Benign": "#2b7bba", "Phishing": "#d9534f"}, ax=axes[1], showfliers=False)
    axes[1].set_title("Hostname Shannon Entropy")

    rates = df_plot.groupby("Class")[["is_high_abuse_tld", "brand_in_subdomain_or_path", "suspicious_keyword_count"]].mean()
    rates.T.plot(kind="bar", ax=axes[2], color=["#2b7bba", "#d9534f"])
    axes[2].set_title("Mean Phishing Signal Rates by Class")
    axes[2].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_feature_distributions.png", dpi=180)
    plt.close()

    return {
        "train_benign": int(counts[0]),
        "train_phishing": int(counts[1]),
        "sources": {k: int(v) for k, v in train_df["source"].value_counts().items()},
    }


def generate_model_plots(
    models: dict[str, Pipeline],
    comp_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    champion_name: str,
) -> None:
    """Plot model comparison bar chart, ROC/PR curves, and confusion matrices."""
    fig, ax = plt.subplots(figsize=(11, 5))
    m_melt = comp_df.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1", "pr_auc"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=m_melt, x="model", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_ylim(0.65, 1.02)
    ax.set_title("Test Set Performance Comparison Across 5 Algorithms")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, pipe in models.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_val:.3f})", linewidth=2)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{name} (AP={pr_val:.3f})", linewidth=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curves (Held-Out Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curves (Imbalanced Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pr_roc_curves.png", dpi=180)
    plt.close()

    # Confusion Matrix: Baseline vs Champion
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, m_name in zip(axes, ["LogisticRegression (Baseline)", champion_name]):
        preds = (models[m_name].predict_proba(X_test)[:, 1] >= 0.50).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Benign", "Pred Phishing"],
            yticklabels=["True Benign", "True Phishing"],
            ax=ax,
        )
        ax.set_title(m_name)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=180)
    plt.close()


def optimize_threshold(
    champion_pipe: Pipeline,
    baseline_pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict:
    """Find the business-cost-optimal decision threshold and compute savings."""
    probs = champion_pipe.predict_proba(X_test)[:, 1]
    base_probs = baseline_pipe.predict_proba(X_test)[:, 1]

    thresholds = np.linspace(0.05, 0.95, 91)
    costs = []
    f1s = []
    fps = []
    fns = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        costs.append(fn * COST_FN + fp * COST_FP)
        f1s.append(f1_score(y_test, preds, zero_division=0))
        fps.append(int(fp))
        fns.append(int(fn))

    best_idx = int(np.argmin(costs))
    opt_t = float(thresholds[best_idx])

    def summarize_at(p: np.ndarray, t: float) -> dict:
        preds = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        total_cost = float(fn * COST_FN + fp * COST_FP)
        fraud_avoided = float(tp * COST_FN)
        analyst_hours_saved = float((tp * ANALYST_MINUTES_PER_URL) / 60.0)
        return {
            "threshold": float(t),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "total_cost_usd": total_cost,
            "fraud_loss_avoided_usd": fraud_avoided,
            "analyst_hours_saved": analyst_hours_saved,
        }

    no_ai_cost = float((y_test == 1).sum() * COST_FN)
    baseline_05 = summarize_at(base_probs, 0.50)
    champ_05 = summarize_at(probs, 0.50)
    champ_opt = summarize_at(probs, opt_t)

    # Plot cost curve
    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    ax1.plot(thresholds, costs, color="#d9534f", linewidth=2.3, label="Total Business Cost ($)")
    ax1.axvline(opt_t, color="#2b7bba", linestyle="--", linewidth=1.8, label=f"Cost-Optimal t* = {opt_t:.2f}")
    ax1.axvline(0.50, color="gray", linestyle=":", linewidth=1.5, label="Default t = 0.50")
    ax1.set_xlabel("Decision Threshold")
    ax1.set_ylabel("Total Cost ($ on Test Set)", color="#d9534f")
    ax1.set_title(f"Business Cost Optimization (FN=${COST_FN:.0f}, FP=${COST_FP:.0f})")

    ax2 = ax1.twinx()
    ax2.plot(thresholds, f1s, color="#2ca02c", linewidth=2.0, alpha=0.8, label="F1 Score")
    ax2.set_ylabel("F1 Score", color="#2ca02c")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "threshold_cost_curve.png", dpi=180)
    plt.close()

    return {
        "assumptions": {
            "cost_fn_usd": COST_FN,
            "cost_fp_usd": COST_FP,
            "analyst_minutes_per_url": ANALYST_MINUTES_PER_URL,
        },
        "no_ai_cost_usd": no_ai_cost,
        "baseline_at_0_50": baseline_05,
        "champion_at_0_50": champ_05,
        "champion_at_optimal": champ_opt,
        "net_savings_vs_no_ai_usd": float(no_ai_cost - champ_opt["total_cost_usd"]),
        "net_savings_vs_baseline_usd": float(baseline_05["total_cost_usd"] - champ_opt["total_cost_usd"]),
    }


def run_shap_analysis(
    champion_pipe: Pipeline,
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    threshold: float,
) -> dict:
    """Compute global SHAP values and explain FN, FP, and TP examples."""
    imputer = champion_pipe.named_steps["imputer"]
    clf = champion_pipe.named_steps["clf"]
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_NAMES)

    probs = champion_pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    # Sample up to 1,200 test rows for crisp global summary plot
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(X_test_imp), size=min(1200, len(X_test_imp)), replace=False)
    X_sample = X_test_imp.iloc[sample_idx]

    explainer = shap.TreeExplainer(clf)
    shap_values_sample = explainer.shap_values(X_sample)
    if isinstance(shap_values_sample, list):
        shap_values_sample = shap_values_sample[1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_sample, X_sample, show=False, max_display=14)
    plt.title("Global SHAP Feature Impact on Phishing Probability (LightGBM)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values_sample).mean(axis=0)
    top_global = [
        {"feature": f, "mean_abs_shap": float(v)}
        for f, v in sorted(zip(FEATURE_NAMES, mean_abs), key=lambda x: x[1], reverse=True)[:10]
    ]

    # Pick representative FN, FP, TP
    fn_indices = np.where((y_test == 1) & (preds == 0))[0]
    fp_indices = np.where((y_test == 0) & (preds == 1))[0]
    tp_indices = np.where((y_test == 1) & (preds == 1))[0]

    def explain_case(idx: int, label_name: str) -> dict:
        row_imp = X_test_imp.iloc[[idx]]
        sv = explainer.shap_values(row_imp)
        if isinstance(sv, list):
            sv = sv[1]
        sv_1d = np.asarray(sv).reshape(-1)
        top_feats = sorted(
            zip(FEATURE_NAMES, row_imp.iloc[0].values, sv_1d),
            key=lambda x: abs(x[2]),
            reverse=True,
        )[:6]
        return {
            "case_type": label_name,
            "test_index": int(idx),
            "url": str(test_df.iloc[idx]["url"]),
            "source": str(test_df.iloc[idx]["source"]),
            "true_label": int(y_test[idx]),
            "predicted_prob": float(probs[idx]),
            "predicted_label": int(preds[idx]),
            "top_shap_contributors": [
                {"feature": f, "value": float(val), "shap_value": float(s)}
                for f, val, s in top_feats
            ],
        }

    fn_idx = int(fn_indices[0]) if len(fn_indices) > 0 else int(np.argmin(probs[y_test == 1]))
    fp_idx = int(fp_indices[0]) if len(fp_indices) > 0 else int(np.argmax(probs[y_test == 0]))
    tp_idx = int(tp_indices[0])

    fn_case = explain_case(fn_idx, "False Negative (Missed Phishing)")
    fp_case = explain_case(fp_idx, "False Positive (Benign Flagged)")
    tp_case = explain_case(tp_idx, "True Positive (Caught Phishing)")

    # Plot FN & FP local SHAP bars side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, case in zip(axes, [fn_case, fp_case]):
        contribs = case["top_shap_contributors"][::-1]
        names = [f"{c['feature']}={c['value']:.2g}" for c in contribs]
        vals = [c["shap_value"] for c in contribs]
        colors = ["#d9534f" if v > 0 else "#2b7bba" for v in vals]
        ax.barh(names, vals, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{case['case_type']}\np={case['predicted_prob']:.3f}")
        ax.set_xlabel("SHAP Contribution (+ Phishing, - Benign)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_fn_fp_cases.png", dpi=180)
    plt.close()

    return {
        "top_global_features": top_global,
        "false_negative_case": fn_case,
        "false_positive_case": fp_case,
        "true_positive_case": tp_case,
    }


def obfuscate_url(url: str, strategy: str, strength: int) -> str:
    """Apply realistic attacker URL evasion mutations without breaking URL syntax."""
    if strategy == "benign_padding":
        pads = [
            "/about-us/overview",
            "/about-us/news/2026/company-update",
            "/resources/documentation/getting-started/index.html",
            "/corporate/investor-relations/2026/annual-sustainability-report/overview.html",
        ]
        return url.rstrip("/") + pads[min(strength - 1, 3)]
    if strategy == "query_dilution":
        queries = [
            "?utm_source=newsletter",
            "?utm_source=newsletter&lang=en&ref=home",
            "?utm_source=newsletter&lang=en&ref=portal&session_view=public&tab=overview",
            "?utm_source=newsletter&lang=en&ref=portal&session_view=public&tab=overview&campaign=spring_2026_update",
        ]
        sep = "&" if "?" in url else "?"
        q = queries[min(strength - 1, 3)].lstrip("?")
        return f"{url}{sep}{q}"
    if strategy == "hex_encoding":
        # Percent-encode characters in path portion after host
        if "://" in url:
            scheme, rest = url.split("://", 1)
            if "/" in rest:
                host, path = rest.split("/", 1)
                n_enc = min(len(path), strength * 4)
                encoded = "".join(f"%{ord(ch):02x}" if ch.isalpha() else ch for ch in path[:n_enc])
                return f"{scheme}://{host}/{encoded}{path[n_enc:]}"
        return url + "/%73%65%63%75%72%65" * strength
    if strategy == "combined":
        u1 = obfuscate_url(url, "hex_encoding", strength)
        return obfuscate_url(u1, "benign_padding", strength)
    return url


def run_evasion_test(
    champion_pipe: Pipeline,
    train_df: pd.DataFrame,
    X_train: pd.DataFrame,
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    threshold: float,
) -> dict:
    """Evaluate attacker evasion (URL lengthening & obfuscation) + hardened retraining defense."""
    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    probs = champion_pipe.predict_proba(X_test)[:, 1]
    tp_mask = (y_test == 1) & (probs >= threshold)
    tp_urls = test_df.loc[tp_mask, "url"].head(300).tolist()

    strategies = ["benign_padding", "query_dilution", "hex_encoding", "combined"]
    strengths = [1, 2, 3, 4]

    # Train an adversarially-hardened version on train URLs + mutated train phishing URLs
    tr_phish_sample = train_df.loc[train_df["label"] == 1, "url"].sample(n=1200, random_state=SEED).tolist()
    adv_urls = [obfuscate_url(u, strategies[i % 4], (i % 4) + 1) for i, u in enumerate(tr_phish_sample)]
    X_adv_train = extract_features_df(adv_urls)
    X_hard_train = pd.concat([X_train, X_adv_train], ignore_index=True)
    y_hard_train = np.concatenate([y_train, np.ones(len(adv_urls), dtype=int)])

    clf_params = champion_pipe.named_steps["clf"].get_params()
    hardened_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(**clf_params)),
        ]
    )
    hardened_pipe.fit(X_hard_train, y_hard_train)

    clean_test_hard_recall = float(
        recall_score(y_test, (hardened_pipe.predict_proba(X_test)[:, 1] >= threshold).astype(int))
    )

    records = []
    for strat in strategies:
        for s in strengths:
            mutated = [obfuscate_url(u, strat, s) for u in tp_urls]
            X_mut = extract_features_df(mutated)
            det_std = float((champion_pipe.predict_proba(X_mut)[:, 1] >= threshold).mean())
            det_hard = float((hardened_pipe.predict_proba(X_mut)[:, 1] >= threshold).mean())
            records.append(
                {
                    "strategy": strat,
                    "strength": s,
                    "standard_detection_rate": det_std,
                    "hardened_detection_rate": det_hard,
                    "evasion_success_std": float(1.0 - det_std),
                    "evasion_success_hardened": float(1.0 - det_hard),
                }
            )

    ev_df = pd.DataFrame(records)
    ev_df.to_csv(REPORTS_DIR / "evasion_results.csv", index=False)

    # Plot detection rate vs attack strength
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for strat in strategies:
        sub = ev_df[ev_df["strategy"] == strat]
        axes[0].plot(sub["strength"], sub["standard_detection_rate"], marker="o", linewidth=2, label=strat)
        axes[1].plot(sub["strength"], sub["hardened_detection_rate"], marker="s", linewidth=2, label=strat)

    axes[0].set_title("Standard LightGBM: Detection Under Evasion")
    axes[0].set_xlabel("Attack Strength (1=Mild, 4=Heavy)")
    axes[0].set_ylabel("Detection Rate on Phishing URLs")
    axes[0].set_xticks(strengths)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend()

    axes[1].set_title("Adversarially Hardened LightGBM: After Defense")
    axes[1].set_xlabel("Attack Strength (1=Mild, 4=Heavy)")
    axes[1].set_xticks(strengths)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "evasion_robustness.png", dpi=180)
    plt.close()

    joblib.dump(hardened_pipe, MODELS_DIR / "hardened_pipeline.joblib")

    return {
        "tested_phishing_urls": len(tp_urls),
        "hardened_clean_test_recall": clean_test_hard_recall,
        "worst_standard_detection": float(ev_df["standard_detection_rate"].min()),
        "worst_hardened_detection": float(ev_df["hardened_detection_rate"].min()),
        "mean_standard_detection": float(ev_df["standard_detection_rate"].mean()),
        "mean_hardened_detection": float(ev_df["hardened_detection_rate"].mean()),
        "records": records,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    X_train = extract_features_df(train_df["url"])
    X_test = extract_features_df(test_df["url"])
    y_test = test_df["label"].to_numpy(dtype=int)

    all_models = joblib.load(MODELS_DIR / "all_models.joblib")
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    with open(REPORTS_DIR / "metrics_summary.json", encoding="utf-8") as f:
        metrics_summary = json.load(f)

    champion_name = metrics_summary["champion_model"]
    champion_pipe = all_models[champion_name]
    baseline_pipe = all_models["LogisticRegression (Baseline)"]

    print("1/4 Generating EDA plots...")
    eda_info = generate_eda_plots(train_df, X_train)

    print("2/4 Generating model comparison & curve plots...")
    generate_model_plots(all_models, comp_df, X_test, y_test, champion_name)

    print("3/4 Running business cost-threshold optimization...")
    threshold_info = optimize_threshold(champion_pipe, baseline_pipe, X_test, y_test)
    opt_t = threshold_info["champion_at_optimal"]["threshold"]
    print(f"Optimal threshold t* = {opt_t:.2f} | Net savings vs No-AI = ${threshold_info['net_savings_vs_no_ai_usd']:,.0f}")

    print("4/4 Running SHAP explainability & adversarial evasion tests...")
    shap_info = run_shap_analysis(champion_pipe, test_df, X_test, y_test, opt_t)
    evasion_info = run_evasion_test(champion_pipe, train_df, X_train, test_df, X_test, opt_t)

    analysis = {
        "champion_model": champion_name,
        "optimal_threshold": opt_t,
        "eda": eda_info,
        "threshold_and_business": threshold_info,
        "shap": shap_info,
        "evasion": evasion_info,
    }
    with open(REPORTS_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    print("All evaluation, SHAP, and evasion artifacts saved successfully!")


if __name__ == "__main__":
    main()
