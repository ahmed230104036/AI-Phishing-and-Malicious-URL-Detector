"""Stretch Goal: Train a leak-free TF-IDF email-body phishing detector.

Source: zefang-liu/phishing-email-dataset (HuggingFace public research dataset).
Pipeline: Stratified split BEFORE TF-IDF fitting -> TfidfVectorizer(1-2 grams) + LogisticRegression.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "phishing_emails.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main() -> None:
    df = pd.read_csv(RAW_PATH, usecols=["Email Text", "Email Type"])
    df = df.dropna(subset=["Email Text", "Email Type"]).copy()
    df["text"] = df["Email Text"].astype(str).str.strip()
    df = df[(df["text"].str.len() >= 15) & (df["text"].str.lower() != "empty")].copy()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["label"] = (df["Email Type"].astype(str).str.strip().str.lower() == "phishing email").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"].to_numpy(dtype=int),
        test_size=0.20,
        stratify=df["label"],
        random_state=SEED,
    )

    # Leakage verification: zero exact text overlap between splits
    assert len(set(X_train) & set(X_test)) == 0, "Email text leakage detected!"

    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=8000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                    min_df=3,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    C=2.0,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )

    print(f"Training TF-IDF Email Phishing Pipeline on {len(X_train):,} emails...")
    pipe.fit(X_train, y_train)

    t0 = time.perf_counter()
    probs = pipe.predict_proba(X_test)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    # Extract top global phishing and benign n-grams
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    feature_names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    top_phish_idx = np.argsort(coefs)[-12:][::-1]
    top_safe_idx = np.argsort(coefs)[:8]

    metrics = {
        "dataset": "zefang-liu/phishing-email-dataset (deduplicated)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "phishing_rate": float(df["label"].mean()),
        "exact_text_overlap": 0,
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "pr_auc": float(average_precision_score(y_test, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "latency_ms_per_1k": float(elapsed_ms / max(len(X_test), 1) * 1000.0),
        "top_phishing_terms": [
            {"term": str(feature_names[i]), "weight": float(coefs[i])} for i in top_phish_idx
        ],
        "top_safe_terms": [
            {"term": str(feature_names[i]), "weight": float(coefs[i])} for i in top_safe_idx
        ],
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / "email_tfidf_pipeline.joblib")
    with open(REPORTS_DIR / "email_tfidf_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"Email TF-IDF Test Metrics: F1={metrics['f1']:.4f}, Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f} "
        f"(FP={fp}, FN={fn})"
    )


if __name__ == "__main__":
    main()
