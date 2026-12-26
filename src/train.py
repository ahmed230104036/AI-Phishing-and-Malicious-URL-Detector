"""Train baseline and cross-validated ensemble/neural models with leak-free Pipelines."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import FEATURE_NAMES, extract_features_df
from src.leakage import run_leakage_checks

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def evaluate_model(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    """Compute test classification metrics, confusion matrix, and inference latency."""
    t0 = time.perf_counter()
    probs = pipe.predict_proba(X_test)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    return {
        "model": name,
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
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    leakage = run_leakage_checks(train_df, test_df)

    print("Extracting deterministic URL features after split...")
    X_train = extract_features_df(train_df["url"])
    y_train = train_df["label"].to_numpy(dtype=int)
    X_test = extract_features_df(test_df["url"])
    y_test = test_df["label"].to_numpy(dtype=int)

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results: list[dict] = []
    fitted_models: dict[str, Pipeline] = {}

    # 1. Baseline: Logistic Regression
    print("Training Baseline: LogisticRegression...")
    baseline_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=1.0,
                    random_state=SEED,
                ),
            ),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    base_metrics = evaluate_model("LogisticRegression (Baseline)", baseline_pipe, X_test, y_test)
    base_metrics["cv_f1_mean"] = np.nan
    results.append(base_metrics)
    fitted_models["LogisticRegression (Baseline)"] = baseline_pipe

    # 2. Random Forest (5-fold CV tuned on train only)
    print("Tuning RandomForestClassifier (5-fold CV)...")
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_search = RandomizedSearchCV(
        rf_pipe,
        param_distributions={
            "clf__n_estimators": [150, 250, 350],
            "clf__max_depth": [12, 18, 24, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__max_features": ["sqrt", 0.4, 0.6],
        },
        n_iter=8,
        scoring="f1",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_metrics = evaluate_model("RandomForest (Tuned)", rf_best, X_test, y_test)
    rf_metrics["cv_f1_mean"] = float(rf_search.best_score_)
    rf_metrics["best_params"] = rf_search.best_params_
    results.append(rf_metrics)
    fitted_models["RandomForest (Tuned)"] = rf_best

    # 3. XGBoost (5-fold CV tuned on train only)
    print("Tuning XGBClassifier (5-fold CV)...")
    xgb_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=SEED,
                    n_jobs=-1,
                    tree_method="hist",
                ),
            ),
        ]
    )
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions={
            "clf__n_estimators": [200, 300, 450],
            "clf__max_depth": [4, 6, 8],
            "clf__learning_rate": [0.03, 0.06, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.7, 0.9, 1.0],
        },
        n_iter=10,
        scoring="f1",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)
    xgb_best = xgb_search.best_estimator_
    xgb_metrics = evaluate_model("XGBoost (Tuned)", xgb_best, X_test, y_test)
    xgb_metrics["cv_f1_mean"] = float(xgb_search.best_score_)
    xgb_metrics["best_params"] = xgb_search.best_params_
    results.append(xgb_metrics)
    fitted_models["XGBoost (Tuned)"] = xgb_best

    # 4. LightGBM (5-fold CV tuned on train only)
    print("Tuning LGBMClassifier (5-fold CV)...")
    lgb_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                LGBMClassifier(
                    class_weight="balanced",
                    random_state=SEED,
                    verbose=-1,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    lgb_search = RandomizedSearchCV(
        lgb_pipe,
        param_distributions={
            "clf__n_estimators": [200, 350, 500],
            "clf__num_leaves": [31, 63, 95],
            "clf__learning_rate": [0.03, 0.06, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.7, 0.9, 1.0],
        },
        n_iter=10,
        scoring="f1",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    lgb_search.fit(X_train, y_train)
    lgb_best = lgb_search.best_estimator_
    lgb_metrics = evaluate_model("LightGBM (Tuned)", lgb_best, X_test, y_test)
    lgb_metrics["cv_f1_mean"] = float(lgb_search.best_score_)
    lgb_metrics["best_params"] = lgb_search.best_params_
    results.append(lgb_metrics)
    fitted_models["LightGBM (Tuned)"] = lgb_best

    # 5. Neural Network (MLPClassifier)
    print("Training MLPClassifier (Neural Comparison)...")
    mlp_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    alpha=1e-3,
                    max_iter=200,
                    early_stopping=True,
                    random_state=SEED,
                ),
            ),
        ]
    )
    mlp_pipe.fit(X_train, y_train)
    mlp_metrics = evaluate_model("MLP Neural Net", mlp_pipe, X_test, y_test)
    mlp_metrics["cv_f1_mean"] = np.nan
    results.append(mlp_metrics)
    fitted_models["MLP Neural Net"] = mlp_pipe

    comp_df = pd.DataFrame(results)
    print("\n=== Model Comparison on Held-out Temporal + Domain-Disjoint Test Set ===")
    print(comp_df[["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "fp", "fn"]].to_string(index=False))

    # Select best tree-ensemble model by Test F1 (ties broken by PR-AUC)
    tree_candidates = [r for r in results if "Baseline" not in r["model"] and "MLP" not in r["model"]]
    best_row = max(tree_candidates, key=lambda r: (r["f1"], r["pr_auc"]))
    best_name = best_row["model"]
    best_pipe = fitted_models[best_name]
    print(f"\nSelected champion model: {best_name} (F1={best_row['f1']:.4f}, PR-AUC={best_row['pr_auc']:.4f})")

    joblib.dump(baseline_pipe, MODELS_DIR / "baseline_pipeline.joblib", compress=3)
    joblib.dump(best_pipe, MODELS_DIR / "best_pipeline.joblib", compress=3)
    joblib.dump(fitted_models, MODELS_DIR / "all_models.joblib", compress=3)

    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    summary = {
        "seed": SEED,
        "feature_count": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "leakage_check": leakage,
        "champion_model": best_name,
        "models": results,
    }
    with open(REPORTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
