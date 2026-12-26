"""Automated verification tests for features, leakage, models (incl. Char-CNN & Email TF-IDF), API, Extension, and UI."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from app.flask_api import app as flask_app
from src.features import FEATURE_NAMES, extract_features_df, extract_url_features
from src.leakage import run_leakage_checks
from src.train_char_cnn import CharCNN, predict_char_cnn_probs

ROOT = Path(__file__).resolve().parent.parent


def test_feature_extractor_properties():
    feats_safe = extract_url_features("https://www.chase.com/personal/checking")
    feats_phish = extract_url_features("http://paypal.login-verify.cfd/auth/webscr?id=123")
    assert set(feats_safe.keys()) == set(FEATURE_NAMES)
    assert feats_phish["is_high_abuse_tld"] == 1.0
    assert feats_phish["brand_in_subdomain_or_path"] == 1.0
    assert feats_phish["suspicious_keyword_count"] >= 2.0
    assert feats_safe["is_https"] == 1.0
    assert feats_safe["brand_in_subdomain_or_path"] == 0.0


def test_processed_split_has_zero_leakage():
    train_df = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    report = run_leakage_checks(train_df, test_df)
    assert report["exact_url_overlap"] == 0
    assert report["hostname_overlap"] == 0
    assert report["temporal_order_ok"] is True


def test_champion_model_meets_quality_bar():
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    X_test = extract_features_df(test_df["url"])
    y_test = test_df["label"].to_numpy(dtype=int)

    champion = joblib.load(ROOT / "models" / "best_pipeline.joblib")
    probs = champion.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)

    assert f1_score(y_test, preds) >= 0.90
    assert roc_auc_score(y_test, probs) >= 0.98


def test_char_cnn_optional_model_inference():
    model = CharCNN()
    model.load_state_dict(torch.load(ROOT / "models" / "char_cnn.pt", map_location="cpu", weights_only=True))
    probs = predict_char_cnn_probs(
        model,
        [
            "https://www.chase.com/personal/checking/online-banking",
            "http://allegro.mynavy.cfd/vpcmr8m3vnd",
        ],
    )
    assert len(probs) == 2
    assert probs[1] > probs[0]


def test_flask_api_scoring_and_hybrid():
    client = flask_app.test_client()
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert b"BankGuard AI" in r_ui.data
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["hybrid_ready"] is True

    r_phish = client.post("/score", json={"url": "http://allegro.mynavy.cfd/vpcmr8m3vnd"})
    assert r_phish.status_code == 200
    data = r_phish.get_json()
    assert data["action"] in {"BLOCK", "WARN"}
    assert len(data["top_reasons"]) >= 4
    assert any("Brand Spoof" in seg["badge"] for seg in data["dissection"])
    assert any("High-Abuse TLD" in seg["badge"] for seg in data["dissection"])

    r_hybrid = client.post(
        "/score-hybrid",
        json={
            "url": "https://secure-wellsfargo-verify.workers.dev/auth/login",
            "email_text": "URGENT: Your bank account is suspended. Verify your credentials immediately.",
        },
    )
    assert r_hybrid.status_code == 200
    hdata = r_hybrid.get_json()
    assert hdata["action"] == "BLOCK"
    assert hdata["hybrid_probability"] >= 0.50

    r_batch = client.post("/score-batch?demo=1")
    assert r_batch.status_code == 200
    bdata = r_batch.get_json()
    assert bdata["total"] == 200
    assert bdata["blocked"] + bdata["warned"] + bdata["allowed"] == 200

    r_analytics = client.get("/api/analytics")
    assert r_analytics.status_code == 200
    assert len(r_analytics.get_json()["models"]) == 6
    assert client.get("/figures/threshold_cost_curve.png").status_code == 200

    r_bad = client.post("/score", json={})
    assert r_bad.status_code == 400


def test_chrome_extension_manifest_valid():
    manifest = json.loads((ROOT / "extension" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert (ROOT / "extension" / "popup.html").exists()
    assert (ROOT / "extension" / "popup.js").exists()
    assert (ROOT / "extension" / "icon128.png").exists()


def test_analysis_artifacts_exist():
    with open(ROOT / "reports" / "analysis_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    with open(ROOT / "reports" / "email_tfidf_metrics.json", encoding="utf-8") as f:
        email_m = json.load(f)
    assert summary["threshold_and_business"]["net_savings_vs_no_ai_usd"] > 0
    assert email_m["f1"] >= 0.95


def test_streamlit_app_renders_and_scores():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
