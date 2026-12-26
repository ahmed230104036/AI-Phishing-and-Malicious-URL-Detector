"""Enterprise Flask Backend + Web Console for BankGuard AI.

Serves:
- GET  /                  -> Custom Enterprise Fintech & SOC Web Console
- GET  /health            -> Service health & thresholds
- POST /score             -> Single URL scoring + Char-CNN cross-check + Visual URL Dissection + SHAP
- POST /score-hybrid      -> Hybrid Email-Body TF-IDF + URL scoring
- POST /score-batch       -> Bulk CSV or JSON URL list scoring (+ built-in 200-URL test sample mode)
- GET  /api/analytics     -> 6-model benchmark, business ROI, SHAP cases & evasion results
- GET  /figures/<file>    -> Research plots from reports/figures/
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import shap
import tldextract
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    FEATURE_NAMES,
    FREE_HOSTING_SUFFIXES,
    HIGH_ABUSE_TLDS,
    PCT_HEX_PATTERN,
    SUSPICIOUS_KEYWORDS,
    TARGET_BRANDS,
    URL_SHORTENERS,
    extract_features_df,
    normalize_url,
    shannon_entropy,
)
from src.hybrid_scorer import combine_url_and_email, explain_email_text
from src.train_char_cnn import CharCNN, predict_char_cnn_probs

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
PROCESSED_DIR = ROOT / "data" / "processed"

_TLD_EXT = tldextract.TLDExtract(suffix_list_urls=None)

FEATURE_LABELS = {
    "url_length": "Total URL length",
    "hostname_length": "Hostname length",
    "path_length": "URL path length",
    "query_length": "Query string length",
    "tld_length": "Top-level domain length",
    "longest_token_length": "Longest token length",
    "num_dots": "Dot count",
    "num_hyphens": "Hyphen count",
    "num_underscores": "Underscore count",
    "num_slashes": "Slash count",
    "num_question_marks": "Query markers (?)",
    "num_equals": "Parameter assignments (=)",
    "num_ampersands": "Parameter separators (&)",
    "num_at_symbols": "Credential redirect (@)",
    "num_percent_encodings": "Hex percent-encodings",
    "num_digits": "Digit count",
    "digit_ratio": "URL digit ratio",
    "host_digit_ratio": "Hostname digit ratio",
    "special_char_ratio": "Special character ratio",
    "url_entropy": "Full URL entropy",
    "hostname_entropy": "Hostname randomness (entropy)",
    "path_entropy": "Path randomness (entropy)",
    "subdomain_count": "Subdomain depth",
    "has_ip_address": "Raw IP address host",
    "has_port": "Explicit port number",
    "is_https": "HTTPS protocol",
    "has_punycode": "Punycode homograph (xn--)",
    "is_shortener": "URL shortener service",
    "is_free_hosting": "Free cloud/serverless host",
    "is_high_abuse_tld": "High-abuse TLD (.cfd/.top/.xyz)",
    "suspicious_keyword_count": "Banking/auth keywords",
    "brand_in_subdomain_or_path": "Brand name outside main domain",
    "has_double_slash_redirect": "Double-slash redirect in path",
}

FEATURE_GROUPS = {
    "Length & Structure": [
        "url_length",
        "hostname_length",
        "path_length",
        "query_length",
        "tld_length",
        "longest_token_length",
    ],
    "Symbols & Encoding": [
        "num_dots",
        "num_hyphens",
        "num_underscores",
        "num_slashes",
        "num_question_marks",
        "num_equals",
        "num_ampersands",
        "num_at_symbols",
        "num_percent_encodings",
        "num_digits",
        "digit_ratio",
        "host_digit_ratio",
        "special_char_ratio",
    ],
    "Entropy & Randomness": [
        "url_entropy",
        "hostname_entropy",
        "path_entropy",
    ],
    "Host & Infrastructure": [
        "subdomain_count",
        "has_ip_address",
        "has_port",
        "is_https",
        "has_punycode",
        "is_shortener",
        "is_free_hosting",
        "is_high_abuse_tld",
    ],
    "Banking Lexical Signals": [
        "suspicious_keyword_count",
        "brand_in_subdomain_or_path",
        "has_double_slash_redirect",
    ],
}

app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)

_HARDENED_PIPE = joblib.load(MODELS_DIR / "hardened_pipeline.joblib")
_STANDARD_PIPE = joblib.load(MODELS_DIR / "best_pipeline.joblib")
_EMAIL_PIPE = joblib.load(MODELS_DIR / "email_tfidf_pipeline.joblib")

_CHAR_CNN = CharCNN()
_CHAR_CNN.load_state_dict(torch.load(MODELS_DIR / "char_cnn.pt", map_location="cpu", weights_only=True))
_CHAR_CNN.eval()

_EXPLAINERS = {
    "hardened": shap.TreeExplainer(_HARDENED_PIPE.named_steps["clf"]),
    "standard": shap.TreeExplainer(_STANDARD_PIPE.named_steps["clf"]),
}

with open(REPORTS_DIR / "analysis_summary.json", encoding="utf-8") as _f:
    _ANALYSIS = json.load(_f)
_OPTIMAL_T = float(_ANALYSIS["optimal_threshold"])


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def _select_engine(name: str | None):
    key = "standard" if str(name).lower() == "standard" else "hardened"
    pipe = _STANDARD_PIPE if key == "standard" else _HARDENED_PIPE
    return key, pipe, _EXPLAINERS[key]


def _top_shap_reasons(pipe, explainer, feats: pd.DataFrame, top_k: int = 7) -> list[dict]:
    imp = pipe.named_steps["imputer"]
    x_imp = pd.DataFrame(imp.transform(feats), columns=FEATURE_NAMES)
    sv = explainer.shap_values(x_imp)
    if isinstance(sv, list):
        sv = sv[1]
    sv_1d = np.asarray(sv).reshape(-1)
    ranked = sorted(
        zip(FEATURE_NAMES, x_imp.iloc[0].values, sv_1d),
        key=lambda item: abs(item[2]),
        reverse=True,
    )[:top_k]
    return [
        {
            "feature": f,
            "label": FEATURE_LABELS.get(f, f),
            "value": round(float(val), 3),
            "impact": round(float(s), 4),
            "direction": "risk" if s > 0 else "safe",
        }
        for f, val, s in ranked
    ]


def dissect_url(norm_url: str) -> list[dict]:
    """Break a normalized URL into annotated visual segments with risk badges."""
    parsed = urlparse(norm_url)
    ext = _TLD_EXT(norm_url)
    scheme = (parsed.scheme or "http").lower()
    sub = ext.subdomain or ""
    dom = ext.domain or (parsed.hostname or "")
    suf = ext.suffix or ""
    reg_domain = f"{dom}.{suf}".lower() if suf else dom.lower()
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    segments: list[dict] = []

    # 1. Protocol
    segments.append(
        {
            "part": "Protocol",
            "text": f"{scheme}://",
            "risk": "neutral" if scheme == "https" else "warn",
            "badge": "HTTPS" if scheme == "https" else "Unencrypted HTTP",
        }
    )

    # 2. Subdomain (if present)
    if sub:
        sub_low = sub.lower()
        spoofed = [b for b in TARGET_BRANDS if b in sub_low and b not in dom.lower()]
        kw_hits = [k for k in SUSPICIOUS_KEYWORDS if k in sub_low]
        sub_ent = shannon_entropy(sub_low)
        if spoofed:
            risk, badge = "high", f"Brand Spoof ({spoofed[0]})"
        elif kw_hits:
            risk, badge = "high", f"Auth Keyword ({kw_hits[0]})"
        elif sub_ent >= 3.7 and len(sub_low) >= 14:
            risk, badge = "warn", "High-Entropy Subdomain"
        elif sub_low == "www":
            risk, badge = "neutral", "Standard www"
        else:
            risk, badge = "neutral", "Subdomain"
        segments.append({"part": "Subdomain", "text": f"{sub}.", "risk": risk, "badge": badge})

    # 3. Registered Domain Body
    is_free = any(reg_domain == s or hostname.endswith("." + s) for s in FREE_HOSTING_SUFFIXES)
    is_short = reg_domain in URL_SHORTENERS
    if "xn--" in dom.lower():
        d_risk, d_badge = "high", "Punycode Homograph"
    elif is_free:
        d_risk, d_badge = "warn", "Free Cloud / Serverless Host"
    elif is_short:
        d_risk, d_badge = "warn", "URL Shortener"
    else:
        d_risk, d_badge = "safe", "Domain Root"
    segments.append({"part": "Domain", "text": dom, "risk": d_risk, "badge": d_badge})

    # 4. TLD / Suffix
    if suf:
        tld_top = suf.lower().split(".")[-1]
        if tld_top in HIGH_ABUSE_TLDS:
            t_risk, t_badge = "high", f"High-Abuse TLD (.{tld_top})"
        else:
            t_risk, t_badge = "safe", f"Standard TLD (.{suf})"
        segments.append({"part": "TLD", "text": f".{suf}", "risk": t_risk, "badge": t_badge})

    # 5. Path
    if path and path != "/":
        p_low = path.lower()
        hex_cnt = len(PCT_HEX_PATTERN.findall(path))
        spoofed_p = [b for b in TARGET_BRANDS if b in p_low and b not in dom.lower()]
        kw_p = [k for k in SUSPICIOUS_KEYWORDS if k in p_low]
        if hex_cnt > 0:
            p_risk, p_badge = "high", f"Hex Encoded ({hex_cnt}x)"
        elif spoofed_p:
            p_risk, p_badge = "high", f"Brand in Path ({spoofed_p[0]})"
        elif kw_p:
            p_risk, p_badge = "warn", f"Sensitive Path ({kw_p[0]})"
        elif len(path) > 55:
            p_risk, p_badge = "warn", f"Long Path ({len(path)} ch)"
        else:
            p_risk, p_badge = "neutral", "URL Path"
        segments.append({"part": "Path", "text": path, "risk": p_risk, "badge": p_badge})
    elif path == "/":
        segments.append({"part": "Path", "text": "/", "risk": "neutral", "badge": "Root Path"})

    # 6. Query
    if query:
        q_risk = "warn" if len(query) > 45 or any(k in query.lower() for k in ("token", "session", "login", "redirect")) else "neutral"
        q_badge = "Sensitive / Long Query" if q_risk == "warn" else "Query Params"
        segments.append({"part": "Query", "text": f"?{query}", "risk": q_risk, "badge": q_badge})

    return segments


def _grouped_features(feats: pd.DataFrame) -> dict[str, list[dict]]:
    row = feats.iloc[0]
    out: dict[str, list[dict]] = {}
    for group_name, cols in FEATURE_GROUPS.items():
        out[group_name] = [
            {
                "key": c,
                "label": FEATURE_LABELS.get(c, c),
                "value": round(float(row[c]), 4),
            }
            for c in cols
        ]
    return out


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(str(FIG_DIR), filename)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "optimal_threshold": _OPTIMAL_T, "hybrid_ready": True})


@app.route("/score", methods=["POST", "OPTIONS"])
def score():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    raw_url = payload.get("url", "")
    if not raw_url or not isinstance(raw_url, str):
        return jsonify({"error": "Missing string field 'url'"}), 400

    engine_key, pipe, explainer = _select_engine(payload.get("engine"))

    t0 = time.perf_counter()
    norm = normalize_url(raw_url)
    feats = extract_features_df([norm])
    prob = float(pipe.predict_proba(feats)[0, 1])
    cnn_prob = float(predict_char_cnn_probs(_CHAR_CNN, [norm])[0])
    reasons = _top_shap_reasons(pipe, explainer, feats, top_k=7)
    dissection = dissect_url(norm)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if prob >= 0.50:
        action = "BLOCK"
    elif prob >= _OPTIMAL_T:
        action = "WARN"
    else:
        action = "ALLOW"

    return jsonify(
        {
            "url": norm,
            "engine": engine_key,
            "phishing_probability": round(prob, 6),
            "char_cnn_probability": round(cnn_prob, 6),
            "action": action,
            "thresholds": {"warn": _OPTIMAL_T, "block": 0.50},
            "latency_ms": round(latency_ms, 2),
            "top_reasons": reasons,
            "dissection": dissection,
            "feature_groups": _grouped_features(feats),
        }
    )


@app.route("/score-hybrid", methods=["POST", "OPTIONS"])
def score_hybrid():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    raw_url = payload.get("url", "")
    email_text = payload.get("email_text", "")
    if not raw_url or not isinstance(raw_url, str):
        return jsonify({"error": "Missing string field 'url'"}), 400

    engine_key, pipe, explainer = _select_engine(payload.get("engine"))
    t0 = time.perf_counter()
    norm = normalize_url(raw_url)
    feats = extract_features_df([norm])
    p_url = float(pipe.predict_proba(feats)[0, 1])
    cnn_prob = float(predict_char_cnn_probs(_CHAR_CNN, [norm])[0])
    p_email, top_terms = explain_email_text(_EMAIL_PIPE, str(email_text), top_k=7)
    fused = combine_url_and_email(p_url, p_email, opt_t=_OPTIMAL_T)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return jsonify(
        {
            "url": norm,
            "engine": engine_key,
            "char_cnn_probability": round(cnn_prob, 4),
            "latency_ms": round(latency_ms, 2),
            **fused,
            "dissection": dissect_url(norm),
            "top_url_reasons": _top_shap_reasons(pipe, explainer, feats, top_k=6),
            "top_email_terms": top_terms,
        }
    )


@app.route("/score-batch", methods=["POST", "OPTIONS"])
def score_batch():
    if request.method == "OPTIONS":
        return ("", 204)

    engine_name = request.args.get("engine", "hardened")
    use_demo = request.args.get("demo", "0") == "1"

    if use_demo:
        full_test = pd.read_csv(PROCESSED_DIR / "test.csv")
        demo_df = full_test.sample(n=min(200, len(full_test))).reset_index(drop=True)
        df_in = demo_df[["url", "label", "source"]].copy()
    elif "file" in request.files:
        f = request.files["file"]
        df_in = pd.read_csv(f)
    else:
        payload = request.get_json(silent=True) or {}
        urls = payload.get("urls")
        if not isinstance(urls, list) or not urls:
            return jsonify({"error": "Upload a CSV with a 'url' column or pass ?demo=1"}), 400
        df_in = pd.DataFrame({"url": urls})

    if "url" not in df_in.columns:
        return jsonify({"error": "CSV must contain a 'url' column"}), 400

    df_in = df_in.head(5000).copy()
    _, pipe, _ = _select_engine(engine_name)

    t0 = time.perf_counter()
    norm_urls = [normalize_url(u) for u in df_in["url"].astype(str)]
    feats = extract_features_df(norm_urls)
    probs = pipe.predict_proba(feats)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    actions = np.where(probs >= 0.50, "BLOCK", np.where(probs >= _OPTIMAL_T, "WARN", "ALLOW"))
    df_out = df_in.copy()
    df_out["phishing_probability"] = np.round(probs, 4)
    df_out["action"] = actions

    csv_buf = io.StringIO()
    df_out.to_csv(csv_buf, index=False)

    records = df_out.head(250).to_dict(orient="records")
    return jsonify(
        {
            "total": int(len(df_out)),
            "blocked": int((actions == "BLOCK").sum()),
            "warned": int((actions == "WARN").sum()),
            "allowed": int((actions == "ALLOW").sum()),
            "latency_ms": round(elapsed_ms, 1),
            "rows": records,
            "csv_content": csv_buf.getvalue(),
        }
    )


@app.get("/api/analytics")
def api_analytics():
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    ev_df = pd.read_csv(REPORTS_DIR / "evasion_results.csv")
    with open(REPORTS_DIR / "email_tfidf_metrics.json", encoding="utf-8") as f:
        email_m = json.load(f)

    models_clean = comp_df[
        ["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "fp", "fn", "latency_ms_per_1k"]
    ].to_dict(orient="records")

    return jsonify(
        {
            "optimal_threshold": _OPTIMAL_T,
            "models": models_clean,
            "business": _ANALYSIS["threshold_and_business"],
            "shap": _ANALYSIS["shap"],
            "evasion_summary": {
                "mean_standard": _ANALYSIS["evasion"]["mean_standard_detection"],
                "mean_hardened": _ANALYSIS["evasion"]["mean_hardened_detection"],
                "worst_standard": _ANALYSIS["evasion"]["worst_standard_detection"],
                "worst_hardened": _ANALYSIS["evasion"]["worst_hardened_detection"],
                "clean_recall": _ANALYSIS["evasion"]["hardened_clean_test_recall"],
            },
            "evasion_rows": ev_df.to_dict(orient="records"),
            "email_tfidf": email_m,
            "figures": [
                {"file": "threshold_cost_curve.png", "title": "Business Cost Optimization Curve (t* = 0.16)"},
                {"file": "evasion_robustness.png", "title": "Adversarial Evasion Before vs. After Hardening"},
                {"file": "shap_summary.png", "title": "Global SHAP Feature Impact (LightGBM)"},
                {"file": "pr_roc_curves.png", "title": "Held-Out ROC & Precision-Recall Curves"},
                {"file": "confusion_matrices.png", "title": "Confusion Matrix: Baseline vs. Champion"},
                {"file": "shap_fn_fp_cases.png", "title": "Local SHAP Error Diagnostics (FN vs. FP)"},
            ],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
