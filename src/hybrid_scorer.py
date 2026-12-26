"""Hybrid URL + Email-Body TF-IDF scoring helper for BankGuard AI."""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline


def explain_email_text(email_pipe: Pipeline, text: str, top_k: int = 8) -> tuple[float, list[dict]]:
    """Score an email body and return top contributing TF-IDF n-grams."""
    clean = str(text).strip()
    if not clean:
        return 0.0, []
    prob = float(email_pipe.predict_proba([clean])[0, 1])
    vec = email_pipe.named_steps["tfidf"]
    clf = email_pipe.named_steps["clf"]
    x_vec = vec.transform([clean])
    coefs = clf.coef_[0]
    names = vec.get_feature_names_out()

    coo = x_vec.tocoo()
    contribs = [
        {"term": str(names[col]), "contribution": float(val * coefs[col])}
        for col, val in zip(coo.col, coo.data)
    ]
    contribs.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return prob, contribs[:top_k]


def combine_url_and_email(p_url: float, p_email: float, opt_t: float = 0.16) -> dict:
    """Fuse URL and Email-Body risk scores with high-confidence single-channel escalation."""
    weighted = 0.60 * float(p_url) + 0.40 * float(p_email)
    # Escalation safeguard: if either URL or Email is overwhelmingly malicious, preserve high risk
    fused = max(weighted, 0.85 * max(float(p_url), float(p_email))) if max(p_url, p_email) >= 0.85 else weighted
    fused = float(np.clip(fused, 0.0, 1.0))

    if fused >= 0.50:
        action = "BLOCK"
    elif fused >= opt_t:
        action = "WARN"
    else:
        action = "ALLOW"
    return {
        "url_probability": round(float(p_url), 4),
        "email_probability": round(float(p_email), 4),
        "hybrid_probability": round(fused, 4),
        "action": action,
    }
