"""Leakage verification utilities for train/test splits and preprocessing."""

from __future__ import annotations

import pandas as pd

from src.features import get_hostname, get_registered_domain


def run_leakage_checks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    url_col: str = "url",
    time_col: str | None = "timestamp",
) -> dict[str, object]:
    """Verify zero train/test URL or hostname leakage and chronological ordering.

    Raises AssertionError if exact URL or hostname overlap is detected.
    """
    train_urls = set(train_df[url_col].astype(str).str.strip())
    test_urls = set(test_df[url_col].astype(str).str.strip())
    url_overlap = train_urls & test_urls

    train_hosts = set(train_df[url_col].apply(get_hostname))
    test_hosts = set(test_df[url_col].apply(get_hostname))
    host_overlap = train_hosts & test_hosts

    train_doms = set(train_df[url_col].apply(get_registered_domain))
    test_doms = set(test_df[url_col].apply(get_registered_domain))
    dom_overlap = train_doms & test_doms

    temporal_ok = True
    train_max_phish_ts = None
    test_min_phish_ts = None
    if time_col and time_col in train_df.columns and time_col in test_df.columns:
        tr_phish = pd.to_datetime(
            train_df.loc[train_df["label"] == 1, time_col], errors="coerce", utc=True
        ).dropna()
        te_phish = pd.to_datetime(
            test_df.loc[test_df["label"] == 1, time_col], errors="coerce", utc=True
        ).dropna()
        if not tr_phish.empty and not te_phish.empty:
            train_max_phish_ts = tr_phish.max()
            test_min_phish_ts = te_phish.min()
            temporal_ok = bool(train_max_phish_ts <= test_min_phish_ts)

    report = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "exact_url_overlap": len(url_overlap),
        "hostname_overlap": len(host_overlap),
        "registered_domain_overlap": len(dom_overlap),
        "temporal_order_ok": temporal_ok,
        "train_max_phishing_ts": str(train_max_phish_ts) if train_max_phish_ts is not None else None,
        "test_min_phishing_ts": str(test_min_phish_ts) if test_min_phish_ts is not None else None,
    }

    assert len(url_overlap) == 0, f"Exact URL leakage detected: {len(url_overlap)} URLs"
    assert len(host_overlap) == 0, f"Hostname leakage detected: {len(host_overlap)} hosts"
    assert temporal_ok, "Temporal leakage detected: test phishing precedes train phishing"
    return report
