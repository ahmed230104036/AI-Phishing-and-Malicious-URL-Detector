"""Build a clean, deduplicated, leak-free phishing & benign URL dataset.

Combines:
- PhishTank verified phishing feed (with submission_time for temporal splitting)
- OpenPhish public community feed (live recent phishing URLs)
- Buber legitimate URL corpus (full-path benign URLs)
- UCI PhiUSIIL benign URLs (modern HTTPS domains)

Enforces:
- URL & hostname deduplication
- Maximum URLs per registered domain (prevents single-campaign memorization)
- Chronological train/test split for phishing URLs + domain-disjoint split for benign URLs
- Zero hostname overlap between train and test splits
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import get_hostname, get_registered_domain, normalize_url
from src.leakage import run_leakage_checks

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_phishing_urls(max_per_domain: int = 4, target_phish: int = 8000) -> pd.DataFrame:
    """Load, deduplicate, and cap PhishTank + OpenPhish URLs."""
    pt = pd.read_csv(RAW_DIR / "phishtank_verified.csv")
    pt = pt[["url", "submission_time", "target"]].copy()
    pt["source"] = "PhishTank"
    pt["timestamp"] = pd.to_datetime(pt["submission_time"], errors="coerce", utc=True)
    pt = pt.dropna(subset=["url", "timestamp"])

    with open(RAW_DIR / "openphish_feed.txt", encoding="utf-8") as f:
        op_urls = [line.strip() for line in f if line.strip()]
    op = pd.DataFrame(
        {
            "url": op_urls,
            "timestamp": pd.Timestamp("2026-12-06T12:00:00Z"),
            "target": "OpenPhish_Feed",
            "source": "OpenPhish",
        }
    )

    phish = pd.concat([pt[["url", "timestamp", "target", "source"]], op], ignore_index=True)
    phish["url"] = phish["url"].astype(str).apply(normalize_url)
    phish = phish.drop_duplicates(subset=["url"]).copy()
    phish["hostname"] = phish["url"].apply(get_hostname)
    phish["reg_domain"] = phish["url"].apply(get_registered_domain)

    # Sort chronologically so oldest go to train and newest to test; cap per hostname & domain
    phish = phish.sort_values("timestamp").reset_index(drop=True)
    phish = phish.drop_duplicates(subset=["hostname"], keep="first")
    phish["dom_rank"] = phish.groupby("reg_domain").cumcount()
    phish = phish[phish["dom_rank"] < max_per_domain].drop(columns=["dom_rank"])

    # Keep most recent `target_phish` entries so dataset stays modern (2023-2026)
    if len(phish) > target_phish:
        phish = phish.tail(target_phish).reset_index(drop=True)

    phish["label"] = 1
    return phish[["url", "label", "source", "timestamp", "target", "hostname", "reg_domain"]]


def load_benign_urls(
    phish_domains: set[str],
    n_buber_https: int = 10500,
    n_buber_http: int = 4500,
    n_uci_benign: int = 9000,
) -> pd.DataFrame:
    """Load, balance HTTP/HTTPS & path diversity, and deduplicate benign URLs."""
    rng = np.random.default_rng(SEED)

    with open(RAW_DIR / "buber_legitimate_36400.json", encoding="utf-8") as f:
        buber_raw = json.load(f)

    buber = pd.DataFrame({"url": [normalize_url(u) for u in buber_raw]})
    buber = buber.drop_duplicates(subset=["url"]).copy()
    buber["reg_domain"] = buber["url"].apply(get_registered_domain)
    buber["hostname"] = buber["url"].apply(get_hostname)
    buber = buber[~buber["reg_domain"].isin(phish_domains)].copy()
    # Cap at 3 URLs per domain for broad diversity
    buber["dom_rank"] = buber.groupby("reg_domain").cumcount()
    buber = buber[buber["dom_rank"] < 3].drop(columns=["dom_rank"])
    buber = buber.drop_duplicates(subset=["hostname"])

    buber_https = buber[buber["url"].str.startswith("https://")]
    buber_http = buber[buber["url"].str.startswith("http://")]

    b_https_sample = buber_https.sample(
        n=min(n_buber_https, len(buber_https)), random_state=SEED
    ).copy()
    b_http_sample = buber_http.sample(
        n=min(n_buber_http, len(buber_http)), random_state=SEED
    ).copy()
    b_sample = pd.concat([b_https_sample, b_http_sample], ignore_index=True)
    b_sample["source"] = "Buber_Legitimate"

    uci = pd.read_csv(
        RAW_DIR / "uci_phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv",
        usecols=["URL", "label"],
    )
    uci_ben = uci[uci["label"] == 1][["URL"]].rename(columns={"URL": "url"}).copy()
    uci_ben["url"] = uci_ben["url"].astype(str).apply(normalize_url)
    uci_ben = uci_ben.drop_duplicates(subset=["url"])
    uci_ben["reg_domain"] = uci_ben["url"].apply(get_registered_domain)
    uci_ben["hostname"] = uci_ben["url"].apply(get_hostname)

    used_domains = phish_domains | set(b_sample["reg_domain"])
    uci_ben = uci_ben[~uci_ben["reg_domain"].isin(used_domains)]
    uci_ben = uci_ben.drop_duplicates(subset=["hostname"])
    uci_sample = uci_ben.sample(
        n=min(n_uci_benign, len(uci_ben)), random_state=SEED
    ).copy()
    uci_sample["source"] = "UCI_PhiUSIIL_Benign"

    benign = pd.concat([b_sample, uci_sample], ignore_index=True)
    benign["label"] = 0
    benign["timestamp"] = pd.NaT
    benign["target"] = "Benign"
    return benign[["url", "label", "source", "timestamp", "target", "hostname", "reg_domain"]]


def build_and_split(test_ratio: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build clean dataset and split chronologically (phish) & by domain group (benign)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    phish = load_phishing_urls()
    phish_domains = set(phish["reg_domain"])
    benign = load_benign_urls(phish_domains=phish_domains)

    # Temporal split for phishing URLs (oldest 80% -> train, newest 20% -> test)
    phish = phish.sort_values("timestamp").reset_index(drop=True)
    cut_idx = int(len(phish) * (1.0 - test_ratio))
    phish_train = phish.iloc[:cut_idx].copy()
    phish_test = phish.iloc[cut_idx:].copy()

    # Domain-disjoint split for benign URLs
    rng = np.random.default_rng(SEED)
    ben_domains = benign["reg_domain"].unique()
    rng.shuffle(ben_domains)
    ben_cut = int(len(ben_domains) * (1.0 - test_ratio))
    train_ben_doms = set(ben_domains[:ben_cut])
    ben_train = benign[benign["reg_domain"].isin(train_ben_doms)].copy()
    ben_test = benign[~benign["reg_domain"].isin(train_ben_doms)].copy()

    train_df = pd.concat([phish_train, ben_train], ignore_index=True)
    test_df = pd.concat([phish_test, ben_test], ignore_index=True)

    # Shuffle rows deterministically inside each split
    train_df = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    test_df = test_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Verify zero leakage
    leakage_report = run_leakage_checks(train_df, test_df)
    print("Leakage check passed:", leakage_report)

    full_df = pd.concat(
        [train_df.assign(split="train"), test_df.assign(split="test")],
        ignore_index=True,
    )
    full_df.to_csv(PROCESSED_DIR / "urls_clean.csv", index=False)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(
        f"Saved processed datasets: train={len(train_df):,} "
        f"(phish={(train_df['label']==1).mean():.2%}), "
        f"test={len(test_df):,} (phish={(test_df['label']==1).mean():.2%})"
    )
    return train_df, test_df


if __name__ == "__main__":
    build_and_split()
