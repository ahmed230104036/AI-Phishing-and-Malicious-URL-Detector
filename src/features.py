"""Deterministic lexical, structural, and host-level URL feature extraction.

All features are computed purely from a single URL string without consulting
corpus-level statistics, guaranteeing zero train/test data leakage and sub-millisecond
inference latency in production banking / email-gateway deployments.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin

# Offline Public Suffix List extractor (no runtime network calls)
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=None)

# Curated domain-knowledge lists (public threat intelligence categories)
SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "update",
    "secure",
    "account",
    "bank",
    "paypal",
    "confirm",
    "wallet",
    "webscr",
    "billing",
    "support",
    "unlock",
    "auth",
    "credential",
    "password",
    "recover",
    "suspend",
    "alert",
)

TARGET_BRANDS = (
    "paypal",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "hsbc",
    "barclays",
    "santander",
    "allegro",
    "microsoft",
    "office365",
    "apple",
    "icloud",
    "amazon",
    "netflix",
    "dhl",
    "fedex",
    "usps",
    "binance",
    "coinbase",
)

HIGH_ABUSE_TLDS = {
    "cfd",
    "xyz",
    "top",
    "gq",
    "tk",
    "ml",
    "ga",
    "cf",
    "click",
    "icu",
    "buzz",
    "shop",
    "online",
    "site",
    "live",
    "club",
    "vip",
    "work",
    "cyou",
    "sbs",
    "mom",
    "lol",
    "rest",
    "bar",
    "info",
    "ru",
    "cc",
    "pw",
}

URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rb.gy",
    "shorturl.at",
    "tiny.cc",
    "rebrand.ly",
    "s.id",
}

FREE_HOSTING_SUFFIXES = (
    "workers.dev",
    "pages.dev",
    "github.io",
    "vercel.app",
    "netlify.app",
    "blogspot.com",
    "weebly.com",
    "wixsite.com",
    "000webhostapp.com",
    "firebaseapp.com",
    "web.app",
    "duckdns.org",
    "ngrok.io",
    "ngrok-free.app",
    "herokuapp.com",
    "glitch.me",
    "r2.dev",
    "mybluehost.me",
)

IPV4_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
HEX_IP_PATTERN = re.compile(r"^0x[0-9a-fA-F]+$")
PCT_HEX_PATTERN = re.compile(r"%[0-9a-fA-F]{2}")
TOKEN_SPLIT_PATTERN = re.compile(r"[^a-zA-Z0-9]+")


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def normalize_url(url: str) -> str:
    """Ensure a URL has a scheme and stripped whitespace for consistent parsing."""
    raw = str(url).strip()
    if not raw:
        return "http://invalid.local"
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        return f"http://{raw}"
    return raw


def extract_url_features(url: str) -> dict[str, float]:
    """Extract 30 deterministic lexical, structural, and host features from one URL."""
    norm = normalize_url(url)
    parsed = urlparse(norm)
    lower_url = norm.lower()

    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    ext = _TLD_EXTRACTOR(norm)
    domain = (ext.domain or "").lower()
    suffix = (ext.suffix or "").lower()
    subdomain = (ext.subdomain or "").lower()
    reg_domain = f"{domain}.{suffix}" if suffix else domain

    url_len = len(norm)
    host_len = len(hostname)
    path_len = len(path)
    query_len = len(query)
    tld_len = len(suffix)

    num_digits = sum(c.isdigit() for c in norm)
    num_letters = sum(c.isalpha() for c in norm)
    num_special = max(0, url_len - num_digits - num_letters)

    host_digits = sum(c.isdigit() for c in hostname)
    tokens = [t for t in TOKEN_SPLIT_PATTERN.split(norm) if t]
    longest_token = max((len(t) for t in tokens), default=0)

    subdomain_parts = [p for p in subdomain.split(".") if p and p != "www"]
    subdomain_count = len(subdomain_parts)

    has_ip = int(bool(IPV4_PATTERN.match(hostname) or HEX_IP_PATTERN.match(hostname)))
    has_port = int(parsed.port is not None)
    is_https = int(parsed.scheme.lower() == "https")
    has_punycode = int("xn--" in hostname)
    is_shortener = int(reg_domain in URL_SHORTENERS)
    is_free_host = int(
        any(reg_domain == s or hostname.endswith("." + s) for s in FREE_HOSTING_SUFFIXES)
    )
    tld_top = suffix.split(".")[-1] if suffix else ""
    is_high_abuse_tld = int(tld_top in HIGH_ABUSE_TLDS)

    suspicious_kw_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url)

    # Brand impersonation: target brand appears in subdomain or path, NOT as main domain
    sub_and_path = f"{subdomain}.{path.lower()}.{query.lower()}"
    brand_impersonation = int(
        any(b in sub_and_path and b not in domain for b in TARGET_BRANDS)
    )

    # Double-slash redirect trick after protocol
    after_scheme = norm.split("://", 1)[-1]
    has_double_slash_path = int("//" in after_scheme)

    return {
        "url_length": float(url_len),
        "hostname_length": float(host_len),
        "path_length": float(path_len),
        "query_length": float(query_len),
        "tld_length": float(tld_len),
        "longest_token_length": float(longest_token),
        "num_dots": float(norm.count(".")),
        "num_hyphens": float(norm.count("-")),
        "num_underscores": float(norm.count("_")),
        "num_slashes": float(norm.count("/")),
        "num_question_marks": float(norm.count("?")),
        "num_equals": float(norm.count("=")),
        "num_ampersands": float(norm.count("&")),
        "num_at_symbols": float(norm.count("@")),
        "num_percent_encodings": float(len(PCT_HEX_PATTERN.findall(norm))),
        "num_digits": float(num_digits),
        "digit_ratio": float(num_digits / max(url_len, 1)),
        "host_digit_ratio": float(host_digits / max(host_len, 1)),
        "special_char_ratio": float(num_special / max(url_len, 1)),
        "url_entropy": float(shannon_entropy(norm)),
        "hostname_entropy": float(shannon_entropy(hostname)),
        "path_entropy": float(shannon_entropy(path)),
        "subdomain_count": float(subdomain_count),
        "has_ip_address": float(has_ip),
        "has_port": float(has_port),
        "is_https": float(is_https),
        "has_punycode": float(has_punycode),
        "is_shortener": float(is_shortener),
        "is_free_hosting": float(is_free_host),
        "is_high_abuse_tld": float(is_high_abuse_tld),
        "suspicious_keyword_count": float(suspicious_kw_count),
        "brand_in_subdomain_or_path": float(brand_impersonation),
        "has_double_slash_redirect": float(has_double_slash_path),
    }


FEATURE_NAMES: list[str] = list(extract_url_features("https://example.com").keys())


def extract_features_df(urls: Iterable[str]) -> pd.DataFrame:
    """Vector-friendly batch conversion of URL strings into a feature DataFrame."""
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def get_registered_domain(url: str) -> str:
    """Return lowercase `domain.suffix` for grouping and leakage verification."""
    ext = _TLD_EXTRACTOR(normalize_url(url))
    if ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or "unknown").lower()


def get_hostname(url: str) -> str:
    """Return lowercase hostname for strict deduplication and overlap checks."""
    return (urlparse(normalize_url(url)).hostname or "unknown").lower()


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn Pipeline transformer converting raw URLs to numeric features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            urls = X.iloc[:, 0].tolist()
        elif isinstance(X, pd.Series):
            urls = X.tolist()
        else:
            urls = list(X)
        return extract_features_df(urls).to_numpy(dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)
