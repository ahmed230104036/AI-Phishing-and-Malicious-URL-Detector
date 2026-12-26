# Dataset Card — BankGuard AI URL Corpus

## 1. Public Sources & Licences
All data used in this project comes strictly from public, permitted, or anonymized academic/threat-intelligence sources. No unauthorized network capture or active scanning was performed.

| Source | Class | URL / Citation | Licence / Usage Terms |
|---|---|---|---|
| **PhishTank Verified Online Feed** | Phishing (`1`) | `http://data.phishtank.com/data/online-valid.csv` | Free for non-commercial & academic research with attribution |
| **OpenPhish Community Feed** | Phishing (`1`) | `https://openphish.com/feed.txt` | Free public community feed for research/non-commercial use |
| **Buber Legitimate URL Corpus** | Benign (`0`) | `https://github.com/ebubekirbbr/pdd` (Buber et al.) | Open academic research repository |
| **UCI PhiUSIIL Phishing URL Dataset** | Benign (`0`) | UCI Machine Learning Repository ID 967 (Prasad & Chandra, 2024) | **CC BY 4.0** |

## 2. Cleaning, Deduplication & Leakage Prevention
1. **Normalization & Deduplication:** All URLs are whitespace-trimmed, normalized with a valid scheme, and deduplicated by exact URL and hostname (`hostname`).
2. **Campaign Capping:** Phishing URLs are capped at **4 URLs per registered domain** (`reg_domain`), and Buber legitimate URLs at **3 URLs per registered domain**, preventing memorization of single campaigns.
3. **Zero Cross-Class Domain Overlap:** Any registered domain appearing in the phishing corpus is excluded from the benign pool.
4. **Split Before Fit:**
   - **Phishing URLs (`label=1`):** Sorted chronologically by `submission_time` (`2024–2026`). Oldest `80%` (`4,848`) are placed in `train.csv` (up to `2026-11-23 18:42 UTC`); newest `20%` (`1,213`, including live OpenPhish URLs) are placed in `test.csv` (from `2026-11-23 18:51 UTC` onward).
   - **Benign URLs (`label=0`):** Split `80%` / `20%` **disjointly by registered domain** (`13,664` train / `3,414` test).
5. **Automated Leakage Check (`src/leakage.py`):**
   - Exact URL overlap: **0**
   - Hostname overlap: **0**
   - Temporal order respected: **True**
