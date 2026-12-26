# BankGuard AI — Phishing and Malicious URL Detector for Banks

**Course:** CET433 — Selected Topics in Cyber (Fall 2026)  
**Institution:** Elsewedy University of Technology — Polytechnic of Egypt  
**Instructors:** Dr. Mariam Labib & Eng. Maryam Adel  

## Author
| Name | Student ID | Scope |
|---|---|---|
| Ahmed Mohamed Ibrahim | `230104036` | Sole author — end-to-end design and implementation (data sourcing & zero-leakage pipeline, 33-feature extractor, 6-model & 1D Char-CNN training, cost-optimal thresholding, SHAP explainability, adversarial hardening, Email TF-IDF hybrid, Enterprise Web Console, Chrome Extension, automated tests & documentation) |

---

## Project Overview
Phishing remains a leading attack vector against retail banks, payment apps, and email gateways, and static blocklists only flag a URL after victims have already clicked. **BankGuard AI** scores URLs *before the click* in under 1 ms using 33 deterministic lexical, structural, entropy, and host-level features paired with a cost-calibrated, adversarially hardened LightGBM pipeline and live SHAP explanations.

### Key Results (Held-Out Temporal + Domain-Disjoint Test Set, `n = 4,627`)
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| Logistic Regression (Baseline) | 0.7604 | 0.9184 | 0.8320 | 0.9689 | 0.9185 | 351 | 99 |
| Random Forest (5-fold CV) | 0.8908 | 0.9687 | 0.9281 | 0.9925 | 0.9791 | 144 | 38 |
| XGBoost (5-fold CV) | 0.8969 | 0.9753 | 0.9344 | 0.9945 | 0.9859 | 136 | 30 |
| **LightGBM (5-fold CV Champion)** | **0.9062** | **0.9720** | **0.9379** | **0.9946** | **0.9867** | **122** | **34** |
| MLP Neural Net | 0.9268 | 0.9390 | 0.9328 | 0.9923 | 0.9723 | 90 | 74 |
| **1D Char-CNN (Optional Deep Learning)** | **0.8923** | **0.9835** | **0.9357** | **0.9962** | **0.9905** | **144** | **20** |

* **Stretch Goal — Email-Body TF-IDF Hybrid:** Trained on 14,009 deduplicated real emails (`F1 = 0.9748`, `PR-AUC = 0.9962`), fused with URL risk in `app/templates/index.html`, `app/streamlit_app.py`, and `POST /score-hybrid`.
* **Chrome Extension (Manifest V3):** Load the `extension/` folder in `chrome://extensions` (Developer Mode) while running `python -m app.flask_api` to inspect live browser tabs with SHAP drivers.

* **Cost-Optimal Threshold (`t* = 0.21`, FN = \$250, FP = \$15):** Raises recall to **98.76%** (`FN = 15`), saves **\$296,080** vs. no AI protection (**\$22,955** better than the baseline), and saves **79.9 analyst hours** on the test batch alone.
* **Adversarial Robustness:** Standard LightGBM drops to `60.3%` detection under heavy benign-path padding; **adversarially hardened LightGBM** raises worst-case detection to `83.0%` (mean `96.7%` across 16 attack configurations) while maintaining `98.85%` clean test recall.

---

## Repository Structure
```text
AI_Phishing/
├── app/
│   ├── streamlit_app.py       # Interactive BankGuard AI scanner, batch CSV scorer & analytics
│   └── flask_api.py           # REST API (/health, /score) for gateway integration
├── data/
│   ├── DATA_CARD.md           # Dataset sources, licences, preprocessing & split verification
│   ├── raw/                   # Downloaded public feeds (PhishTank, OpenPhish, Buber, UCI)
│   └── processed/             # Leak-free train.csv (18,512) & test.csv (4,627)
├── models/                    # Saved scikit-learn Pipelines (.joblib)
├── notebooks/
│   └── AI_Phishing_URL_Detector_Colab.ipynb   # Executed end-to-end Colab notebook
├── presentation/
│   └── Project_Presentation_10Min.pptx        # 10-minute defense slides
├── reports/
│   ├── One_Page_Proposal.docx / .pdf          # Executive one-page proposal
│   ├── Final_Project_Report.docx / .pdf       # Full 10–15 page technical & business report
│   ├── figures/                               # EDA, ROC/PR, Cost Curve, SHAP & Evasion plots
│   ├── metrics_summary.json
│   └── analysis_summary.json
├── src/
│   ├── download_data.py       # Reproducible dataset downloader
│   ├── dataset_builder.py     # Deduplication + temporal/domain-disjoint splitting
│   ├── features.py            # 33 deterministic lexical/host URL features + sklearn transformer
│   ├── leakage.py             # Automated URL, hostname & temporal leakage verification
│   ├── train.py               # Baseline + 5-fold CV tuning across 5 models
│   └── evaluate_and_explain.py# Cost threshold, SHAP (global + FN/FP), and evasion hardening
└── tests/
    └── test_pipeline.py       # Automated pytest suite (features, leakage, quality, API, UI)
```

---

## Quickstart
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-download data & re-run full pipeline from scratch
python -m src.download_data
python -m src.dataset_builder
python -m src.train
python -m src.evaluate_and_explain

# 3. Run automated verification tests
python -m pytest -v

# 4. Launch the Flagship Enterprise Web Console + Chrome Extension API (Recommended)
python -m app.flask_api
# Open http://127.0.0.1:5000 in your browser

# 5. Or launch the alternative Streamlit console
python -m streamlit run app/streamlit_app.py
```
