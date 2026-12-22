# Predictive Maintenance of Distribution Transformers (DTs)

**Team:** Team GLIMMER — BIT Sathyamangalam  
**Hackathon:** Odisha Energy Innovation Hackathon 2027  
**Problem Statement:** PROBLEM 4 — Predictive Maintenance of Distribution Transformers (DTs)  
**Stage:** Stage 2 Prototype  
**Current Development Status:** **Phase 9 — Testing & QA (Synthetic Verified; Local Git Initialized, Uncommitted; Real Data Unvalidated)**

> **Notice:** Real-world predictive performance is **unvalidated** until the official hackathon dataset is downloaded locally and processed strictly on the local machine. Synthetic metrics are for pipeline verification only and must **never** be presented as real-world results or used in the hackathon deck or technical note. Phase 10 (Demo Script) has not been started.

---

## Project Objective

Build a reproducible, privacy-preserving, weekly risk-prioritization prototype to support predictive maintenance of distribution transformers over a configurable **30-day prediction horizon** using rolling windows of **7, 30, and 90 days**, aligned with configurable maintenance crew capacity. All alerts are **advisory inspection recommendations only**, never automated crew dispatch.

---

## Phase Tracker

- Phase 0 – Scope: **DONE**
- Phase 1 – Foundation: **DONE**
- Phase 2 – Synthetic Data & Output Contract: **DONE**
- Phase 3 – Local Data Profiling: **DONE** (tool created; official profile pending download)
- Phase 4 – Feature Engineering: **DONE** (synthetic verified)
- Phase 5 – Baseline & Models: **DONE** (synthetic verified)
- Phase 6 – Evaluation & Reproducibility: **DONE** (synthetic verified; real evaluation awaits local official data)
- Phase 7 – Explainability & Risk Bands: **DONE** (synthetic verified; SHAP optional / not installed locally)
- Phase 8 – Streamlit Dashboard: **DONE** (synthetic verified; live browser inspection recommended locally)
- Phase 9 – Testing & QA: **DONE (Synthetic Verified; Real Data Unvalidated)**
- Phases 10–12 (Demo Script, Deck & Technical Note, Final Submission): **TODO**

---

## Testing, QA & Dashboard Launch (Phases 8–9)

### Test Coverage Summary

- `tests/test_integration_workflow.py` — isolated end-to-end synthetic workflow (data → features → training → evaluation → risk bands → 10-column contract → dashboard loader → aggregate charts → crew export), strict output-contract rejection rules, risk-band edge cases & non-finite handling, full Streamlit `AppTest` workflow, failure-handling scenarios (missing/corrupt/empty Parquet, bad trend JSON, missing config, CSV write failure, unsupported mode), and seed-`42` reproducibility.
- `tests/test_security_git.py` — `.gitignore` exclusions (including `outputs/synthetic/` and unignoring `src/models/*.py`), static scan for forbidden external API imports/secrets, empty real directories, zero DT IDs in `results.json`, unmasked export rejection, and `git ls-files` safety check.
- `tests/test_phase6_smoke.py`, `tests/test_phase7_smoke.py`, `tests/test_phase8_smoke.py` — targeted smoke checks for metrics/bootstrap, risk bands/SHAP fallback, contract rules, and dashboard actions.

### Running Tests, Reproduction & Streamlit (Windows PowerShell)

```powershell
# From C:\Users\shank\Downloads\P4

# 1. Check Python & package versions
python --version
pip list

# 2. Run all pytest suites
pytest -v

# 3. Run end-to-end synthetic reproduction (seed=42)
python reproduce.py --mode synthetic

# 4. Launch Streamlit dashboard locally
streamlit run app.py

# 5. Verify Git tracking & exclusions (never commit data or derived outputs)
git status --short
git ls-files
git status --ignored --short
```

### Environment Notes

- Target specification in `requirements.txt` pins **Python 3.12** (3.11 fallback). Current local development environment runs **Python 3.14.3** with newer package versions; `lightgbm` (using explicit `HistGradientBoostingClassifier` fallback) and `shap` (honestly reported as `unavailable`, zero fabricated values) are optional and not installed locally.

---

## Risk Bands, Data Quality & Explainability (Phase 7)

### Risk-Band Methodology (`src/explainability/risk_bands.py`)

Risk classification is strictly configuration-driven (`config.yaml` → `risk_bands.thresholds`) and never tuned on protected test data:

- **`HIGH`**: data-sufficient prediction with `risk_score >= high_min_probability` (synthetic default seeded from the Phase 5 validation-selected threshold).
- **`MEDIUM`**: data-sufficient prediction with `medium_min_probability <= risk_score < high_min_probability`.
- **`LOW`**: data-sufficient prediction with `risk_score < medium_min_probability`.
- **`INSUFFICIENT DATA`**: missing required features, insufficient history (`< min_history_days`), stale telemetry (`> max_data_age_days` when freshness fields exist), excessive missingness (`> max_missing_fraction`), or invalid/non-finite/out-of-range scores.

Missing, stale, short-history, or invalid predictions are **never** classified as `LOW`, and their `risk_score` is stored as **`NaN`** (never disguised as `0.0` zero risk). `src/output_contract.py` strictly rejects `NaN` `risk_score` on `HIGH`, `MEDIUM`, and `LOW` rows while allowing `NaN` exclusively on `INSUFFICIENT DATA`.

### SHAP Explainability (`src/explainability/shap_explainer.py`)

- Optional runtime dependency: uses `shap.TreeExplainer` (tree models) or `shap.LinearExplainer` (logistic regression pipelines) only when `shap` installs and runs cleanly.
- If `shap` is unavailable or fails at runtime, explainability is **honestly recorded as `unavailable`** in `outputs/synthetic/explainability_status.json`, zero SHAP values are fabricated, and the prediction pipeline remains operational.
- Plain-language reason translations cover only confirmed project features, preserve positive vs. negative contribution direction (`associated with higher/lower predicted risk`), and **never claim proven causation** or guaranteed failure prevention.

### Output Contract & Data Freshness

`scripts/generate_predictions.py` generates exactly **10 columns** (`dt_ref`, `prediction_date`, `risk_score`, `risk_band`, `data_flag`, `reason_1`, `reason_2`, `reason_3`, `load_trend_json`, `temp_trend_json`) with masked `DT-XXXX` references. Freshness rules (`max_data_age_days`) apply only when observation-age features exist in the dataset schema. Real-data prediction generation (`--mode real`) remains blocked until `config.yaml` `schema_mapping` is populated locally from the official Data Guide.

---

## Evaluation Workflow & Model Comparison

`evaluate.py` compares three models side by side across `val_seen`, the protected chronological `test_seen` split, and the unseen-transformer `holdout_test` split:

1. **Inspection Baseline** — transparent fixed-interval scheduling, overload, and oil-temperature rules (`src/models/baseline.py`).
2. **Logistic Regression** — `StandardScaler` + balanced `LogisticRegression` (`src/models/logistic_model.py`).
3. **Gradient-Boosted Trees** — `LightGBM` when installed, or explicit `sklearn.ensemble.HistGradientBoostingClassifier` fallback with training-only balanced sample weights (`src/models/boosted_model.py`).

Model selection and alert thresholds (under the weekly crew-visit capacity cap with deterministic tie-breaking `risk_score DESC, dt_ref ASC`) are determined **strictly on `val_seen`** before evaluating `test_seen` and `holdout_test`. Thresholds are never retuned after viewing test results.

### Metric Definitions

- **Recall at 30 days:** `TP / (TP + FN)` over rows with `failure_within_30d == 1` (`None` if zero positives exist).
- **Precision:** `TP / (TP + FP)` over alerted rows (`None` if zero alerts exist).
- **PR-AUC:** Average precision computed on continuous risk scores over eligible finite-score rows (`None` if split lacks both classes).
- **False alarms per 100 DTs:** `(FP / unique_dts_in_split) * 100` (consistent counting unit across all models).
- **Median warning lead time (days):** Median of `(failure_date - earliest_qualifying_alert_date)` in days for alerts inside `[failure_date - 30d, failure_date)`. Failures without a valid prior qualifying alert are excluded and counted separately.
- **Target check:** Reports honestly whether the target `+20` percentage-point recall improvement over the baseline is achieved on `test_seen` and `holdout_test`.

### DT-Level Bootstrap Confidence Intervals

- Performed at the **distribution transformer cluster level** (resampling unique `dt_ref` identifiers with replacement) to preserve within-DT correlation across weekly observations.
- Uses **1,000 replicates** with fixed random seed **`42`** and reports 95% percentile confidence intervals (`2.5th`–`97.5th`).
- Samples where a metric is undefined (e.g., zero positive cases or zero alerts) are excluded from that metric's CI rather than replaced with misleading zeros.

---

## Leakage Prevention

- Strict half-open historical intervals `[T - W, T)` (`W ∈ {7, 30, 90}` days) exclude same-day and future observations.
- Forward 30-day labels `(T, T + 30d]` live separately from features; incomplete trailing horizons are excluded.
- Chronological splits enforce a **>30-day embargo** between `train`, `val`, and `test` windows with zero label-horizon overlap.
- A deterministic **whole-transformer holdout** (`20%` of DTs) is excluded from `train_seen`.
- Imputation and scaling are fitted strictly on `train_seen` only.

---

## Reproducibility & Windows PowerShell Commands

```powershell
# 1. Run end-to-end synthetic reproduction (seed=42)
python reproduce.py --mode synthetic

# 2. Run synthetic evaluation only (after Phase 4 & 5)
python evaluate.py --mode synthetic

# 3. Run real-data evaluation / reproduction locally (ONLY after official data
#    is placed in data/real/ and schema_mapping is configured locally)
python evaluate.py --mode real --config config.yaml
python reproduce.py --mode real --config config.yaml

# 4. Run Phase 6 smoke tests
pytest tests/test_phase6_smoke.py -v
```

Synthetic outputs are written strictly under `outputs/synthetic/` (`results.json` and `charts/*.png`). Real-data outputs belong strictly under gitignored `outputs/real/`. Never mix synthetic and real outputs.

---

## Data Privacy & Security Rules

1. The official hackathon dataset is **not** downloaded or stored in this repository.
2. Never upload, transmit, or share challenge data, sample rows, or real-data metrics with external AI services or APIs.
3. Never commit `data/`, `outputs/real/`, `models/`, `*.csv`, `*.parquet`, `*.xlsx`, `*.joblib`, or `*.pkl` to Git.
4. Keep `config.yaml` `schema_mapping` empty until populated locally from the official Data Guide.
5. Scrub data values and sensitive paths from any traceback before sharing errors externally.
