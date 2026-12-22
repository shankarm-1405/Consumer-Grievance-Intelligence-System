# Predictive Maintenance of Distribution Transformers (DTs)

> **Team GLIMMER · BIT Sathyamangalam**  
> **Odisha Energy Innovation Hackathon 2027 — Problem 4 (Stage 2 Prototype)**

A reproducible, privacy-preserving, local-first predictive maintenance prototype for weekly distribution transformer risk prioritization over a **30-day forward failure horizon** using rolling **7-, 30-, and 90-day** historical windows. All recommendations and dashboard review decisions are **advisory only** — the system never dispatches or schedules maintenance crews automatically.

> **Important Status Notice:** Official challenge data is **not** included in this repository, and **real-world predictive performance is unvalidated**. All automated pipeline runs and dashboard demonstrations completed so far use **100% artificial synthetic data** strictly for engineering verification. Synthetic results must never be presented as real-world performance.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Statement & Objectives](#2-problem-statement--objectives)
3. [Team & Hackathon Details](#3-team--hackathon-details)
4. [Key Features & Dashboard Functionality](#4-key-features--dashboard-functionality)
5. [Technology Stack & Dependencies](#5-technology-stack--dependencies)
6. [Project Structure](#6-project-structure)
7. [Installation Instructions (Windows PowerShell)](#7-installation-instructions-windows-powershell)
8. [Configuration (`config.yaml`)](#8-configuration-configyaml)
9. [Running the Streamlit Dashboard](#9-running-the-streamlit-dashboard)
10. [Running Tests & Reproducing Synthetic Results](#10-running-tests--reproducing-synthetic-results)
11. [Model Development & Evaluation Methodology](#11-model-development--evaluation-methodology)
12. [Risk Categories, Data Quality & Output Contract](#12-risk-categories-data-quality--output-contract)
13. [Explainability & Limitations](#13-explainability--limitations)
14. [Privacy & Security Precautions](#14-privacy--security-precautions)
15. [Implementation Status & Remaining Work](#15-implementation-status--remaining-work)
16. [Known Limitations & Future Improvements](#16-known-limitations--future-improvements)

---

## 1. Overview

Electricity distribution utilities face unplanned distribution transformer failures caused by sustained overloading, elevated operating temperatures, voltage deviations, oil degradation, and recurring faults. This prototype turns historical operating logs and event records into a weekly, leakage-safe, **capacity-aware inspection queue** paired with a local **Streamlit** dashboard.

### Design Principles

- **Local-first & privacy-preserving:** Zero external API calls, cloud databases, or data uploads.
- **Strict synthetic vs. real isolation:** Synthetic and real-data directories, model artifacts, decision logs, and dashboard modes never mix or fall back silently.
- **Leakage-safe ML engineering:** Half-open `[T - W, T)` feature windows, separate `(T, T + 30d]` labels, `>30`-day chronological embargoes, whole-transformer holdouts, and training-only imputation.
- **Honest uncertainty:** Missing, stale, or short-history telemetry is flagged as `INSUFFICIENT DATA` with `risk_score = NaN` (never disguised as `0.0` or `LOW` risk), and unavailable optional libraries (e.g., `shap`) are reported transparently rather than fabricated.
- **Shared 10-column contract:** Both synthetic and future real-data pipelines feed the dashboard through one strictly validated Parquet schema (`src/output_contract.py`).

---

## 2. Problem Statement & Objectives

- **Problem:** **PROBLEM 4 — Predictive Maintenance of Distribution Transformers (DTs)**
- **Objective:** Prioritize high-risk distribution transformers weekly for preventive inspection within a configurable **30-day failure horizon** and **weekly crew inspection capacity**, reducing unplanned outages while avoiding false-alarm overload and maintaining strict data privacy.

---

## 3. Team & Hackathon Details

| Field | Details |
| :--- | :--- |
| **Team** | Team GLIMMER |
| **Institution** | BIT Sathyamangalam |
| **Hackathon** | Odisha Energy Innovation Hackathon 2027 |
| **Problem ID** | PROBLEM 4 — Predictive Maintenance of Distribution Transformers (DTs) |
| **Stage** | Stage 2 Prototype |
| **Reproducibility Seed** | `42` |

---

## 4. Key Features & Dashboard Functionality

### End-to-End Pipeline Capabilities

- **Synthetic Data Generator (`scripts/generate_synthetic.py`):** Generates reproducible artificial registry, daily observations, fault/repair/failure event logs, and 30-day forward labels for 40 masked transformers (`DT-0001`–`DT-0040`), including deliberate missing-data, stale-telemetry, and short-history edge cases.
- **Local Data Profiler (`scripts/data_profile.py`):** Privacy-safe CLI profiler supporting CSV, Parquet, and Excel (`.xlsx`) that prints aggregate-only statistics directly to the terminal (never prints raw rows and never writes profiling files to disk).
- **Config-Driven Schema Adapter (`src/preprocessing/schema_adapter.py`):** Separates the internal synthetic schema from the official `config.yaml` `schema_mapping` and refuses real-data execution while mappings remain empty.
- **Leakage-Safe Features & Splits (`scripts/build_features.py`):** Builds weekly rolling `7/30/90`-day features, separate 30-day forward labels, chronological train/validation/test splits with `>30`-day embargoes, a deterministic `20%` whole-DT holdout, and `train_seen`-only imputation with `__is_missing` indicators.
- **Baseline & ML Candidates (`scripts/train_models.py`):** Runs a transparent rule-based inspection baseline, balanced `LogisticRegression`, and gradient-boosted trees (`LightGBM` when available, or explicit `HistGradientBoostingClassifier` fallback), selecting the best ML model and weekly capacity-constrained alert threshold strictly on `val_seen`.
- **Evaluation & Reproducibility (`evaluate.py`, `reproduce.py`):** Compares all three models across `val_seen`, `test_seen`, and `holdout_test` with paired DT-level 95% bootstrap confidence intervals (`1,000` replicates, seed `42`) and aggregate-only Matplotlib PNG charts.
- **Risk Bands & Optional SHAP (`scripts/generate_predictions.py`):** Applies config-driven 4-band classification (`HIGH`, `MEDIUM`, `LOW`, `INSUFFICIENT DATA`), optional SHAP attribution (`TreeExplainer` / `LinearExplainer`), masked `DT-XXXX` references, and strict 10-column Parquet validation.

### Streamlit Dashboard (`app.py`)

Built with the Team GLIMMER palette (`#161616` Obsidian, `#F2F1ED` Pearl, `#0F3D3A` Deep Green, `#F5DABE` Cream, `#8A2BE2` Accent Purple) and three functional screens:

| Screen | Functionality |
| :--- | :--- |
| **1. Weekly Risk Queue** | Prediction date selector, risk-band multiselect, masked `DT-XXXX` search, sorting, KPI strip, scored assets table (`HIGH` / `MEDIUM` / `LOW`), visually separated `INSUFFICIENT DATA` section (`Unavailable`, never `0.0`), and direct **Open DT Detail →** navigation. |
| **2. DT Detail** | Masked DT KPIs, color-coded risk badge, top 3 supported explanations (with honest SHAP availability note), Plotly **Load** and **Oil Temperature** trend charts (safe JSON parsing; missing readings stay honest gaps), local **Approve inspection** / **Reject inspection** advisory logging (`Reject` requires a written reason; duplicates prevented; atomic CSV write), and review history table. |
| **3. Portfolio Summary** | Scope selector (single week or all weeks), aggregate KPIs (total scored, band counts, data coverage %, last refresh timestamp), 3 aggregate-only Plotly charts (zero DT IDs), and **Export Monday crew list** CSV download containing **only** eligible `HIGH` and `MEDIUM` recommendations stamped `ADVISORY INSPECTION LIST – REQUIRES ENGINEER REVIEW`. |

- **Explicit Source Selector:** Toggle between **Synthetic Demo** and **Real Local Data** (never falls back silently). Synthetic mode displays a permanent banner (`SYNTHETIC DEMO DATA – NOT REAL-WORLD PERFORMANCE`) on every screen.
- **Refresh Button:** Clears short-TTL cache (`ttl=60`) and reloads the active prediction Parquet file immediately.

---

## 5. Technology Stack & Dependencies

Target versions pinned in [`requirements.txt`](requirements.txt) for **Python 3.12 (Windows 64-bit, Python 3.11 fallback)** — no React, FastAPI, Docker, database server, or login layer:

| Package | Pinned Version (`requirements.txt`) | Role | Status / Fallback |
| :--- | :--- | :--- | :--- |
| `streamlit` | `1.45.1` | Interactive local dashboard | Required |
| `plotly` | `6.0.1` | Interactive trend & aggregate charts | Required |
| `numpy` | `2.1.3` | Numerical computation | Required |
| `pandas` | `2.2.3` | Tabular data processing | Required |
| `pyarrow` | `19.0.1` | Parquet I/O & schema inspection | Required |
| `scikit-learn` | `1.6.1` | Logistic Regression, `HistGradientBoostingClassifier`, metrics | Required |
| `joblib` | `1.4.2` | Local model/preprocessor serialization | Required |
| `PyYAML` | `6.0.2` | `config.yaml` loading | Required |
| `pytest` | `8.3.5` | Automated QA & smoke test suite | Required for tests |
| `lightgbm` | `4.6.0` | Preferred gradient-boosting backend | **Optional** — explicit fallback to `sklearn.ensemble.HistGradientBoostingClassifier` |
| `shap` | `0.47.2` | Local model explainability | **Optional** — honestly recorded as `unavailable` if missing/incompatible |

> **Local Environment Note:** The pinned versions in `requirements.txt` target **Python 3.12 / 3.11** and have **not** been runtime-tested in a Python 3.12 virtual environment on the development machine. Automated tests and pipelines were executed locally on **Python 3.14.3** (with newer installed versions and without `lightgbm` or `shap`). On **Python 3.15.3**, `PyYAML==6.0.2` lacks a pre-built `cp315` Windows wheel; installing `PyYAML==6.0.5` (`--only-binary=:all:`) and `plotly==6.0.1` allowed `python -m streamlit run app.py` to launch cleanly. Reading Excel (`.xlsx`) files in `scripts/data_profile.py` also requires `openpyxl`, which is not pinned in `requirements.txt`.

---

## 6. Project Structure

```text
P4/
├── app.py                        # Streamlit dashboard entry point (3 screens)
├── config.yaml                   # Central config (schema_mapping left empty)
├── evaluate.py                   # Phase 6 evaluation, DT bootstrap CIs & aggregate charts
├── reproduce.py                  # End-to-end synthetic reproduction orchestrator
├── requirements.txt              # Pinned Python 3.12 dependency specification
├── .gitignore                    # Strict data, output, model, cache & CSV exclusions
├── README.md                     # Project documentation
│
├── docs/
│   ├── feature_engineering.md    # Leakage-prevention, windows & split design
│   └── model_training.md         # Baseline, ML models, selection & capacity policy
│
├── scripts/
│   ├── generate_synthetic.py     # Generate Phase 2 synthetic Parquet source files
│   ├── data_profile.py           # Local-only, privacy-safe CLI profiler
│   ├── build_features.py         # Build weekly features, separate labels & splits
│   ├── train_models.py           # Train baseline + ML candidates (validation-only selection)
│   └── generate_predictions.py   # Classify risk bands, optional SHAP & save 10-col contract
│
├── src/
│   ├── __init__.py
│   ├── output_contract.py        # Shared 10-column prediction schema & strict validator
│   ├── synthetic_generator.py    # Seed-42 synthetic data & demo rule scorer
│   ├── theme.py                  # Palette constants, risk badge styles & Streamlit CSS
│   ├── ingestion/
│   │   └── __init__.py           # Reserved package placeholder
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── schema_adapter.py     # Config-driven schema isolation (synthetic vs. official)
│   │   ├── time_split.py         # Chronological >30d-embargo splits + whole-DT holdout
│   │   └── preprocessor.py       # Train-only imputation + __is_missing indicators
│   ├── features/
│   │   ├── __init__.py
│   │   ├── feature_builder.py    # Strict [T - W, T) load/temp/volt/oil/fault/repair features
│   │   └── label_builder.py      # Separate (T, T + 30d] forward failure label builder
│   ├── models/
│   │   ├── __init__.py
│   │   ├── dataset_builder.py    # Train/val-only builder rejecting leakage-prone columns
│   │   ├── baseline.py           # Fixed-interval + overload + oil-temp rule reference
│   │   ├── logistic_model.py     # StandardScaler + balanced LogisticRegression
│   │   ├── boosted_model.py      # LightGBM or explicit HistGradientBoosting fallback
│   │   ├── model_selection.py    # Validation-only ML selection (Recall@K, PR-AUC, Precision@K)
│   │   └── alert_threshold.py    # Validation-only weekly crew-capacity cutoff tuner
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py            # Metrics, paired DT-level bootstrap CIs & PNG charts
│   ├── explainability/
│   │   ├── __init__.py
│   │   ├── risk_bands.py         # Config-driven 4-band classifier & data-quality checks
│   │   └── shap_explainer.py     # Optional SHAP wrapper with honest unavailability status
│   └── dashboard/
│       ├── __init__.py
│       ├── data_loader.py        # Mode-isolated, contract-validated Parquet loader
│       ├── actions.py            # Atomic local CSV review log & Monday crew CSV export
│       ├── components.py         # Banner, KPIs, badges, safe trend parser & Plotly figures
│       └── screens.py            # Weekly Risk Queue, DT Detail & Portfolio Summary
│
├── tests/
│   ├── test_phase6_smoke.py      # Metrics, bootstrap, capacity tie-break & real gate tests
│   ├── test_phase7_smoke.py      # Risk bands, NaN safety, SHAP fallback & contract tests
│   ├── test_phase8_smoke.py      # Loader, actions, CSV export & Streamlit AppTest checks
│   ├── test_integration_workflow.py  # Isolated end-to-end QA, failure & reproducibility tests
│   └── test_security_git.py      # .gitignore, secret/API scan, masking & Git safety tests
│
├── data/                         # Gitignored (local only): synthetic/ and real/
├── outputs/                      # Gitignored (local only): synthetic/ and real/
└── models/                       # Gitignored (local only): serialized .joblib artifacts
```

> Note: `data/`, `outputs/`, and `models/` are excluded from Git and created locally when you run the scripts. `src/models/*.py` remains tracked via explicit negation rules in `.gitignore`.

---

## 7. Installation Instructions (Windows PowerShell)

```powershell
# 1. Clone the repository and enter the project folder
git clone https://github.com/shankarm-1405/Consumer-Grievance-Intelligence-System.git
cd Consumer-Grievance-Intelligence-System

# 2. Recommended: create and activate a Python 3.12 virtual environment
#    (replace -3.12 with -3.11 if using Python 3.11 fallback)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools and install pinned dependencies
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

- **Optional packages:** If `lightgbm` or `shap` fail to install on Windows (missing wheel or compiler toolchain), comment out those two lines in `requirements.txt` and install the core dependencies. The pipeline automatically uses the explicit `HistGradientBoostingClassifier` fallback and records SHAP as `unavailable`.
- **Excel profiling support (optional):** To profile `.xlsx` files with `scripts/data_profile.py`, install `openpyxl` in your active environment.

---

## 8. Configuration (`config.yaml`)

All operational settings live in [`config.yaml`](config.yaml) with **no assumed official dataset column names**:

| Section | Key Settings | Notes |
| :--- | :--- | :--- |
| `reproducibility` | `random_seed: 42` | Fixed seed across synthesis, splits, training, and bootstrap CIs. |
| `prediction` | `prediction_horizon_days: 30`, `prediction_frequency: weekly`, `feature_windows_days: [7, 30, 90]` | Defines forward label horizon and rolling lookback windows. |
| `risk_bands` | `high_min_probability: 0.413188`, `medium_min_probability: 0.25`, `min_history_days: 30`, `max_missing_fraction: 0.35`, `max_data_age_days: 14` | `HIGH` threshold is seeded from the Phase 5 validation-selected synthetic threshold; remaining values are synthetic demo defaults to recalibrate locally on official data. |
| `explainability` | `shap_enabled: true`, `max_reasons: 3`, `random_seed: 42` | Gracefully records `unavailable` if `shap` is not installed. |
| `operations.crew_capacity` | `crews_available: 1`, `inspections_per_crew_per_week: 5`, `total_weekly_capacity: 5` | Synthetic demonstration assumption — replace with real staffing capacity locally. |
| `baseline` | `fixed_interval_days: 90`, `overload_ratio_threshold: 0.90`, `oil_temp_warning_c: 80.0`, `weights` | Synthetic demonstration reference defaults — not validated utility engineering standards. |
| `paths` | `data_mode: "synthetic"`, `inputs`, `outputs`, `models_dir` | Keeps `synthetic` and `real` directories strictly separate. |
| `schema_mapping` | `{}` *(intentionally empty)* | Populate locally **only** after reviewing the official Data Guide. Real-data CLI modes refuse to run while this is empty. |

---

## 9. Running the Streamlit Dashboard

From the project root (`C:\Users\shank\Downloads\P4`):

```powershell
# Generate the synthetic prediction file first (if outputs/synthetic/dt_predictions.parquet does not exist)
python scripts/generate_synthetic.py
python scripts/build_features.py --mode synthetic
python scripts/train_models.py --mode synthetic
python scripts/generate_predictions.py --mode synthetic

# Launch the dashboard locally
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). The dashboard defaults to **Synthetic Demo** mode and displays the permanent warning banner on every screen. **Real Local Data** mode stays locked until `config.yaml` `schema_mapping` is populated locally and `outputs/real/dt_predictions.parquet` exists.

---

## 10. Running Tests & Reproducing Synthetic Results

### End-to-End Synthetic Pipeline & Evaluation

```powershell
# 1. Regenerate synthetic source data (seed=42)
python scripts/generate_synthetic.py

# 2. Run Phase 4 -> 5 -> 6 synthetic reproduction (features, training, evaluation, charts)
python reproduce.py --mode synthetic
# Optional flags: --regenerate-synthetic  --n-bootstrap 1000  --config config.yaml

# 3. Run Phase 6 evaluation alone (writes outputs/synthetic/results.json & outputs/synthetic/charts/*.png)
python evaluate.py --mode synthetic

# 4. Run Phase 7 risk-band prediction & explainability pipeline (writes outputs/synthetic/dt_predictions.parquet)
python scripts/generate_predictions.py --mode synthetic

# 5. Profile a local dataset (aggregate stats only, zero raw rows printed, no files written)
python scripts/data_profile.py --input data/synthetic/dt_observations.parquet --config config.yaml
# Optional override: --format csv|parquet|excel
```

### Automated QA Test Suite

```powershell
# Run all 31 QA, integration, contract, failure-handling, dashboard, and security tests
pytest -v

# Or run targeted suites
pytest tests/test_phase6_smoke.py -v
pytest tests/test_phase7_smoke.py -v
pytest tests/test_phase8_smoke.py -v
pytest tests/test_integration_workflow.py -v
pytest tests/test_security_git.py -v
```

### Local Real-Data Safety Gate Verification

While `schema_mapping: {}` is empty in `config.yaml`, all real-mode entry points intentionally refuse to run (exit code `1`):

```powershell
python scripts/build_features.py --mode real --config config.yaml
python scripts/train_models.py --mode real --config config.yaml
python evaluate.py --mode real --config config.yaml
python reproduce.py --mode real --config config.yaml
python scripts/generate_predictions.py --mode real --config config.yaml
```

### Git Security Inspection

```powershell
git status --short
git ls-files
git status --ignored --short
```

---

## 11. Model Development & Evaluation Methodology

See [`docs/feature_engineering.md`](docs/feature_engineering.md) and [`docs/model_training.md`](docs/model_training.md) for full technical notes.

### Leakage Prevention & Splits

- **Feature windows:** Strict half-open historical intervals **`[T - W, T)`** (`W ∈ {7, 30, 90}` days) exclude same-day and future observations. `feature_builder.py` never accepts target labels and explicitly strips `FAILURE` events.
- **Label construction:** Separate forward interval **`(T, T + 30 days]`** in `src/features/label_builder.py`. Trailing prediction dates lacking a complete 30-day horizon are excluded. Real-data label inference is disabled unless a confirmed official target label exists.
- **Chronological splits:** Sorted by `prediction_date` with strict **`>30`-day embargoes** between `train`, `val`, and `test` windows so no label horizon crosses a split boundary. Short timelines raise `InsufficientTimelineError` instead of silently weakening gaps.
- **Whole-DT holdout:** Deterministic `20%` transformer holdout (seed `42`) excluded completely from `train_seen`.
- **Training-only preprocessing:** Median imputation and `StandardScaler` fit strictly on `train_seen`, preserving `__is_missing` binary indicators and data-quality flags.

### Model Candidates & Selection

1. **Inspection Baseline (`src/models/baseline.py`):** Rule-based reference combining fixed-interval scheduling, overload ratio, and oil-temperature warning thresholds (unavailable rules reported explicitly).
2. **Logistic Regression (`src/models/logistic_model.py`):** `StandardScaler` + `LogisticRegression(class_weight="balanced", C=0.5, random_state=42)`.
3. **Gradient-Boosted Trees (`src/models/boosted_model.py`):** `lightgbm.LGBMClassifier` when installed, or explicit `sklearn.ensemble.HistGradientBoostingClassifier` fallback using training-only `compute_sample_weight("balanced", y_train)`.

Model selection and weekly alert thresholds (capped at `total_weekly_capacity`, deterministic tie-break `risk_score DESC, dt_ref ASC`) use **`val_seen` only**. Selection ranks ML candidates by: (1) Recall at weekly capacity, (2) PR-AUC (when both classes exist), (3) Precision at capacity, and (4) simpler model tie-break (`logistic_regression`). `test_seen` and `holdout_test` remain completely untouched during training and threshold tuning.

### Evaluation Metrics & Bootstrap Confidence Intervals

Computed separately across `val_seen`, `test_seen`, and `holdout_test` in `src/evaluation/metrics.py`:

| Metric | Definition |
| :--- | :--- |
| **Recall at 30 days** | `TP / (TP + FN)` over positive rows (`None` if zero positives exist). |
| **Precision** | `TP / (TP + FP)` over alerted rows (`None` if zero alerts exist). |
| **PR-AUC** | `average_precision_score` on continuous scores over eligible finite-score rows (`None` if single-class). |
| **False alarms per 100 DTs** | `(FP / unique_dts_in_split) × 100` (consistent unit across all models). |
| **Median warning lead time** | Median days from the earliest qualifying alert in `[failure_date - 30d, failure_date)` to `failure_date`; failures without a valid prior alert are excluded and counted separately. |
| **Target recall check** | Honestly reports whether a `≥ +20` percentage-point recall gain over the baseline is achieved (never adjusts thresholds after viewing test results). |
| **95% Bootstrap CIs** | Paired **DT-level cluster resampling** with replacement (`1,000` replicates, seed `42`) to preserve within-DT correlation across weeks. Undefined replicates are skipped rather than replaced with `0.0`. |

---

## 12. Risk Categories, Data Quality & Output Contract

### Four Risk Bands (`src/explainability/risk_bands.py`)

| Risk Band | Rule |
| :--- | :--- |
| **`HIGH`** | Data-sufficient prediction with `risk_score >= high_min_probability` |
| **`MEDIUM`** | Data-sufficient prediction with `medium_min_probability <= risk_score < high_min_probability` |
| **`LOW`** | Data-sufficient prediction with `risk_score < medium_min_probability` |
| **`INSUFFICIENT DATA`** | Missing required features, short history (`< min_history_days`), stale telemetry (`> max_data_age_days` when freshness fields exist), excessive missingness (`> max_missing_fraction`), or invalid/non-finite/out-of-range scores |

> Missing, stale, short-history, or invalid rows are **never** classified as `LOW`, and their `risk_score` is stored as **`NaN`** (never `0.0`).

### Exact 10-Column Prediction Output Contract (`src/output_contract.py`)

Both `outputs/synthetic/dt_predictions.parquet` and future `outputs/real/dt_predictions.parquet` must match these exact columns in order:

| # | Column | Validation Rule |
| :-: | :--- | :--- |
| 1 | `dt_ref` | Masked identifier matching `^DT-\d{4,}$` |
| 2 | `prediction_date` | Valid ISO calendar date (`YYYY-MM-DD`) |
| 3 | `risk_score` | Finite numeric in `[0.0, 1.0]`; `NaN` permitted **only** when `risk_band == "INSUFFICIENT DATA"` |
| 4 | `risk_band` | Strictly one of `HIGH`, `MEDIUM`, `LOW`, `INSUFFICIENT DATA` |
| 5 | `data_flag` | Non-empty quality flag string (e.g., `OK`, `MISSING_DATA`, `STALE_DATA`, `SHORT_HISTORY`, `INVALID_SCORE`) |
| 6–8 | `reason_1`, `reason_2`, `reason_3` | Non-empty plain-language strings (explicitly states unavailability when SHAP is absent or data is insufficient) |
| 9 | `load_trend_json` | Valid RFC 8259 JSON object containing equal-length `dates` and `values` arrays (`null` for missing days) |
| 10 | `temp_trend_json` | Valid RFC 8259 JSON object containing equal-length `dates` and `values` arrays (`null` for missing days) |

---

## 13. Explainability & Limitations

- `src/explainability/shap_explainer.py` selects `shap.TreeExplainer` for supported tree models or `shap.LinearExplainer` for scikit-learn `LogisticRegression` pipelines **only** when `shap` is installed and runs without error.
- Because `shap` is **not installed** in the local verification environment, explainability is honestly recorded as **`unavailable`** (`fabricated_explanations: false`) and prediction rows explicitly note that SHAP is unavailable.
- When SHAP is enabled and runs, plain-language translations cover only confirmed project features, preserve positive vs. negative direction (`associated with higher/lower predicted risk`), and **never claim proven causation** or guaranteed failure prevention.
- Standardized logistic coefficients (when inspecting `logistic_model.joblib`) reflect correlated rolling-window features and should not be interpreted causally in isolation.

---

## 14. Privacy & Security Precautions

1. **No official data in Git:** The official hackathon dataset is not downloaded into or tracked by this repository.
2. **Strict `.gitignore` exclusions:** Blocks `data/`, `outputs/real/`, `outputs/synthetic/`, `models/`, `*.csv`, `*.parquet`, `*.xlsx`, `*.joblib`, `*.pkl`, `*.log`, `.venv/`, `__pycache__/`, and `.pytest_cache/` while keeping `src/models/*.py` trackable.
3. **No external transmission:** Static QA tests (`tests/test_security_git.py`) verify zero external API imports (`requests`, `httpx`, `urllib.request`, `boto3`, `openai`, `google.genai`) and zero hardcoded secrets across project source files.
4. **Masked identifiers only:** Outputs, crew-list CSV exports, and dashboard screens use masked `DT-XXXX` references; aggregate charts and `results.json` contain zero DT identifiers.
5. **Local-only artifacts:** Real predictions, evaluation `results.json`, aggregate charts, and engineer review CSV logs (`outputs/{mode}/engineer_decisions.csv`) remain strictly local and gitignored.
6. **Error hygiene:** Scrub any sensitive values or local paths from tracebacks before sharing externally.

---

## 15. Implementation Status & Remaining Work

| Phase | Milestone | Status |
| :--- | :--- | :--- |
| **0** | Scope & Constraints | **DONE** |
| **1** | Foundation & Project Scaffold | **DONE** |
| **2** | Synthetic Data & 10-Column Output Contract | **DONE** |
| **3** | Local Data Profiling Tool (`scripts/data_profile.py`) | **DONE** *(official dataset profile pending local download)* |
| **4** | Preprocessing & Leakage-Safe Features | **DONE** *(synthetic verified; real execution blocked pending mapping)* |
| **5** | Baseline & ML Models | **DONE** *(synthetic verified; `HistGradientBoostingClassifier` fallback)* |
| **6** | Evaluation & Reproducibility | **DONE** *(synthetic verified; `outputs/real/results.json` awaits official data)* |
| **7** | Explainability & Risk Bands | **DONE** *(synthetic verified; SHAP optional / not installed locally)* |
| **8** | Streamlit Dashboard (`app.py`) | **DONE** *(synthetic verified; live browser check recommended locally)* |
| **9** | Testing & Quality Assurance (`31` pytest tests) | **DONE** *(synthetic verified; real data unvalidated)* |
| **10** | Demo Script | **TODO** |
| **11** | Presentation Deck & Technical Note | **TODO** |
| **12** | Final Submission Checklist | **TODO** |

---

## 16. Known Limitations & Future Improvements

- **Real-data validation pending:** Official hackathon data has not been downloaded, profiled, mapped in `config.yaml`, trained, or evaluated. Synthetic outputs verify code correctness only and must not be cited as real predictive performance.
- **Small synthetic timeline:** The 240-day synthetic dataset with strict `>30`-day embargoes leaves compact `train_seen`, `val_seen`, `test_seen`, and `holdout_test` subsets with few positive events, causing high metric variance.
- **Optional dependencies untested locally:** Neither `lightgbm` nor `shap` is installed locally; runtime execution of `TreeExplainer` / `LinearExplainer` remains untested until installed in a compatible Python 3.12 (or 3.11) virtual environment.
- **Python runtime drift:** `requirements.txt` pins Python 3.12-targeted versions; local verification ran on Python 3.14.3 (full pytest suite) and Python 3.15.3 (Streamlit dashboard launch after installing `plotly==6.0.1` and `PyYAML==6.0.5`). Creating a dedicated Python 3.12 `.venv` is recommended for reproducible deployment.
- **Single-user local review log:** Engineer Approve/Reject decisions use atomic local CSV writes (`outputs/{mode}/engineer_decisions.csv`), suited to single-user local demos rather than concurrent multi-user operations.
- **Planned future improvements:** Complete official local data profiling and calibration, install and validate `lightgbm` and `shap` in a Python 3.12 venv, calibrate `MEDIUM` / coverage / freshness thresholds on real utility standards, and complete Phases 10–12 (demo script, deck/technical note, and final submission checks).
