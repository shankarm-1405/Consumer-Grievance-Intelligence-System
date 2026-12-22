# Feature Engineering & Leakage-Prevention Design (Phase 4)

**Project:** P4 — Predictive Maintenance of Distribution Transformers (DTs)  
**Team:** Team GLIMMER (Odisha Energy Innovation Hackathon 2027)  
**Status:** Verified on **synthetic** data only. Official real-data execution is intentionally blocked until `config.yaml` `schema_mapping` is populated locally from the official Data Guide.

---

## 1. Historical Windows & Prediction Dates

- Weekly prediction dates (`T`) are generated every **7 calendar days**, starting at `min_obs_date + 90 days` so every prediction date has a complete 90-day lookback window available.
- Feature lookback windows are **7, 30, and 90 days**.
- Every window uses a strict **half-open historical interval**: **`[T - window_days, T)`**.
  - An observation or event recorded **on** date `T` or **after** date `T` is excluded from features for prediction date `T`.
  - Cumulative recency metrics (latest oil test, oil test age, days since last repair, history span, staleness) inspect strictly **`date < T`**.

---

## 2. Implemented Feature Groups

Features are generated only when the corresponding schema columns are configured:

- **Load:** mean and peak load (`7/30/90d`), load-to-rated ratio mean (`7/30/90d`), fraction and count of observations above rated load (`7/30/90d`), and 30-day OLS load trend slope.
- **Temperature:** mean, peak (`7/30/90d`), and 30-day linear trend slope for each configured temperature series.
- **Voltage:** mean absolute and peak absolute voltage deviation (`7/30/90d`).
- **Oil-Test Measurements:** most recent available oil-test values prior to `T` and `oil_test_age_days`.
- **Fault Events:** fault counts over `[T - 7d, T)`, `[T - 30d, T)`, and `[T - 90d, T)`.
- **Repair Events:** `days_since_last_repair` strictly prior to `T`.
- **Data Quality:** observation coverage (`7/30/90d`), `missing_frac_30d`, `days_since_last_valid_obs`, `history_span_days`, `dup_obs_timestamps_90d`, `missing_data_flag`, `stale_data_flag`, and `insufficient_history_flag`.

Duplicate `(transformer, timestamp)` observations are collapsed deterministically by averaging numeric fields after sorting, and timezone-aware timestamps are normalized to UTC-naive timestamps prior to windowing.

---

## 3. 30-Day Forward Label Construction

Labels are built in a **separate module** (`src/features/label_builder.py`) and stored in a **separate file** (`outputs/synthetic/dt_feature_labels.parquet`):

- **Synthetic mode:** `failure_within_30d = 1` if an artificial `FAILURE` event occurs in the strictly future interval **`(T, T + 30 days]`**, else `0`.
- **Complete-horizon rule:** Any prediction date `T` where `T + 30 days > max_observation_date` is **excluded** (never assumed negative).
- **Real mode:** Disabled unless a confirmed official target label is configured in `config.yaml`. The pipeline never infers that the absence of a recorded failure means no failure.

---

## 4. Leakage Prevention Safeguards

1. `feature_builder.py` never accepts label tables and explicitly filters out `FAILURE` records even if a combined event table is passed.
2. Half-open intervals `[T - W, T)` block both future and same-day observations/events from entering historical features.
3. No forward-derived rolling statistics or future backfilling are permitted.
4. `LeakageSafePreprocessor` rejects forbidden target/leakage columns (`failure_within_30d`, `label`, `target`, `horizon_end_date`, etc.) if passed in feature matrices.
5. Synthetic internal schemas and official `config.yaml` schemas are isolated in `src/preprocessing/schema_adapter.py`.

---

## 5. Chronological Split Strategy & Whole-Transformer Holdout

Implemented in `src/preprocessing/time_split.py`:

- Splits are performed strictly by **sorted `prediction_date`** (never random rows).
- Consecutive windows (`train` → `val` → `test`) enforce a **strict >30-day embargo gap** (`T_next_start - T_prev_end > max(horizon_days, embargo_days)`), guaranteeing that no 30-day forward label horizon crosses a split boundary.
- Prediction dates inside embargo bands are labeled `"embargo"` and excluded from training, validation, and test subsets.
- If a dataset timeline is too short to satisfy the strict embargo rules, `InsufficientTimelineError` is raised; gap requirements are never silently weakened.
- A deterministic **whole-transformer holdout** (20% of DTs, seed `42`) is excluded from `train_seen` so unseen-transformer generalization can be evaluated in later phases without entity leakage.

---

## 6. Training-Only Imputation & Missing/Stale Data Handling

Implemented in `src/preprocessing/preprocessor.py`:

- Numeric and categorical columns are handled separately.
- Numeric medians are fitted **strictly on the `train_seen` subset** and reused unchanged on validation, test, and holdout subsets.
- Categorical missing values receive an explicit `"__MISSING__"` sentinel rather than an imputed majority class.
- Every imputed numeric and categorical column generates a paired `{column}__is_missing` binary indicator (`0`/`1`).
- Data-quality flags (`missing_data_flag`, `stale_data_flag`, `insufficient_history_flag`) are passed through untouched so missing or stale telemetry is never disguised as genuine low-risk information.

---

## 7. Synthetic vs. Real-Data Limitations

- Synthetic data uses artificial operating patterns, clean daily intervals, and simulated failure events strictly for pipeline engineering and verification.
- Real distribution transformer records may contain irregular sampling, missing sensors, timezone shifts, unrecorded failures, and distinct official column semantics.
- No real-data feature pipeline validation or model performance evaluation has been performed in Phase 4.
