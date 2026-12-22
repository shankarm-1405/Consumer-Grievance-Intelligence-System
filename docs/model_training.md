# Model Training & Validation-Only Selection (Phase 5)

**Project:** P4 — Predictive Maintenance of Distribution Transformers (DTs)  
**Team:** Team GLIMMER (Odisha Energy Innovation Hackathon 2027)  
**Status:** Verified on **synthetic data only**. Real-data training refuses to run while `config.yaml` `schema_mapping` is empty.

> **Important:** All outputs generated in Phase 5 are **advisory inspection recommendations only**. They are NOT automatic crew dispatch decisions, and synthetic results are NOT evidence of real-world predictive performance.

---

## 1. Baseline Inspection Logic (`src/models/baseline.py`)

The baseline is a transparent, rule-based **reference method** (not a trained ML model) configured under `baseline:` in `config.yaml`. Default thresholds are synthetic demonstration assumptions — not validated utility standards:

1. **Fixed-interval scheduling:** `days_since_last_repair` (falling back to `history_span_days`) divided by `fixed_interval_days`, clipped to `[0, 1]`.
2. **Overload rule:** `load_ratio_mean_30d` scaled relative to `overload_ratio_threshold`, blended with `load_above_rated_frac_30d` when present.
3. **Oil-temperature warning rule:** `oil_temp_c_mean_30d` scaled relative to `oil_temp_warning_c` only when both feature and threshold exist.

Any rule whose required feature or configured threshold is missing is reported explicitly as unavailable instead of guessing. Rows flagged with `missing_data_flag`, `stale_data_flag`, or `insufficient_history_flag` are marked `is_eligible=False` and receive `NaN` (never classified as LOW risk).

---

## 2. Logistic Regression (`src/models/logistic_model.py`)

- Pipeline: `StandardScaler` + `LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000, solver="lbfgs", random_state=42)`.
- Fitted strictly on `train_seen`.
- Coefficients live on standardized `train_seen` scale and should not be interpreted causally because rolling-window features (`7d/30d/90d`) are collinear.

---

## 3. Gradient-Boosted Tree Model (`src/models/boosted_model.py`)

- **Preferred backend:** `lightgbm.LGBMClassifier` if installed and importable.
- **Explicit fallback (never silent):** `sklearn.ensemble.HistGradientBoostingClassifier` using regularized settings suited to small synthetic datasets (`max_iter=60`, `learning_rate=0.05`, `max_leaf_nodes=7`, `max_depth=3`, `min_samples_leaf=5`, `l2_regularization=1.0`, `random_state=42`).
- Class imbalance is handled via training-only `class_weight="balanced"` (LightGBM) or `compute_sample_weight("balanced", y_train)` passed to `fit()` (scikit-learn fallback).
- Exact library, version, estimator class, and fallback reason are recorded in `outputs/synthetic/model_selection.json`.

---

## 4. Training-Only Fitting & Dataset Isolation (`src/models/dataset_builder.py`)

- Joins Phase 4 features, labels, and split assignments strictly on `["dt_ref", "prediction_date"]`.
- Loads **only `train_seen` and `val_seen`**; `test_seen` and `holdout_test` are never read into modeling frames or touched by training/selection code.
- Excludes and documents all leakage-prone columns (`dt_ref`, `prediction_date`, `split`, `is_dt_holdout`, `horizon_end_date`, target labels, failure/post-failure fields).
- Fits `LeakageSafePreprocessor` strictly on `train_seen` and verifies zero non-finite values before fitting.

---

## 5. Validation-Only Model Selection (`src/models/model_selection.py`)

Compares `baseline` (reference only), `logistic_regression`, and `gradient_boosted_trees` strictly on `val_seen`:

1. Highest validation Recall at configured weekly crew capacity (`Recall@K`).
2. Tie-break: highest validation PR-AUC (computed only when both classes exist).
3. Tie-break: highest validation Precision at capacity (`Precision@K`).
4. Tie-break: simpler model preference (`logistic_regression`) on exact tie.

---

## 6. Weekly Crew-Capacity Alert Threshold (`src/models/alert_threshold.py`)

- Ranks eligible validation transformers separately **per prediction week** using deterministic tie-breaking (`risk_score DESC, dt_ref ASC`).
- Selects no more than `operations.crew_capacity.total_weekly_capacity` advisory alerts per week.
- Missing, stale, and short-history rows are excluded from alerting and never treated as LOW risk.
- HIGH / MEDIUM / LOW risk-band assignment is deferred to Phase 7.

---

## 7. Why Test & Whole-Transformer Holdout Stay Untouched

`test_seen` and `holdout_test` are reserved strictly for final unbiased evaluation in Phase 6. Keeping them completely isolated during Phase 5 prevents hyperparameter, model-choice, and threshold overfitting.

---

## 8. Synthetic-Only Limitations

- The synthetic dataset has very few positive events inside `train_seen` and `val_seen`, causing high metric variance and possible ties.
- Default baseline thresholds and weekly crew capacity in `config.yaml` are illustrative assumptions only.
- Nothing produced on synthetic data establishes real-world predictive accuracy, recall, or operational benefit.
