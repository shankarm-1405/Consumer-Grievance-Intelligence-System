"""Aggregate evaluation metrics, DT-level bootstrap CIs, and aggregate charts.

Strict privacy and integrity guarantees:
- Returns aggregate metrics only; never returns or prints individual DT rows.
- Never includes DT identifiers or raw observations in charts or JSON output.
- Undefined metrics (e.g., zero positives, zero alerts, single-class splits) are
  returned explicitly as ``None`` — never replaced with misleading zeros.
- Bootstrap resampling is performed at the **DT level** (with replacement) to
  preserve within-DT correlation across weekly prediction dates.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_BOOTSTRAP_REPS: int = 1000
DEFAULT_SEED: int = 42
DEFAULT_HORIZON_DAYS: int = 30
FALSE_ALARM_COUNTING_UNIT: str = "false_positive_alerts_per_100_unique_dts_in_split"
LEAD_TIME_CONVENTION: str = (
    "Days from earliest qualifying alert (alert_flag==1) within "
    "[failure_date - 30d, failure_date) to the subsequent failure_date; "
    "failures without a valid prior qualifying alert are excluded."
)


def apply_threshold_and_capacity(
    keys_df: pd.DataFrame,
    scores: np.ndarray,
    is_eligible: np.ndarray,
    threshold: float,
    weekly_capacity: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply validation-selected threshold and weekly capacity without retuning.

    Returns:
        Tuple of ``(alert_flags, weekly_ranks)`` aligned to ``keys_df``.
    """
    if weekly_capacity <= 0:
        raise ValueError("weekly_capacity must be a positive integer.")

    work = keys_df[["dt_ref", "prediction_date"]].copy().reset_index(drop=True)
    score_arr = np.asarray(scores, dtype=float)
    elig_arr = np.asarray(is_eligible, dtype=bool) & np.isfinite(score_arr)
    work["score"] = score_arr
    work["eligible"] = elig_arr
    work["rank"] = np.nan

    for _, grp in work.groupby("prediction_date", sort=True):
        idx = grp.index[grp["eligible"]].tolist()
        if not idx:
            continue
        ordered = work.loc[idx].sort_values(
            by=["score", "dt_ref"],
            ascending=[False, True],
            kind="mergesort",
        )
        for rank_num, r_idx in enumerate(ordered.index, start=1):
            work.loc[r_idx, "rank"] = float(rank_num)

    alerts = (
        work["eligible"]
        & (work["rank"] <= weekly_capacity)
        & (work["score"] >= float(threshold))
    ).astype(int)

    # Strict capacity invariant check
    per_week = (
        pd.DataFrame({"prediction_date": work["prediction_date"], "alert": alerts})
        .groupby("prediction_date")["alert"]
        .sum()
    )
    assert (per_week <= weekly_capacity).all(), "Weekly capacity constraint violated."

    return alerts.to_numpy(dtype=int), work["rank"].to_numpy(dtype=float)


def _compute_failure_lead_times(
    eval_df: pd.DataFrame,
    failure_dates_by_dt: dict[str, list[pd.Timestamp]],
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> tuple[list[float], int, int]:
    """Compute per-failure warning lead times (days) for DTs in ``eval_df``.

    Only counts failures occurring within the evaluated split's forward window:
    ``(min_pred_date, max_pred_date + horizon_days]``.
    """
    if eval_df.empty or not failure_dates_by_dt:
        return [], 0, 0

    pred_dts = pd.to_datetime(eval_df["prediction_date"])
    win_start = pred_dts.min()
    win_end = pred_dts.max() + pd.Timedelta(days=horizon_days)

    unique_dts = sorted(eval_df["dt_ref"].astype(str).unique().tolist())
    alerts_by_dt: dict[str, list[pd.Timestamp]] = {}
    alerted_rows = eval_df.loc[eval_df["alert_flag"] == 1, ["dt_ref", "prediction_date"]]
    for dt_ref, grp in alerted_rows.groupby("dt_ref"):
        alerts_by_dt[str(dt_ref)] = sorted(
            pd.to_datetime(grp["prediction_date"]).tolist()
        )

    lead_times: list[float] = []
    with_prior_alert = 0
    without_prior_alert = 0

    for dt_ref in unique_dts:
        fail_dates = [
            fd for fd in failure_dates_by_dt.get(dt_ref, []) if win_start < fd <= win_end
        ]
        if not fail_dates:
            continue
        dt_alerts = alerts_by_dt.get(dt_ref, [])
        for fd in fail_dates:
            lookback_start = fd - pd.Timedelta(days=horizon_days)
            qualifying = [ad for ad in dt_alerts if lookback_start <= ad < fd]
            if qualifying:
                first_alert = qualifying[0]
                lead_days = float((fd - first_alert).days)
                lead_times.append(lead_days)
                with_prior_alert += 1
            else:
                without_prior_alert += 1

    return lead_times, with_prior_alert, without_prior_alert


def _point_metrics_from_frame(
    eval_df: pd.DataFrame,
    failure_dates_by_dt: dict[str, list[pd.Timestamp]],
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> dict[str, Any]:
    """Compute core point metrics for a single (possibly resampled) frame."""
    y_true = eval_df["y_true"].to_numpy(dtype=int)
    scores = eval_df["score"].to_numpy(dtype=float)
    eligible = eval_df["is_eligible"].to_numpy(dtype=bool) & np.isfinite(scores)
    alerts = eval_df["alert_flag"].to_numpy(dtype=int)

    n_rows = int(len(eval_df))
    n_dts = int(eval_df["dt_ref"].nunique()) if n_rows > 0 else 0
    n_pos = int((y_true == 1).sum())
    n_alerts = int((alerts == 1).sum())
    tp = int(((alerts == 1) & (y_true == 1)).sum())
    fp = int(((alerts == 1) & (y_true == 0)).sum())

    recall_30d: float | None = float(tp / n_pos) if n_pos > 0 else None
    precision: float | None = float(tp / n_alerts) if n_alerts > 0 else None

    y_elig = y_true[eligible]
    s_elig = scores[eligible]
    pr_auc: float | None = (
        float(average_precision_score(y_elig, s_elig))
        if len(y_elig) > 0 and len(np.unique(y_elig)) == 2
        else None
    )

    false_alarms_per_100: float | None = (
        float((fp / n_dts) * 100.0) if n_dts > 0 else None
    )

    lead_times, with_alert, without_alert = _compute_failure_lead_times(
        eval_df, failure_dates_by_dt, horizon_days=horizon_days
    )
    median_lead: float | None = (
        float(np.median(lead_times)) if lead_times else None
    )

    return {
        "n_rows": n_rows,
        "n_unique_dts": n_dts,
        "n_eligible_rows": int(eligible.sum()),
        "n_positive_rows": n_pos,
        "n_alerts": n_alerts,
        "tp": tp,
        "fp": fp,
        "recall_30d": round(recall_30d, 6) if recall_30d is not None else None,
        "precision": round(precision, 6) if precision is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "false_alarms_per_100_dts": (
            round(false_alarms_per_100, 6) if false_alarms_per_100 is not None else None
        ),
        "median_warning_lead_time_days": (
            round(median_lead, 4) if median_lead is not None else None
        ),
        "failures_with_prior_alert": with_alert,
        "failures_without_prior_alert": without_alert,
    }


def _summarize_bootstrap_samples(
    samples: list[float],
    total_reps: int,
) -> dict[str, Any]:
    if not samples:
        return {
            "ci_95_low": None,
            "ci_95_high": None,
            "valid_replicates": 0,
            "total_replicates": total_reps,
        }
    arr = np.asarray(samples, dtype=float)
    low, high = np.percentile(arr, [2.5, 97.5])
    return {
        "ci_95_low": round(float(low), 6),
        "ci_95_high": round(float(high), 6),
        "valid_replicates": int(len(arr)),
        "total_replicates": total_reps,
    }


def evaluate_predictions_with_bootstrap(
    eval_df: pd.DataFrame,
    failure_dates_by_dt: dict[str, list[pd.Timestamp]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPS,
    random_seed: int = DEFAULT_SEED,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> dict[str, Any]:
    """Compute point metrics and DT-level 95% bootstrap confidence intervals."""
    point = _point_metrics_from_frame(
        eval_df, failure_dates_by_dt, horizon_days=horizon_days
    )

    unique_dts = sorted(eval_df["dt_ref"].astype(str).unique().tolist())
    grouped = {str(k): grp for k, grp in eval_df.groupby("dt_ref", sort=False)}

    boot_values: dict[str, list[float]] = {
        "recall_30d": [],
        "precision": [],
        "pr_auc": [],
        "false_alarms_per_100_dts": [],
        "median_warning_lead_time_days": [],
    }

    if n_bootstrap > 0 and len(unique_dts) > 0:
        rng = np.random.default_rng(random_seed)
        n_dts = len(unique_dts)
        for _ in range(n_bootstrap):
            sampled_ids = rng.choice(unique_dts, size=n_dts, replace=True)
            # Assign synthetic cluster key so repeated sampled DTs don't merge alerts
            parts: list[pd.DataFrame] = []
            boot_fail_map: dict[str, list[pd.Timestamp]] = {}
            for cluster_idx, orig_id in enumerate(sampled_ids):
                sub = grouped[str(orig_id)].copy()
                boot_id = f"B{cluster_idx:05d}"
                sub["dt_ref"] = boot_id
                parts.append(sub)
                if str(orig_id) in failure_dates_by_dt:
                    boot_fail_map[boot_id] = failure_dates_by_dt[str(orig_id)]
            boot_df = pd.concat(parts, ignore_index=True)
            bm = _point_metrics_from_frame(
                boot_df, boot_fail_map, horizon_days=horizon_days
            )
            for metric_key in boot_values:
                val = bm[metric_key]
                if val is not None and np.isfinite(val):
                    boot_values[metric_key].append(float(val))

    bootstrap_ci = {
        k: _summarize_bootstrap_samples(v, n_bootstrap)
        for k, v in boot_values.items()
    }

    return {
        "metrics": point,
        "bootstrap_95_ci": bootstrap_ci,
        "bootstrap_config": {
            "level": "distribution_transformer_cluster",
            "n_replicates": int(n_bootstrap),
            "random_seed": int(random_seed),
            "confidence_level": 0.95,
        },
        "conventions": {
            "false_alarm_counting_unit": FALSE_ALARM_COUNTING_UNIT,
            "lead_time_convention": LEAD_TIME_CONVENTION,
        },
    }


def generate_aggregate_charts(
    results_payload: dict[str, Any],
    charts_dir: str | Path,
    *,
    split_name: str = "test_seen",
    is_synthetic: bool = True,
) -> list[Path]:
    """Generate aggregate-only evaluation bar charts (no DT IDs or raw data)."""
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_data = (results_payload.get("splits") or {}).get(split_name) or {}
    models_data = split_data.get("models") or {}
    if not models_data:
        return []

    model_keys = ["baseline", "logistic_regression", "gradient_boosted_trees"]
    display_names = {
        "baseline": "Baseline\n(Rules)",
        "logistic_regression": "Logistic\nRegression",
        "gradient_boosted_trees": "Gradient-\nBoosted Trees",
    }
    colors = ["#0F3D3A", "#8A2BE2", "#4B6CB7"]
    mode_banner = (
        "SYNTHETIC TESTING ONLY — NOT REAL-WORLD PERFORMANCE"
        if is_synthetic
        else "LOCAL OFFICIAL DATA EVALUATION"
    )

    chart_specs = [
        ("recall_30d", "Recall at 30 Days", "Recall (0–1)", "01_recall_comparison.png", (0.0, 1.12)),
        ("precision", "Precision", "Precision (0–1)", "02_precision_comparison.png", (0.0, 1.12)),
        ("pr_auc", "PR-AUC (Continuous Risk Scores)", "PR-AUC (0–1)", "03_pr_auc_comparison.png", (0.0, 1.12)),
        ("false_alarms_per_100_dts", "False Alarms per 100 DTs", "FP Alerts / 100 DTs", "04_false_alarms_per_100_dts.png", None),
        ("median_warning_lead_time_days", "Median Warning Lead Time", "Days Before Failure", "05_median_lead_time_days.png", None),
    ]

    saved_paths: list[Path] = []
    for metric_key, title, ylabel, filename, ylim in chart_specs:
        labels: list[str] = []
        values: list[float] = []
        err_low: list[float] = []
        err_high: list[float] = []
        is_na: list[bool] = []
        bar_colors: list[str] = []

        for idx, mk in enumerate(model_keys):
            entry = models_data.get(mk)
            if entry is None:
                continue
            labels.append(display_names.get(mk, mk))
            bar_colors.append(colors[idx % len(colors)])
            val = entry["metrics"].get(metric_key)
            ci = (entry.get("bootstrap_95_ci") or {}).get(metric_key) or {}
            if val is None:
                values.append(0.0)
                err_low.append(0.0)
                err_high.append(0.0)
                is_na.append(True)
            else:
                fval = float(val)
                values.append(fval)
                is_na.append(False)
                lo = ci.get("ci_95_low")
                hi = ci.get("ci_95_high")
                if lo is not None and hi is not None:
                    err_low.append(max(0.0, fval - float(lo)))
                    err_high.append(max(0.0, float(hi) - fval))
                else:
                    err_low.append(0.0)
                    err_high.append(0.0)

        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=bar_colors, width=0.58, edgecolor="#161616", linewidth=0.6)

        if any(e > 0 for e in err_low) or any(e > 0 for e in err_high):
            ax.errorbar(
                x,
                values,
                yerr=[err_low, err_high],
                fmt="none",
                ecolor="#161616",
                elinewidth=1.3,
                capsize=5,
            )

        for i, bar in enumerate(bars):
            text = "N/A" if is_na[i] else f"{values[i]:.3f}"
            top_y = values[i] + err_high[i]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_y + (0.02 if ylim is not None else max(0.2, top_y * 0.04)),
                text,
                ha="center",
                va="bottom",
                fontsize=9,
                color="#161616",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            max_top = max([v + e for v, e in zip(values, err_high)] + [1.0])
            ax.set_ylim(0.0, max_top * 1.25)

        ax.set_title(f"{title} — Split: {split_name}\n{mode_banner}", fontsize=10.5, pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        out_path = out_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths
