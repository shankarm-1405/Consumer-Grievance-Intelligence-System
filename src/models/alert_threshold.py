"""Validation-only advisory alert threshold tuning under crew capacity (Phase 5).

Strict rules:
- Tunes exclusively on ``val_seen`` predictions (never ``test_seen`` or
  ``holdout_test``).
- Ranks eligible transformers separately per prediction week using
  deterministic tie-breaking: ``(-risk_score, dt_ref)``.
- Selects no more than ``weekly_capacity`` advisory recommendations per week.
- Missing/stale/short-history rows are marked ineligible (never treated as LOW).
- Does NOT assign HIGH/MEDIUM/LOW risk bands (deferred to Phase 7).
- Recommendations are advisory only — never automatic crew dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThresholdResult:
    """Tuned advisory alert threshold and per-week validation selection."""

    threshold: float
    weekly_capacity: int
    selected_model_name: str
    alert_flags: pd.Series
    weekly_ranks: pd.Series
    policy_summary: dict[str, Any]


def tune_weekly_alert_threshold(
    val_keys: pd.DataFrame,
    val_scores: np.ndarray,
    is_eligible: np.ndarray,
    y_val: pd.Series,
    weekly_capacity: int,
    selected_model_name: str,
) -> ThresholdResult:
    """Select a validation-only probability cutoff respecting weekly crew capacity."""
    if weekly_capacity <= 0:
        raise ValueError("weekly_capacity must be a positive integer.")

    work = val_keys[["dt_ref", "prediction_date"]].copy().reset_index(drop=True)
    work["risk_score"] = np.asarray(val_scores, dtype=float)
    work["is_eligible"] = np.asarray(is_eligible, dtype=bool) & np.isfinite(work["risk_score"])
    work["y_true"] = y_val.to_numpy(dtype=int)
    work["weekly_rank"] = np.nan

    # Rank eligible candidates separately per prediction week (deterministic tie-break)
    for pred_date, grp in work.groupby("prediction_date", sort=True):
        elig_idx = grp.index[grp["is_eligible"]].tolist()
        if not elig_idx:
            continue
        ordered = work.loc[elig_idx].sort_values(
            by=["risk_score", "dt_ref"],
            ascending=[False, True],
            kind="mergesort",
        )
        for rank_num, row_idx in enumerate(ordered.index, start=1):
            work.loc[row_idx, "weekly_rank"] = float(rank_num)

    # Candidate cutoffs come from the scores of eligible validation rows in top-K
    cap_candidates = work.loc[
        work["is_eligible"] & (work["weekly_rank"] <= weekly_capacity),
        "risk_score",
    ]
    if cap_candidates.empty:
        chosen_threshold = 1.0
    else:
        # Evaluate unique thresholds among top-K eligible validation candidates,
        # picking the threshold that maximizes F1 (tie-break: recall, higher cutoff)
        unique_cuts = sorted(set(float(v) for v in cap_candidates.tolist()))
        best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)
        chosen_threshold = unique_cuts[0]

        total_pos = int((work["y_true"] == 1).sum())
        for cut in unique_cuts:
            sel = (
                work["is_eligible"]
                & (work["weekly_rank"] <= weekly_capacity)
                & (work["risk_score"] >= cut)
            )
            sel_cnt = int(sel.sum())
            tp = int((sel & (work["y_true"] == 1)).sum())
            prec = (tp / sel_cnt) if sel_cnt > 0 else 0.0
            rec = (tp / total_pos) if total_pos > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            key = (f1, rec, cut)
            if key > best_key:
                best_key = key
                chosen_threshold = cut

    chosen_threshold = round(float(np.clip(chosen_threshold, 0.0, 1.0)), 6)

    alert_flags = (
        work["is_eligible"]
        & (work["weekly_rank"] <= weekly_capacity)
        & (work["risk_score"] >= chosen_threshold)
    ).astype(int)

    # Defense-in-depth check: never exceed weekly crew capacity
    per_week_counts = (
        pd.DataFrame({"prediction_date": work["prediction_date"], "alert": alert_flags})
        .groupby("prediction_date")["alert"]
        .sum()
    )
    assert (per_week_counts <= weekly_capacity).all(), "Weekly capacity invariant violated."

    policy_summary: dict[str, Any] = {
        "selected_model_name": selected_model_name,
        "threshold": chosen_threshold,
        "weekly_crew_capacity": int(weekly_capacity),
        "tie_breaking_rule": "risk_score DESC, dt_ref ASC (mergesort, deterministic)",
        "ineligible_handling": "missing/stale/short-history excluded from alerts and never treated as LOW",
        "tuning_split": "val_seen_only",
        "test_and_holdout_touched": False,
        "risk_bands_deferred_to_phase_7": True,
        "advisory_only": True,
        "dispatch_automation": False,
        "total_val_alerts": int(alert_flags.sum()),
        "max_alerts_in_any_week": int(per_week_counts.max()) if not per_week_counts.empty else 0,
        "synthetic_only": True,
    }

    return ThresholdResult(
        threshold=chosen_threshold,
        weekly_capacity=int(weekly_capacity),
        selected_model_name=selected_model_name,
        alert_flags=alert_flags,
        weekly_ranks=work["weekly_rank"],
        policy_summary=policy_summary,
    )
