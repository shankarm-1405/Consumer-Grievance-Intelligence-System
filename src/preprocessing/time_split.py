"""Leakage-safe chronological train/validation/test split with DT holdout.

Rules enforced strictly (never silently weakened):
1. Split strictly by sorted ``prediction_date`` (never random rows).
2. Enforce at least ``embargo_days >= 30`` between consecutive split windows.
3. Ensure every row's ``horizon_days`` forward label window ``(T, T + H]`` ends
   STRICTLY BEFORE the next split begins (``T_end + H < T_next_start``).
4. Exclude prediction dates inside embargo bands so no label horizon crosses a
   split boundary.
5. Create a deterministic whole-transformer holdout for unseen-transformer
   evaluation; holdout DTs never appear in ``train_seen``.
6. Raise ``InsufficientTimelineError`` if the timeline is too short rather than
   weakening gap requirements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MIN_EMBARGO_DAYS: int = 30
DEFAULT_HORIZON_DAYS: int = 30
DEFAULT_HOLDOUT_FRACTION: float = 0.20
DEFAULT_SEED: int = 42


class InsufficientTimelineError(ValueError):
    """Raised when a dataset timeline cannot satisfy chronological embargo rules."""


@dataclass(frozen=True)
class SplitResult:
    """Split assignments, holdout transformer IDs, and boundary summary."""

    assignments: pd.DataFrame
    holdout_dt_refs: tuple[str, ...]
    summary: dict[str, Any]


def create_chronological_splits(
    keys_df: pd.DataFrame,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    embargo_days: int = MIN_EMBARGO_DAYS,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    random_seed: int = DEFAULT_SEED,
    min_train_dates: int = 2,
    min_val_dates: int = 2,
    min_test_dates: int = 2,
) -> SplitResult:
    """Build chronological splits with strict embargo and whole-DT holdout.

    Args:
        keys_df: DataFrame containing ``dt_ref`` and ``prediction_date``.
        horizon_days: Forward label observation horizon (default 30 days).
        embargo_days: Minimum gap between split boundaries (must be >= 30).
        holdout_fraction: Fraction of unique transformers held out completely.
        random_seed: Deterministic seed for whole-transformer holdout selection.
        min_train_dates: Minimum weekly prediction dates required for train.
        min_val_dates: Minimum weekly prediction dates required for validation.
        min_test_dates: Minimum weekly prediction dates required for test.

    Returns:
        ``SplitResult`` with columns:
        ``["dt_ref", "prediction_date", "split", "is_dt_holdout", "horizon_end_date"]``.
    """
    if "dt_ref" not in keys_df.columns or "prediction_date" not in keys_df.columns:
        raise ValueError("keys_df must contain 'dt_ref' and 'prediction_date'.")
    if embargo_days < MIN_EMBARGO_DAYS:
        raise ValueError(
            f"embargo_days must be at least {MIN_EMBARGO_DAYS} days; "
            f"refusing to weaken embargo to {embargo_days}."
        )
    if not (0.0 < holdout_fraction < 0.5):
        raise ValueError("holdout_fraction must be strictly between 0.0 and 0.5.")

    work = keys_df[["dt_ref", "prediction_date"]].copy()
    work["dt_ref"] = work["dt_ref"].astype(str)
    work["_pred_dt"] = pd.to_datetime(work["prediction_date"]).dt.normalize()
    unique_dates = sorted(work["_pred_dt"].unique().tolist())

    required_gap_days = max(horizon_days, embargo_days)

    # Search deterministically for a balanced chronological partition where:
    # - train_end + required_gap_days < val_start  (strict non-overlap of label horizon)
    # - val_end + required_gap_days < test_start   (strict non-overlap of label horizon)
    # Note: strictly '>' ensures label_end = T_end + 30d < next_start!
    best_choice: tuple[int, int, int, int] | None = None
    best_score: tuple[int, int] = (-1, -1)

    n_dates = len(unique_dates)
    for train_end_idx in range(min_train_dates - 1, n_dates):
        train_end_dt = unique_dates[train_end_idx]
        val_start_candidates = [
            i
            for i, d in enumerate(unique_dates)
            if (d - train_end_dt).days > required_gap_days
        ]
        if not val_start_candidates:
            continue
        val_start_idx = val_start_candidates[0]

        for val_end_idx in range(val_start_idx + min_val_dates - 1, n_dates):
            val_end_dt = unique_dates[val_end_idx]
            test_start_candidates = [
                i
                for i, d in enumerate(unique_dates)
                if (d - val_end_dt).days > required_gap_days
            ]
            if not test_start_candidates:
                continue
            test_start_idx = test_start_candidates[0]

            n_train = train_end_idx + 1
            n_val = val_end_idx - val_start_idx + 1
            n_test = n_dates - test_start_idx
            if n_test < min_test_dates:
                continue

            total_kept = n_train + n_val + n_test
            min_bucket = min(n_train, n_val, n_test)
            # Favor balanced buckets and maximum usable dates
            score = (min_bucket, total_kept)
            if score > best_score:
                best_score = score
                best_choice = (train_end_idx, val_start_idx, val_end_idx, test_start_idx)

    if best_choice is None:
        span_days = (
            int((unique_dates[-1] - unique_dates[0]).days)
            if len(unique_dates) >= 2
            else 0
        )
        raise InsufficientTimelineError(
            f"Dataset timeline ({len(unique_dates)} unique prediction date(s), "
            f"{span_days}-day span) is too short for chronological train/val/test "
            f"splits with strict >{required_gap_days}-day embargo gaps and "
            f"min dates ({min_train_dates}, {min_val_dates}, {min_test_dates}). "
            "Gap requirements are NOT weakened automatically."
        )

    train_end_idx, val_start_idx, val_end_idx, test_start_idx = best_choice
    train_dates = set(unique_dates[: train_end_idx + 1])
    val_dates = set(unique_dates[val_start_idx : val_end_idx + 1])
    test_dates = set(unique_dates[test_start_idx:])

    train_end_dt = unique_dates[train_end_idx]
    val_start_dt = unique_dates[val_start_idx]
    val_end_dt = unique_dates[val_end_idx]
    test_start_dt = unique_dates[test_start_idx]
    test_end_dt = unique_dates[-1]

    # Deterministic whole-transformer holdout selection
    all_dts = sorted(work["dt_ref"].unique().tolist())
    n_holdout = max(1, int(round(len(all_dts) * holdout_fraction)))
    rng = np.random.default_rng(random_seed)
    holdout_indices = sorted(rng.choice(len(all_dts), size=n_holdout, replace=False).tolist())
    holdout_set = {all_dts[i] for i in holdout_indices}

    def _assign_split(dt_val: pd.Timestamp) -> str:
        if dt_val in train_dates:
            return "train"
        if dt_val in val_dates:
            return "val"
        if dt_val in test_dates:
            return "test"
        return "embargo"

    work["split"] = work["_pred_dt"].map(_assign_split)
    work["is_dt_holdout"] = work["dt_ref"].isin(holdout_set)
    work["prediction_date"] = work["_pred_dt"].dt.strftime("%Y-%m-%d")
    work["horizon_end_date"] = (
        work["_pred_dt"] + pd.Timedelta(days=horizon_days)
    ).dt.strftime("%Y-%m-%d")

    assignments = (
        work[["dt_ref", "prediction_date", "split", "is_dt_holdout", "horizon_end_date"]]
        .sort_values(["dt_ref", "prediction_date"], kind="mergesort")
        .reset_index(drop=True)
    )

    train_seen = assignments[(assignments["split"] == "train") & (~assignments["is_dt_holdout"])]
    val_seen = assignments[(assignments["split"] == "val") & (~assignments["is_dt_holdout"])]
    test_seen = assignments[(assignments["split"] == "test") & (~assignments["is_dt_holdout"])]
    holdout_test = assignments[(assignments["split"] == "test") & (assignments["is_dt_holdout"])]
    embargo_rows = assignments[assignments["split"] == "embargo"]

    summary: dict[str, Any] = {
        "train_date_range": (unique_dates[0].strftime("%Y-%m-%d"), train_end_dt.strftime("%Y-%m-%d")),
        "train_label_horizon_end": (train_end_dt + pd.Timedelta(days=horizon_days)).strftime("%Y-%m-%d"),
        "embargo_train_to_val_days": int((val_start_dt - train_end_dt).days),
        "val_date_range": (val_start_dt.strftime("%Y-%m-%d"), val_end_dt.strftime("%Y-%m-%d")),
        "val_label_horizon_end": (val_end_dt + pd.Timedelta(days=horizon_days)).strftime("%Y-%m-%d"),
        "embargo_val_to_test_days": int((test_start_dt - val_end_dt).days),
        "test_date_range": (test_start_dt.strftime("%Y-%m-%d"), test_end_dt.strftime("%Y-%m-%d")),
        "test_label_horizon_end": (test_end_dt + pd.Timedelta(days=horizon_days)).strftime("%Y-%m-%d"),
        "n_train_dates": len(train_dates),
        "n_val_dates": len(val_dates),
        "n_test_dates": len(test_dates),
        "n_embargo_dates": len(unique_dates) - len(train_dates) - len(val_dates) - len(test_dates),
        "rows_train_seen": int(len(train_seen)),
        "rows_val_seen": int(len(val_seen)),
        "rows_test_seen": int(len(test_seen)),
        "rows_holdout_test": int(len(holdout_test)),
        "rows_embargo_excluded": int(len(embargo_rows)),
        "total_dts": len(all_dts),
        "holdout_dt_count": len(holdout_set),
    }

    return SplitResult(
        assignments=assignments,
        holdout_dt_refs=tuple(sorted(holdout_set)),
        summary=summary,
    )
