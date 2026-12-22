"""Validation-only model comparison and ML candidate selection (Phase 5).

Strict rules:
- Operates exclusively on ``val_seen`` rows.
- Never accepts or inspects ``test_seen`` or ``holdout_test`` labels.
- Keeps the baseline strictly as a reference method (never auto-selected as
  the ML model).
- Computes PR-AUC only when both positive and negative classes exist in
  ``val_seen``; otherwise records ``None`` with an explicit limitation note.
- Ranks transformers per week with deterministic tie-breaking ``(-score, dt_ref)``
  and enforces ``weekly_capacity`` strictly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ML_CANDIDATE_NAMES: tuple[str, ...] = (
    "logistic_regression",
    "gradient_boosted_trees",
)


@dataclass(frozen=True)
class SelectionResult:
    """Validation-only selection decision and non-sensitive audit summary."""

    selected_model_name: str
    selection_rationale: str
    candidate_metrics: dict[str, dict[str, Any]]
    limitations: tuple[str, ...]


def _compute_weekly_capacity_metrics(
    val_keys: pd.DataFrame,
    y_val: pd.Series,
    scores: np.ndarray,
    is_eligible: np.ndarray,
    weekly_capacity: int,
) -> tuple[float | None, float | None, int, int]:
    """Compute Recall@K and Precision@K pooled across validation weeks.

    Only eligible rows are ranked per week, breaking ties by ``dt_ref`` ascending.
    """
    work = val_keys[["dt_ref", "prediction_date"]].copy().reset_index(drop=True)
    work["y_true"] = y_val.to_numpy(dtype=int)
    work["score"] = np.asarray(scores, dtype=float)
    work["eligible"] = np.asarray(is_eligible, dtype=bool)

    total_positives = int((work["y_true"] == 1).sum())
    selected_count = 0
    selected_positives = 0

    for _, grp in work.groupby("prediction_date", sort=True):
        elig = grp[grp["eligible"] & np.isfinite(grp["score"])].copy()
        if elig.empty:
            continue
        elig = elig.sort_values(
            by=["score", "dt_ref"],
            ascending=[False, True],
            kind="mergesort",
        )
        top_k = elig.head(weekly_capacity)
        selected_count += int(len(top_k))
        selected_positives += int((top_k["y_true"] == 1).sum())

    recall_at_k = (
        float(selected_positives / total_positives) if total_positives > 0 else None
    )
    precision_at_k = (
        float(selected_positives / selected_count) if selected_count > 0 else None
    )
    return recall_at_k, precision_at_k, selected_count, selected_positives


def _evaluate_candidate_on_val(
    name: str,
    val_keys: pd.DataFrame,
    y_val: pd.Series,
    scores: np.ndarray,
    is_eligible: np.ndarray,
    weekly_capacity: int,
) -> dict[str, Any]:
    elig_mask = np.asarray(is_eligible, dtype=bool) & np.isfinite(scores)
    y_elig = y_val.to_numpy(dtype=int)[elig_mask]
    s_elig = np.asarray(scores, dtype=float)[elig_mask]

    has_both_classes = len(np.unique(y_elig)) == 2
    pr_auc: float | None = (
        float(average_precision_score(y_elig, s_elig)) if has_both_classes else None
    )

    recall_k, precision_k, sel_cnt, sel_pos = _compute_weekly_capacity_metrics(
        val_keys=val_keys,
        y_val=y_val,
        scores=scores,
        is_eligible=is_eligible,
        weekly_capacity=weekly_capacity,
    )

    return {
        "model_name": name,
        "role": "reference_baseline" if name == "baseline" else "ml_candidate",
        "eligible_val_rows": int(elig_mask.sum()),
        "total_val_rows": int(len(val_keys)),
        "eligible_positive_count": int((y_elig == 1).sum()),
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "recall_at_capacity": round(recall_k, 6) if recall_k is not None else None,
        "precision_at_capacity": round(precision_k, 6) if precision_k is not None else None,
        "alerts_selected_val": sel_cnt,
        "true_positives_in_alerts_val": sel_pos,
    }


def select_best_ml_model(
    val_keys: pd.DataFrame,
    y_val: pd.Series,
    baseline_scores: np.ndarray,
    baseline_eligible: np.ndarray,
    logistic_val_probs: np.ndarray,
    boosted_val_probs: np.ndarray,
    weekly_capacity: int,
) -> SelectionResult:
    """Compare baseline and both ML candidates on ``val_seen`` ONLY.

    Selection hierarchy among ML candidates (baseline is reference only):
    1. Highest ``recall_at_capacity`` on validation weeks.
    2. Tie-break: highest validation ``pr_auc``.
    3. Tie-break: highest validation ``precision_at_capacity``.
    4. Tie-break: simpler model (``logistic_regression`` preferred on exact tie).
    """
    if weekly_capacity <= 0:
        raise ValueError("weekly_capacity must be a positive integer.")

    data_eligible = np.asarray(baseline_eligible, dtype=bool)
    all_val_eligible = np.ones(len(val_keys), dtype=bool)

    candidate_metrics: dict[str, dict[str, Any]] = {
        "baseline": _evaluate_candidate_on_val(
            name="baseline",
            val_keys=val_keys,
            y_val=y_val,
            scores=baseline_scores,
            is_eligible=data_eligible,
            weekly_capacity=weekly_capacity,
        ),
        "logistic_regression": _evaluate_candidate_on_val(
            name="logistic_regression",
            val_keys=val_keys,
            y_val=y_val,
            scores=logistic_val_probs,
            is_eligible=all_val_eligible,
            weekly_capacity=weekly_capacity,
        ),
        "gradient_boosted_trees": _evaluate_candidate_on_val(
            name="gradient_boosted_trees",
            val_keys=val_keys,
            y_val=y_val,
            scores=boosted_val_probs,
            is_eligible=all_val_eligible,
            weekly_capacity=weekly_capacity,
        ),
    }

    limitations: list[str] = [
        "All validation metrics are computed on synthetic artificial data only.",
        "Synthetic metrics are NOT evidence of real-world predictive performance.",
    ]
    n_pos_val = int((y_val == 1).sum())
    n_neg_val = int((y_val == 0).sum())
    if n_pos_val == 0 or n_neg_val == 0:
        limitations.append(
            f"Validation split lacks both classes (pos={n_pos_val}, neg={n_neg_val}); "
            "PR-AUC could not be calculated."
        )
    elif n_pos_val < 10:
        limitations.append(
            f"Validation split has very few positive synthetic events (pos={n_pos_val}); "
            "ranking comparisons have high variance and may tie."
        )

    def _rank_key(model_name: str) -> tuple[float, float, float, int]:
        m = candidate_metrics[model_name]
        rec = -1.0 if m["recall_at_capacity"] is None else float(m["recall_at_capacity"])
        pr = -1.0 if m["pr_auc"] is None else float(m["pr_auc"])
        prec = -1.0 if m["precision_at_capacity"] is None else float(m["precision_at_capacity"])
        simplicity = 1 if model_name == "logistic_regression" else 0
        return (rec, pr, prec, simplicity)

    selected = max(ML_CANDIDATE_NAMES, key=_rank_key)
    rationale = (
        f"Selected '{selected}' among ML candidates using validation-only ranking "
        "hierarchy: (1) Recall at configured weekly crew capacity, (2) PR-AUC "
        "(where both classes exist), (3) Precision at capacity, (4) simpler "
        "model preference (logistic_regression) on exact tie. Baseline retained "
        "as a reference method only."
    )

    return SelectionResult(
        selected_model_name=selected,
        selection_rationale=rationale,
        candidate_metrics=candidate_metrics,
        limitations=tuple(limitations),
    )
