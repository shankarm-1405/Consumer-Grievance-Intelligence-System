"""Gradient-boosted tree candidate model (Phase 5).

Preferred backend:
- ``lightgbm.LGBMClassifier`` if LightGBM is installed and imports cleanly.

Explicit documented fallback (never silent):
- ``sklearn.ensemble.HistGradientBoostingClassifier`` using balanced sample
  weights computed strictly from ``train_seen`` labels and passed to ``fit()``.

If neither implementation is available, raises ``ImportError`` cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

RANDOM_SEED: int = 42


@dataclass(frozen=True)
class TrainedBoostedModel:
    """Fitted gradient-boosted model artifact and implementation audit."""

    estimator: Any
    feature_columns: tuple[str, ...]
    val_probabilities: np.ndarray
    metadata: dict[str, Any]


def _resolve_backend() -> tuple[str, str, str | None]:
    """Explicitly determine available boosting backend without silent switching."""
    try:
        import lightgbm as lgb  # type: ignore[import-not-found]

        return ("lightgbm", str(lgb.__version__), None)
    except Exception as lgb_exc:
        lgb_reason = f"LightGBM unavailable ({type(lgb_exc).__name__}: {lgb_exc})"

    try:
        import sklearn
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401

        return ("sklearn_hgb", str(sklearn.__version__), lgb_reason)
    except Exception as sk_exc:
        raise ImportError(
            "Neither LightGBM nor scikit-learn HistGradientBoostingClassifier is "
            f"available. LightGBM error: {lgb_reason}. scikit-learn error: {sk_exc}."
        ) from sk_exc


def train_boosted_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
) -> TrainedBoostedModel:
    """Fit regularized gradient-boosted classifier strictly on ``train_seen``."""
    backend, version, fallback_reason = _resolve_backend()

    if backend == "lightgbm":
        import lightgbm as lgb  # type: ignore[import-not-found]

        estimator = lgb.LGBMClassifier(
            n_estimators=60,
            learning_rate=0.05,
            num_leaves=7,
            max_depth=3,
            min_child_samples=5,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
        )
        estimator.fit(x_train, y_train)
        val_probs = np.asarray(estimator.predict_proba(x_val)[:, 1], dtype=float)
        metadata: dict[str, Any] = {
            "model_name": "gradient_boosted_trees",
            "library": "lightgbm",
            "library_version": version,
            "estimator_class": "lightgbm.LGBMClassifier",
            "fallback_used": False,
            "fallback_reason": None,
            "class_weight_method": "class_weight='balanced' (train_seen only)",
            "random_state": random_state,
            "n_train_rows": int(len(x_train)),
            "n_features": int(x_train.shape[1]),
        }
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.utils.class_weight import compute_sample_weight

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train.to_numpy(dtype=int),
        )
        estimator = HistGradientBoostingClassifier(
            max_iter=60,
            learning_rate=0.05,
            max_leaf_nodes=7,
            max_depth=3,
            min_samples_leaf=5,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=random_state,
        )
        estimator.fit(x_train, y_train, sample_weight=sample_weights)
        val_probs = np.asarray(estimator.predict_proba(x_val)[:, 1], dtype=float)
        metadata = {
            "model_name": "gradient_boosted_trees",
            "library": "scikit-learn",
            "library_version": version,
            "estimator_class": "sklearn.ensemble.HistGradientBoostingClassifier",
            "fallback_used": True,
            "fallback_reason": fallback_reason,
            "class_weight_method": "compute_sample_weight('balanced', y_train) passed to fit()",
            "random_state": random_state,
            "n_train_rows": int(len(x_train)),
            "n_features": int(x_train.shape[1]),
        }

    return TrainedBoostedModel(
        estimator=estimator,
        feature_columns=tuple(x_train.columns.tolist()),
        val_probabilities=val_probs,
        metadata=metadata,
    )


def save_boosted_model(model: TrainedBoostedModel, path: str | Path) -> Path:
    """Persist fitted boosted tree artifact with backend metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": model.estimator,
            "feature_columns": list(model.feature_columns),
            "metadata": model.metadata,
        },
        out_path,
    )
    return out_path
