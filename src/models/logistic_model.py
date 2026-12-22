"""Logistic Regression candidate model (Phase 5).

Fits a ``StandardScaler + LogisticRegression(class_weight='balanced')`` pipeline
strictly on ``train_seen`` rows with deterministic ``random_state=42``.

Coefficient interpretation note:
Because ``StandardScaler`` is fitted inside the pipeline on ``train_seen``,
model coefficients represent log-odds changes per 1 standard deviation of each
training-preprocessed feature. Strongly correlated rolling-window features
(7d/30d/90d) should not be interpreted causally in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED: int = 42


@dataclass(frozen=True)
class TrainedLogisticModel:
    """Fitted logistic regression pipeline and metadata."""

    pipeline: Pipeline
    feature_columns: tuple[str, ...]
    val_probabilities: np.ndarray
    metadata: dict[str, Any]


def train_logistic_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
) -> TrainedLogisticModel:
    """Fit balanced LogisticRegression on ``train_seen`` and score ``val_seen``."""
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    C=0.5,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    val_probs = np.asarray(pipeline.predict_proba(x_val)[:, 1], dtype=float)

    metadata: dict[str, Any] = {
        "model_name": "logistic_regression",
        "library": "scikit-learn",
        "library_version": sklearn.__version__,
        "estimator_class": "sklearn.linear_model.LogisticRegression",
        "class_weight_method": "class_weight='balanced' (train_seen only)",
        "scaler": "StandardScaler (fitted on train_seen only)",
        "random_state": random_state,
        "regularization_C": 0.5,
        "n_train_rows": int(len(x_train)),
        "n_features": int(x_train.shape[1]),
        "coefficient_note": (
            "Coefficients are on standardized train_seen scale; interpret cautiously "
            "due to collinear rolling-window features."
        ),
    }

    return TrainedLogisticModel(
        pipeline=pipeline,
        feature_columns=tuple(x_train.columns.tolist()),
        val_probabilities=val_probs,
        metadata=metadata,
    )


def save_logistic_model(model: TrainedLogisticModel, path: str | Path) -> Path:
    """Persist fitted logistic pipeline artifact with metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": model.pipeline,
            "feature_columns": list(model.feature_columns),
            "metadata": model.metadata,
        },
        out_path,
    )
    return out_path
