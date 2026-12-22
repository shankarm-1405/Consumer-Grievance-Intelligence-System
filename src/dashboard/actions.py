"""Local advisory review persistence and Monday crew-list CSV export.

Rules:
- Engineer Approve/Reject decisions are stored strictly locally inside
  gitignored CSV files (``outputs/{mode}/engineer_decisions.csv``).
- Reject actions require a non-empty written reason.
- Duplicate submissions are prevented safely.
- Uses atomic temp-file replacement to protect existing decision records.
- Monday crew list CSV exports ONLY eligible ``HIGH`` and ``MEDIUM`` rows
  (excludes ``INSUFFICIENT DATA`` and ``LOW``) and never exposes raw DT IDs.
- All actions are advisory review records only — zero automatic crew dispatch.
"""

from __future__ import annotations

import datetime as dt
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.dashboard.data_loader import REAL_MODE, SYNTHETIC_MODE, VALID_MODES
from src.output_contract import MASKED_DT_REF_PATTERN

DECISION_COLUMNS: tuple[str, ...] = (
    "dt_ref",
    "prediction_date",
    "action",
    "reason",
    "recorded_at_local",
    "data_mode",
)

ADVISORY_EXPORT_LABEL: str = "ADVISORY INSPECTION LIST – REQUIRES ENGINEER REVIEW"


@dataclass(frozen=True)
class ActionResult:
    """Result of attempting to persist an engineer review decision."""

    ok: bool
    message: str


def _decision_log_path(mode: str, project_root: Path) -> Path:
    if mode not in VALID_MODES:
        raise ValueError("Invalid data source mode.")
    subdir = "synthetic" if mode == SYNTHETIC_MODE else "real"
    return project_root / "outputs" / subdir / "engineer_decisions.csv"


def load_decision_log(mode: str, project_root: str | Path) -> pd.DataFrame:
    """Load saved local review decisions for the active mode, or empty table."""
    root = Path(project_root)
    log_path = _decision_log_path(mode, root)
    if not log_path.exists():
        return pd.DataFrame(columns=list(DECISION_COLUMNS))
    try:
        df = pd.read_csv(log_path, dtype=str).fillna("")
    except Exception:
        return pd.DataFrame(columns=list(DECISION_COLUMNS))
    for col in DECISION_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[list(DECISION_COLUMNS)]


def save_engineer_decision(
    mode: str,
    project_root: str | Path,
    dt_ref: str,
    prediction_date: str,
    action: str,
    reason: str,
) -> ActionResult:
    """Persist an advisory Approve/Reject decision safely to a local CSV file."""
    if mode not in {SYNTHETIC_MODE, REAL_MODE}:
        return ActionResult(False, "Invalid data mode; decision not saved.")

    action_norm = action.strip().upper()
    if action_norm not in {"APPROVE", "REJECT"}:
        return ActionResult(False, "Unsupported decision action; expected APPROVE or REJECT.")

    dt_ref_clean = str(dt_ref).strip()
    if not MASKED_DT_REF_PATTERN.match(dt_ref_clean):
        return ActionResult(
            False,
            "Refusing to record decision: DT reference is not in masked format (DT-XXXX).",
        )

    pred_date_clean = str(prediction_date).strip()
    reason_clean = str(reason or "").strip()

    if action_norm == "REJECT" and not reason_clean:
        return ActionResult(
            False,
            "A written reason is required before rejecting an inspection recommendation.",
        )

    if action_norm == "APPROVE" and not reason_clean:
        reason_clean = "Engineer approved advisory inspection review."

    root = Path(project_root)
    log_path = _decision_log_path(mode, root)

    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing = load_decision_log(mode, root)

        # Prevent accidental duplicate submission for same (DT, date, action)
        if not existing.empty:
            dup_mask = (
                (existing["dt_ref"].astype(str) == dt_ref_clean)
                & (existing["prediction_date"].astype(str) == pred_date_clean)
                & (existing["action"].astype(str).str.upper() == action_norm)
            )
            if bool(dup_mask.any()):
                return ActionResult(
                    False,
                    f"Duplicate prevented: '{action_norm}' for {dt_ref_clean} on "
                    f"{pred_date_clean} is already recorded locally.",
                )

        timestamp_local = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        new_row = pd.DataFrame(
            [
                {
                    "dt_ref": dt_ref_clean,
                    "prediction_date": pred_date_clean,
                    "action": action_norm,
                    "reason": reason_clean,
                    "recorded_at_local": timestamp_local,
                    "data_mode": mode,
                }
            ],
            columns=list(DECISION_COLUMNS),
        )
        combined = pd.concat([existing, new_row], ignore_index=True)

        # Atomic write via temporary file in the same directory
        fd, tmp_name = tempfile.mkstemp(
            prefix=".decisions_", suffix=".tmp", dir=str(log_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                combined.to_csv(fh, index=False)
            os.replace(tmp_name, log_path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise
    except Exception:
        return ActionResult(
            False,
            "Unable to save decision to the local CSV log. Check folder permissions.",
        )

    return ActionResult(
        True,
        f"Recorded advisory {action_norm} decision locally for {dt_ref_clean} "
        f"({pred_date_clean}). No crew has been dispatched or scheduled.",
    )


def build_monday_crew_csv(
    df: pd.DataFrame,
    prediction_date: str | None = None,
) -> tuple[bytes, int]:
    """Generate downloadable Monday advisory crew CSV (HIGH and MEDIUM only).

    Explicitly excludes ``INSUFFICIENT DATA`` and ``LOW`` rows, and validates
    that every exported identifier is masked.
    """
    scoped = df.copy()
    if prediction_date is not None:
        scoped = scoped[scoped["prediction_date"].astype(str) == str(prediction_date)]

    eligible = scoped[scoped["risk_band"].astype(str).isin(["HIGH", "MEDIUM"])].copy()
    if not eligible.empty:
        # Verify masking before export
        for val in eligible["dt_ref"].astype(str):
            if not MASKED_DT_REF_PATTERN.match(val):
                raise ValueError("Refusing CSV export: unmasked DT identifier detected.")
        eligible = eligible.sort_values(
            by=["risk_score", "dt_ref"],
            ascending=[False, True],
            kind="mergesort",
            na_position="last",
        )

    export_df = pd.DataFrame(
        {
            "advisory_notice": [ADVISORY_EXPORT_LABEL] * len(eligible),
            "dt_ref": eligible["dt_ref"].astype(str).tolist(),
            "prediction_date": eligible["prediction_date"].astype(str).tolist(),
            "risk_band": eligible["risk_band"].astype(str).tolist(),
            "risk_score": [
                "" if pd.isna(v) else f"{float(v):.4f}"
                for v in eligible["risk_score"].tolist()
            ],
            "top_explanation": eligible["reason_1"].astype(str).tolist(),
            "data_flag": eligible["data_flag"].astype(str).tolist(),
        }
    )

    buf = io.StringIO()
    export_df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8"), int(len(export_df))
