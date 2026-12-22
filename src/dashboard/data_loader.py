"""Strict, contract-validated prediction data loader for the Streamlit dashboard.

Security and isolation rules:
- Reads ONLY ``outputs/synthetic/dt_predictions.parquet`` (synthetic mode) OR
  ``outputs/real/dt_predictions.parquet`` (real mode).
- Never mixes synthetic and real files.
- Never silently falls back from real mode to synthetic mode.
- Never reads raw official datasets directly.
- Validates strictly against ``src.output_contract`` (exact 10 columns).
- Returns sanitized error messages that do not expose sensitive paths or raw rows.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.output_contract import OutputContractError, validate_output_dataframe

SYNTHETIC_MODE = "synthetic"
REAL_MODE = "real"
VALID_MODES: tuple[str, ...] = (SYNTHETIC_MODE, REAL_MODE)

SYNTHETIC_PREDICTIONS_REL = Path("outputs") / "synthetic" / "dt_predictions.parquet"
REAL_PREDICTIONS_REL = Path("outputs") / "real" / "dt_predictions.parquet"
SYNTHETIC_STATUS_REL = Path("outputs") / "synthetic" / "explainability_status.json"


@dataclass(frozen=True)
class LoadResult:
    """Safe result container for loading dashboard predictions."""

    ok: bool
    mode: str
    df: pd.DataFrame | None
    error_message: str | None
    last_refreshed_local: str | None
    file_mtime_local: str | None
    explainability_status: dict[str, Any] | None


def load_app_config(config_path: str | Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load YAML configuration safely without leaking host paths."""
    cfg_path = Path(config_path)
    if not cfg_path.exists() or not cfg_path.is_file():
        return None, "Project configuration file (config.yaml) is missing."
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except Exception:
        return None, "Project configuration file (config.yaml) could not be parsed."
    if not isinstance(data, dict):
        return None, "Project configuration file root must be a YAML mapping."
    return data, None


def check_real_mode_availability(
    config: dict[str, Any] | None,
    project_root: Path,
) -> tuple[bool, str]:
    """Determine whether Real mode is explicitly unlocked and ready."""
    if config is None:
        return False, "Real mode unavailable: configuration file could not be loaded."
    schema_mapping = config.get("schema_mapping")
    if not isinstance(schema_mapping, dict) or not schema_mapping:
        return (
            False,
            "Real mode is unavailable because official schema mappings in config.yaml "
            "are empty. Populate exact column names from the official Data Guide locally.",
        )
    real_path = project_root / REAL_PREDICTIONS_REL
    if not real_path.exists() or not real_path.is_file():
        return (
            False,
            "Real mode is unavailable because outputs/real/dt_predictions.parquet "
            "has not been generated locally yet.",
        )
    return True, "Real local prediction file is configured and available."


def _format_local_timestamp(epoch_seconds: float) -> str:
    return (
        dt.datetime.fromtimestamp(epoch_seconds)
        .astimezone()
        .strftime("%Y-%m-%d %H:%M:%S %Z")
    )


def _read_optional_explainability_status(
    project_root: Path,
    mode: str,
) -> dict[str, Any] | None:
    if mode != SYNTHETIC_MODE:
        return None
    status_path = project_root / SYNTHETIC_STATUS_REL
    if not status_path.exists():
        return None
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_predictions_for_mode(
    mode: str,
    project_root: str | Path,
    config: dict[str, Any] | None,
) -> LoadResult:
    """Load and strictly contract-validate predictions for the selected mode only."""
    root = Path(project_root)
    now_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    if mode not in VALID_MODES:
        return LoadResult(
            ok=False,
            mode=mode,
            df=None,
            error_message="Unsupported data source mode selected.",
            last_refreshed_local=now_str,
            file_mtime_local=None,
            explainability_status=None,
        )

    if mode == REAL_MODE:
        available, reason = check_real_mode_availability(config, root)
        if not available:
            return LoadResult(
                ok=False,
                mode=REAL_MODE,
                df=None,
                error_message=reason,
                last_refreshed_local=now_str,
                file_mtime_local=None,
                explainability_status=None,
            )
        target_path = root / REAL_PREDICTIONS_REL
        label_name = "outputs/real/dt_predictions.parquet"
    else:
        target_path = root / SYNTHETIC_PREDICTIONS_REL
        label_name = "outputs/synthetic/dt_predictions.parquet"

    if not target_path.exists() or not target_path.is_file():
        return LoadResult(
            ok=False,
            mode=mode,
            df=None,
            error_message=(
                f"Prediction file '{label_name}' was not found. "
                "Generate predictions locally before opening the dashboard."
            ),
            last_refreshed_local=now_str,
            file_mtime_local=None,
            explainability_status=None,
        )

    try:
        df = pd.read_parquet(target_path)
    except Exception:
        return LoadResult(
            ok=False,
            mode=mode,
            df=None,
            error_message=(
                f"Prediction file '{label_name}' could not be read as a valid Parquet file."
            ),
            last_refreshed_local=now_str,
            file_mtime_local=None,
            explainability_status=None,
        )

    try:
        validate_output_dataframe(df)
    except OutputContractError as exc:
        # Sanitize message: never dump raw rows or absolute filesystem paths
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        summary = " ".join(lines[:4])
        return LoadResult(
            ok=False,
            mode=mode,
            df=None,
            error_message=f"Schema validation failed for '{label_name}'. {summary}",
            last_refreshed_local=now_str,
            file_mtime_local=None,
            explainability_status=None,
        )

    mtime_str = _format_local_timestamp(target_path.stat().st_mtime)
    status_info = _read_optional_explainability_status(root, mode)

    return LoadResult(
        ok=True,
        mode=mode,
        df=df.copy(),
        error_message=None,
        last_refreshed_local=now_str,
        file_mtime_local=mtime_str,
        explainability_status=status_info,
    )
