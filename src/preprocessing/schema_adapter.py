"""Config-driven schema adapter separating synthetic and official schemas.

Strict rules:
- Never silently guess official dataset column names.
- Never modify ``config.yaml`` with assumed mappings.
- If ``config.yaml`` ``schema_mapping`` is empty, real-data execution refuses
  to run and lists the missing configuration categories.
- The internal synthetic schema is strictly isolated from the official schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REQUIRED_MAPPING_CATEGORIES: tuple[str, ...] = (
    "transformer_id",
    "observation_timestamp",
)

OPTIONAL_MAPPING_CATEGORIES: tuple[str, ...] = (
    "load",
    "rated_load",
    "temperature",
    "voltage",
    "oil_test_fields",
    "fault_events",
    "repair_events",
    "failure_events",
    "target_label",
)

ALL_MAPPING_CATEGORIES: tuple[str, ...] = (
    REQUIRED_MAPPING_CATEGORIES + OPTIONAL_MAPPING_CATEGORIES
)


class SchemaAdapterError(ValueError):
    """Raised when schema mapping configuration or dataset columns are invalid."""


@dataclass(frozen=True)
class CanonicalSchema:
    """Validated mapping from abstract pipeline roles to source column names."""

    is_synthetic: bool
    transformer_id: str
    observation_timestamp: str
    load: str | None = None
    rated_load: str | None = None
    temperature: tuple[str, ...] = field(default_factory=tuple)
    voltage: str | None = None
    oil_test_fields: tuple[str, ...] = field(default_factory=tuple)
    event_timestamp: str | None = None
    event_type: str | None = None
    fault_event_label: str | None = None
    repair_event_label: str | None = None
    failure_event_label: str | None = None
    fault_events: str | None = None
    repair_events: str | None = None
    failure_events: str | None = None
    target_label: str | None = None


def _as_str_or_none(value: Any, category: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise SchemaAdapterError(
        f"Mapping category '{category}' must be a non-empty string or null."
    )


def _as_str_tuple(value: Any, category: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) and value.strip():
        return (value.strip(),)
    if isinstance(value, list):
        items: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise SchemaAdapterError(
                    f"Mapping category '{category}' list entries must be non-empty strings."
                )
            items.append(item.strip())
        return tuple(items)
    raise SchemaAdapterError(
        f"Mapping category '{category}' must be a string, list of strings, or null."
    )


def load_schema_mapping(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load ``schema_mapping`` from YAML configuration without modifying it."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise SchemaAdapterError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise SchemaAdapterError("Configuration root must be a YAML mapping.")
    raw = data.get("schema_mapping")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SchemaAdapterError("config.yaml 'schema_mapping' must be a mapping.")
    return raw


def build_real_schema_adapter(config_path: str | Path = "config.yaml") -> CanonicalSchema:
    """Build a schema adapter strictly from user-provided ``config.yaml`` mappings.

    Refuses to run when ``schema_mapping`` is empty or omits required keys.
    """
    mapping = load_schema_mapping(config_path)
    if not mapping:
        raise SchemaAdapterError(
            "Real-data schema adapter refused to run: 'schema_mapping' in "
            f"'{config_path}' is empty. Populate exact column names from the "
            "official Data Guide locally before running on real data. "
            f"Required categories: {list(REQUIRED_MAPPING_CATEGORIES)}. "
            f"Optional categories: {list(OPTIONAL_MAPPING_CATEGORIES)}."
        )

    missing_required = [
        cat for cat in REQUIRED_MAPPING_CATEGORIES if not mapping.get(cat)
    ]
    if missing_required:
        raise SchemaAdapterError(
            "Real-data schema adapter refused to run: missing required "
            f"mapping categories: {missing_required}."
        )

    transformer_id = _as_str_or_none(mapping.get("transformer_id"), "transformer_id")
    observation_timestamp = _as_str_or_none(
        mapping.get("observation_timestamp"), "observation_timestamp"
    )
    assert transformer_id is not None and observation_timestamp is not None

    return CanonicalSchema(
        is_synthetic=False,
        transformer_id=transformer_id,
        observation_timestamp=observation_timestamp,
        load=_as_str_or_none(mapping.get("load"), "load"),
        rated_load=_as_str_or_none(mapping.get("rated_load"), "rated_load"),
        temperature=_as_str_tuple(mapping.get("temperature"), "temperature"),
        voltage=_as_str_or_none(mapping.get("voltage"), "voltage"),
        oil_test_fields=_as_str_tuple(mapping.get("oil_test_fields"), "oil_test_fields"),
        fault_events=_as_str_or_none(mapping.get("fault_events"), "fault_events"),
        repair_events=_as_str_or_none(mapping.get("repair_events"), "repair_events"),
        failure_events=_as_str_or_none(mapping.get("failure_events"), "failure_events"),
        target_label=_as_str_or_none(mapping.get("target_label"), "target_label"),
    )


def build_synthetic_schema() -> CanonicalSchema:
    """Return the isolated internal schema for Phase 2 synthetic Parquet files.

    These column names correspond exclusively to ``data/synthetic/*.parquet``
    and MUST NOT be treated as official hackathon dataset column names.
    """
    return CanonicalSchema(
        is_synthetic=True,
        transformer_id="dt_ref",
        observation_timestamp="obs_date",
        load="load_kva",
        rated_load="rated_load_kva",
        temperature=("oil_temp_c", "winding_temp_c"),
        voltage="voltage_dev_pct",
        oil_test_fields=("oil_bdv_kv", "oil_moisture_ppm"),
        event_timestamp="event_date",
        event_type="event_type",
        fault_event_label="FAULT",
        repair_event_label="REPAIR",
        failure_event_label="FAILURE",
        target_label="failure_within_30d",
    )


def validate_columns_exist(
    df: pd.DataFrame,
    required_columns: list[str],
    context: str,
) -> None:
    """Fail clearly if any configured column is absent from ``df``."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise SchemaAdapterError(
            f"{context}: configured column(s) not found in input table: {missing}."
        )


def normalize_timestamp_series(series: pd.Series, context: str) -> tuple[pd.Series, int]:
    """Parse timestamps cleanly and handle mixed/aware timezones explicitly.

    Timezone-aware timestamps are converted to UTC and stripped to naive UTC
    timestamps so all historical interval comparisons share a single reference.

    Returns:
        Tuple of ``(normalized_naive_datetime_series, invalid_parse_count)``.
    """
    non_null_before = int(series.notna().sum())
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        parsed = series.dt.tz_convert("UTC").dt.tz_localize(None)
    elif pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
    else:
        parsed = pd.to_datetime(series, errors="coerce", utc=True).dt.tz_localize(None)

    valid_after = int(parsed.notna().sum())
    invalid_count = max(0, non_null_before - valid_after)
    if non_null_before > 0 and valid_after == 0:
        raise SchemaAdapterError(
            f"{context}: zero valid timestamps parsed out of {non_null_before} non-null values."
        )
    return parsed, invalid_count


def validate_observations_table(df: pd.DataFrame, schema: CanonicalSchema) -> None:
    """Verify all configured observation-table columns exist."""
    cols = [schema.transformer_id, schema.observation_timestamp]
    for opt in (schema.load, schema.rated_load, schema.voltage):
        if opt is not None:
            cols.append(opt)
    cols.extend(schema.temperature)
    cols.extend(schema.oil_test_fields)
    validate_columns_exist(df, cols, context="Observations table")


def validate_events_table(df: pd.DataFrame, schema: CanonicalSchema) -> None:
    """Verify configured event-table columns exist."""
    if schema.event_timestamp is None or schema.event_type is None:
        raise SchemaAdapterError(
            "Events table schema requires both 'event_timestamp' and 'event_type'."
        )
    validate_columns_exist(
        df,
        [schema.transformer_id, schema.event_timestamp, schema.event_type],
        context="Events table",
    )
