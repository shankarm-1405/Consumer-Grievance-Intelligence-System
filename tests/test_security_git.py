"""Phase 9 security, privacy, static scan, and Git hygiene tests."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.actions import build_monday_crew_csv

REQUIRED_GITIGNORE_ENTRIES: tuple[str, ...] = (
    "data/",
    "outputs/real/",
    "outputs/synthetic/",
    "models/",
    "*.csv",
    "*.parquet",
    "*.xlsx",
    "*.joblib",
    "*.pkl",
    "*.log",
    ".venv/",
    "__pycache__/",
    ".pytest_cache/",
)

FORBIDDEN_NETWORK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bimport\s+(requests|httpx|urllib\.request|boto3|openai)\b"),
    re.compile(r"\bfrom\s+(requests|httpx|urllib\.request|boto3|openai|google\.genai)\s+import\b"),
    re.compile(r"\b(AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,})\b"),
)


def _python_source_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for root_file in ("app.py", "evaluate.py", "reproduce.py"):
        p = PROJECT_ROOT / root_file
        if p.exists():
            files.append(p)
    for folder in ("src", "scripts"):
        d = PROJECT_ROOT / folder
        if d.exists():
            files.extend(sorted(d.rglob("*.py")))
    return files


def test_gitignore_contains_all_required_exclusions() -> None:
    gi_path = PROJECT_ROOT / ".gitignore"
    assert gi_path.exists()
    lines = {
        line.strip()
        for line in gi_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing = [entry for entry in REQUIRED_GITIGNORE_ENTRIES if entry not in lines]
    assert not missing, f"Missing .gitignore entries: {missing}"


def test_no_external_api_calls_or_hardcoded_secrets_in_source() -> None:
    for py_file in _python_source_files():
        text = py_file.read_text(encoding="utf-8")
        for pat in FORBIDDEN_NETWORK_PATTERNS:
            assert not pat.search(text), f"Forbidden network/secret pattern in {py_file.name}"


def test_real_directories_empty_and_schema_mapping_unpopulated() -> None:
    assert not any((PROJECT_ROOT / "data" / "real").iterdir())
    assert not any((PROJECT_ROOT / "outputs" / "real").iterdir())
    assert not (PROJECT_ROOT / "outputs" / "real" / "results.json").exists()
    assert not (PROJECT_ROOT / "outputs" / "real" / "dt_predictions.parquet").exists()


def test_results_json_contains_no_dt_identifiers() -> None:
    res_path = PROJECT_ROOT / "outputs" / "synthetic" / "results.json"
    if not res_path.exists():
        return
    raw = res_path.read_text(encoding="utf-8")
    assert not re.search(r"DT-\d{4,}", raw)


def test_crew_export_rejects_unmasked_identifiers() -> None:
    bad_df = pd.DataFrame(
        {
            "dt_ref": ["REAL_ASSET_ABC"],
            "prediction_date": ["2025-07-08"],
            "risk_score": [0.9],
            "risk_band": ["HIGH"],
            "data_flag": ["OK"],
            "reason_1": ["r1"],
        }
    )
    try:
        build_monday_crew_csv(bad_df)
    except ValueError:
        return
    raise AssertionError("build_monday_crew_csv must reject unmasked DT identifiers.")


def test_git_tracks_no_sensitive_data_or_artifacts() -> None:
    if not (PROJECT_ROOT / ".git").exists():
        return
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(PROJECT_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip().replace("\\", "/") for line in proc.stdout.splitlines() if line.strip()]
    forbidden_prefixes = ("data/", "outputs/real/", "outputs/synthetic/", "models/")
    forbidden_suffixes = (".csv", ".parquet", ".xlsx", ".joblib", ".pkl", ".log")
    for f in tracked:
        assert not f.startswith(forbidden_prefixes), f"Forbidden tracked path: {f}"
        assert not f.lower().endswith(forbidden_suffixes), f"Forbidden tracked file type: {f}"
