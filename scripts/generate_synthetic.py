"""CLI entry point to generate Phase 2 synthetic data and predictions.

Run from the P4 project root:
    python scripts/generate_synthetic.py

All generated data is 100% artificial (seed 42) and strictly stored under
``data/synthetic/`` and ``outputs/synthetic/``. No real data is accessed, and
no ML model training or evaluation metrics are produced.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.output_contract import validate_output_file
from src.synthetic_generator import RANDOM_SEED, run_synthetic_pipeline


def main() -> None:
    """Run synthetic generation and validate the output contract."""
    artifacts = run_synthetic_pipeline(project_root=PROJECT_ROOT, seed=RANDOM_SEED)
    pred_df = validate_output_file(artifacts.predictions_path)

    band_counts = pred_df["risk_band"].value_counts().sort_index().to_dict()
    flag_counts = pred_df["data_flag"].value_counts().sort_index().to_dict()

    print("Synthetic generation completed (seed=42, artificial data only).")
    print(f"Source registry:      {artifacts.registry_path.relative_to(PROJECT_ROOT)}")
    print(f"Source observations:  {artifacts.observations_path.relative_to(PROJECT_ROOT)}")
    print(f"Source events:        {artifacts.events_path.relative_to(PROJECT_ROOT)}")
    print(f"Source labels:        {artifacts.labels_path.relative_to(PROJECT_ROOT)}")
    print(f"Predictions output:   {artifacts.predictions_path.relative_to(PROJECT_ROOT)}")
    print(f"Prediction rows:      {len(pred_df)}")
    print(f"Prediction columns:   {len(pred_df.columns)} ({list(pred_df.columns)})")
    print(f"Risk band counts:     {band_counts}")
    print(f"Data flag counts:     {flag_counts}")


if __name__ == "__main__":
    main()
