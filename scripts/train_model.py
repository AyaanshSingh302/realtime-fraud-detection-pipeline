"""CLI script to train and evaluate the Scikit-learn fraud & anomaly model bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Settings
from app.ml.trainer import train_and_save_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud + anomaly detection models.")
    parser.add_argument("--samples", type=int, default=8000, help="Synthetic training dataset size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    settings = Settings()
    settings.ensure_directories()
    bundle = train_and_save_bundle(
        model_path=settings.model_path,
        metadata_path=settings.metadata_path,
        n_samples=args.samples,
        seed=args.seed,
        model_version=settings.app_version,
    )
    print(json.dumps(bundle["metrics"], indent=2))


if __name__ == "__main__":
    main()
