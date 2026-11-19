"""Command-line training and export for reproducible portfolio evidence."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import pandas as pd

from solubility.data import DATA_PATH, download_dataset, prepare_dataset
from solubility.models import SEED, train_models


def main():
    """Download data if requested, evaluate models, and save scores plus held-out predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the public benchmark first.")
    parser.add_argument("--neural", action="store_true", help="Include both PyTorch and TensorFlow networks.")
    args = parser.parse_args()
    if args.download:
        download_dataset()
    if not DATA_PATH.exists():
        parser.error("No dataset found. Run again with --download.")
    frame, features, targets, audit = prepare_dataset()
    bundle = train_models(features, targets, include_neural=args.neural)
    output = Path("artifacts")
    output.mkdir(exist_ok=True)
    packages = ["numpy", "pandas", "scikit-learn", "rdkit", "streamlit"]
    if args.neural:
        packages += ["torch", "tensorflow"]
    report = {"seed": SEED, "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
              "audit": audit, "split_sizes": {key: len(bundle[key]) for key in ["train", "validation", "test"]},
              "versions": {name: importlib.metadata.version(name) for name in packages}, "scores": bundle["scores"]}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions = frame.iloc[bundle["test"]].copy()
    for name, values in bundle["predictions"].items():
        predictions[name] = values
    predictions.to_csv(output / "test_predictions.csv", index=False)
    for partition in ["train", "validation", "test"]:
        frame.iloc[bundle[partition]].to_csv(output / f"{partition}_molecules.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
