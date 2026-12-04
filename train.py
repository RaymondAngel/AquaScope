"""Command-line training and export for reproducible portfolio evidence."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import pandas as pd

from solubility.data import DATA_PATH, download_dataset, prepare_dataset
from solubility.models import SEED, train_models


def main():
    """Download data if requested, evaluate models, and save scores plus held-out predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the public benchmark first.")
    parser.add_argument("--neural", action="store_true", help="Include both PyTorch and TensorFlow networks.")
    parser.add_argument("--mlflow", action="store_true", help="Log this offline benchmark run to MLflow.")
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
    if args.mlflow:
        try:
            import mlflow
        except ImportError as error:
            parser.error("MLflow is optional. Install it with: pip install -r requirements-mlops.txt")
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            tracking_uri = (output / "mlruns").resolve().as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("AquaScope offline benchmark")
        with mlflow.start_run(run_name="neural" if args.neural else "random-forest"):
            mlflow.set_tags({"project": "AquaScope", "evaluation_scope": "offline_holdout",
                             "dataset_sha256": report["data_sha256"]})
            mlflow.log_params({"seed": SEED, "include_neural": args.neural,
                               "train_size": len(bundle["train"]),
                               "validation_size": len(bundle["validation"]),
                               "test_size": len(bundle["test"]),
                               "feature_count": len(bundle["training_min"]),
                               "random_forest_estimators": 300,
                               "random_forest_min_samples_leaf": 2,
                               "neural_hidden_layers": "32,16" if args.neural else "not_run"})
            metric_names = {"Random forest": "random_forest", "Mean baseline": "mean_baseline",
                            "PyTorch": "pytorch", "TensorFlow": "tensorflow"}
            metrics = {f"{metric_names[model]}.{name.lower().replace('²', '2')}": value
                       for model, values in bundle["scores"].items()
                       for name, value in values.items()}
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(output / "metrics.json"), artifact_path="evaluation")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
