"""Download, validate, and prepare the public Delaney/ESOL benchmark."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from solubility.chemistry import canonical_smiles, describe

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "delaney.csv"
DATA_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
TARGET = "measured log solubility in mols per litre"


def download_dataset(path: Path = DATA_PATH) -> Path:
    """Fetch the benchmark over HTTPS on explicit request and record its checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATA_URL, timeout=60) as response:
        content = response.read(2_000_000)
    # Validate the response before replacing an existing local dataset.
    from io import BytesIO
    frame = pd.read_csv(BytesIO(content))
    if not {"smiles", TARGET, "Compound ID"}.issubset(frame.columns) or len(frame) < 100:
        raise ValueError("The download does not match the expected Delaney dataset.")
    path.write_bytes(content)
    path.with_suffix(".source.json").write_text(json.dumps({
        "url": DATA_URL, "sha256": hashlib.sha256(content).hexdigest(),
        "downloaded_rows": len(frame),
    }, indent=2), encoding="utf-8")
    return path


def prepare_dataset(path: Path = DATA_PATH):
    """Keep supported structures, average duplicate targets, and return aligned arrays.

    Canonical molecules are deduplicated before splitting, preventing the same
    structure from appearing in both training and test partitions.
    """
    raw = pd.read_csv(path)
    rows = []
    for _, row in raw.iterrows():
        try:
            smiles = canonical_smiles(row["smiles"])
            target = float(row[TARGET])
            if np.isfinite(target):
                rows.append({"smiles": smiles, "name": str(row["Compound ID"]), "logS": target})
        except (ValueError, TypeError):
            continue
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No supported molecules were found in the dataset.")
    frame = frame.groupby("smiles", as_index=False).agg(name=("name", "first"), logS=("logS", "mean"))
    features = np.vstack([describe(smiles) for smiles in frame.smiles])
    audit = {"source_rows": len(raw), "supported_rows_before_deduplication": len(rows),
             "unique_molecules": len(frame), "excluded_rows": len(raw) - len(rows)}
    return frame, features, frame.logS.to_numpy(), audit
