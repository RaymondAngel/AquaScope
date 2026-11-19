"""Check chemical validation, duplicate handling, split isolation, and dashboard behavior."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from solubility.chemistry import canonical_smiles, describe, parse_molecule
from solubility.data import DATA_PATH, TARGET, prepare_dataset
from solubility.models import predict_molecule, train_models


@pytest.mark.parametrize("smiles", ["", "invalid", "[Na+].[Cl-]", "[NH4+]", "O"])
def test_unsupported_chemistry_is_rejected(smiles):
    """Ensure unsupported or malformed input cannot silently produce a prediction."""
    with pytest.raises(ValueError):
        parse_molecule(smiles)


def test_descriptors_and_equivalent_structures():
    """Verify molecular weight, feature shape, and equivalent-SMILES normalization."""
    descriptors = describe("CCO")
    assert descriptors.shape == (8,)
    assert descriptors[0] == pytest.approx(46.069, abs=0.01)
    assert np.all(np.isfinite(descriptors))
    assert canonical_smiles("OCC") == canonical_smiles("CCO")


def test_preparation_excludes_target_derived_columns_and_deduplicates(tmp_path):
    """Catch target leakage and ensure equivalent molecules collapse before splitting."""
    path = tmp_path / "example.csv"
    pd.DataFrame({"smiles": ["CCO", "OCC", "CCC", "bad"], "Compound ID": ["a", "b", "c", "d"],
                  TARGET: [-1, -3, -4, -5], "ESOL predicted log solubility in mols per litre": [999] * 4}).to_csv(path, index=False)
    frame, features, targets, audit = prepare_dataset(path)
    assert len(frame) == 2
    assert audit["excluded_rows"] == 1
    ethanol = frame.index[frame.smiles == "CCO"][0]
    assert targets[ethanol] == -2
    np.testing.assert_allclose(features[ethanol], describe("CCO"))


@pytest.fixture(scope="module")
def experiment():
    """Train one real-data baseline experiment shared by integration checks."""
    if not DATA_PATH.exists():
        pytest.skip("Download the benchmark with python train.py --download first.")
    frame, features, targets, audit = prepare_dataset()
    return frame, features, targets, train_models(features, targets)


def test_split_isolation_scaling_and_baseline(experiment):
    """Check partition disjointness, train-only scaling, and useful held-out prediction."""
    frame, features, targets, bundle = experiment
    train, validation, test = [set(bundle[key]) for key in ["train", "validation", "test"]]
    assert not (train & validation or train & test or validation & test)
    assert train | validation | test == set(range(len(frame)))
    assert frame.smiles.is_unique
    np.testing.assert_allclose(bundle["scaler"].mean_, features[bundle["train"]].mean(axis=0))
    assert bundle["scores"]["Random forest"]["MAE"] < bundle["scores"]["Mean baseline"]["MAE"]
    predicted = predict_molecule(bundle, describe("CCO"))
    assert np.isfinite(predicted["Random forest"])


def test_dashboard_example_and_invalid_input(experiment):
    """Exercise the actual Streamlit app, including invalid-input feedback and benchmark rendering."""
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=120).run()
    assert not app.exception
    assert any(metric.label == "Random forest" for metric in app.metric)
    assert len(app.tabs) == 3
    app.text_input[0].set_value("not-a-molecule").run()
    assert not app.exception
    assert any("could not read" in message.value for message in app.info)


def test_all_functions_have_descriptions():
    """Enforce the project's promise that every Python function has an explanatory docstring."""
    files = [Path("app.py"), Path("train.py"), *Path("solubility").glob("*.py"), *Path("tests").glob("*.py")]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node), f"Missing function description: {path}:{node.name}"
