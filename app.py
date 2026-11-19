"""Streamlit interface for AquaScope, a chemistry machine-learning portfolio demo."""

import hashlib
import importlib.util

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from rdkit.Chem import Draw

from solubility.chemistry import FEATURES, canonical_smiles, describe, parse_molecule
from solubility.data import DATA_PATH, download_dataset, prepare_dataset
from solubility.models import predict_molecule, train_models

st.set_page_config(page_title="AquaScope | Molecular solubility", page_icon="⚗️", layout="wide")

EXAMPLES = {
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Ethanol": "CCO",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Naphthalene": "c1ccc2ccccc2c1",
    "Custom molecule": "",
}


@st.cache_resource(show_spinner=False)
def load_experiment(dataset_hash, include_neural):
    """Cache a trained experiment by dataset content and selected framework mode."""
    frame, features, targets, audit = prepare_dataset()
    bundle = train_models(features, targets, include_neural=include_neural)
    return frame, features, targets, audit, bundle


def show_prediction(frame, bundle):
    """Render validated molecular input, structure, predictions, and scope indicators."""
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Explore a molecule")
        example = st.selectbox("Choose an example", list(EXAMPLES))
        smiles = st.text_input("Molecular structure · SMILES", value=EXAMPLES[example],
                               help="SMILES is a text representation of a molecular structure. Ethanol is CCO.")
        st.caption("Choose an example or replace the text with your own neutral organic molecule.")
    try:
        mol = parse_molecule(smiles)
        descriptors = describe(smiles)
    except ValueError as error:
        with right:
            st.info(str(error))
        return
    with right:
        st.image(Draw.MolToImage(mol, size=(560, 250)), caption="Structure rendered by RDKit")
    predictions = predict_molecule(bundle, descriptors)
    st.subheader("Predicted aqueous solubility")
    columns = st.columns(len(predictions))
    for column, (name, value) in zip(columns, predictions.items()):
        with column:
            st.metric(name, f"{value:.2f} logS")
            st.caption(f"≈ {10 ** value:.3g} mol/L · {10 ** value * descriptors[0]:.3g} g/L")
    st.caption("logS = log₁₀(solubility in mol/L). A change of 1 logS means a tenfold change in solubility.")
    known = frame[frame.smiles == canonical_smiles(smiles)]
    if not known.empty:
        index = known.index[0]
        partition = "training" if index in bundle["train"] else "validation" if index in bundle["validation"] else "test"
        st.info(f"This molecule occurs in the benchmark's {partition} partition. Its recorded mean measured "
                f"value is {known.iloc[0].logS:.2f} logS. Use the benchmark tab for overall held-out performance.")
    outside = (descriptors < bundle["training_min"]) | (descriptors > bundle["training_max"])
    if outside.any():
        st.warning("Outside the training range for: " + ", ".join(np.array(FEATURES)[outside]) +
                   ". Treat this extrapolation cautiously.")
    st.caption("Being within descriptor ranges does not establish reliability. No calibrated uncertainty interval is provided.")
    with st.expander("Inspect the chemistry inputs"):
        st.dataframe(pd.DataFrame({"Descriptor": FEATURES, "Value": descriptors}), hide_index=True, width="stretch")
    export = pd.DataFrame([{"model": name, "smiles": canonical_smiles(smiles), "predicted_logS": value,
                            "predicted_mol_per_L": 10 ** value, "predicted_g_per_L": 10 ** value * descriptors[0]}
                           for name, value in predictions.items()])
    st.download_button("Download predictions · CSV", export.to_csv(index=False), "aquascope_predictions.csv", "text/csv")


def show_benchmark(frame, targets, audit, bundle):
    """Display real held-out metrics, parity plots, data exclusions, and downloadable results."""
    st.subheader("One dataset. Shared partitions. Comparable results.")
    st.write("Every model uses the same eight molecular descriptors. The split is 60% training, "
             "20% validation, and 20% test with seed 42. Neural networks stop using validation loss only.")
    columns = st.columns(3)
    for column, label, partition in zip(columns, ["Training molecules", "Validation molecules", "Test molecules"],
                                        ["train", "validation", "test"]):
        column.metric(label, len(bundle[partition]))
    metrics = pd.DataFrame(bundle["scores"]).T.rename_axis("Model").reset_index()
    st.dataframe(metrics.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R²": "{:.3f}"}),
                 hide_index=True, width="stretch")
    st.caption("Lower MAE/RMSE is better; higher R² is better. MAE/RMSE are in logS units. "
               "The mean baseline always predicts the training-set average.")
    selected = st.selectbox("Model to inspect", list(bundle["models"]))
    test = bundle["test"]
    points = pd.DataFrame({"Measured logS": targets[test], "Predicted logS": bundle["predictions"][selected],
                           "Molecule": frame.iloc[test].name.to_numpy()})
    figure = px.scatter(points, x="Measured logS", y="Predicted logS", hover_name="Molecule",
                        template="plotly_white", color_discrete_sequence=["#0d9488"],
                        title=f"{selected} · held-out predictions")
    limits = [float(points.iloc[:, :2].min().min()), float(points.iloc[:, :2].max().max())]
    figure.add_shape(type="line", x0=limits[0], y0=limits[0], x1=limits[1], y1=limits[1],
                     line={"dash": "dash", "color": "#94a3b8"})
    figure.update_layout(height=440)
    st.plotly_chart(figure, width="stretch")
    st.caption("The dashed line marks perfect agreement. These are measured results from this run, not example scores.")
    st.download_button("Download benchmark metrics · CSV", metrics.to_csv(index=False), "aquascope_metrics.csv", "text/csv")
    st.warning("This is a single random holdout, not an external or scaffold-split validation. "
               "Related structures can occur across partitions; performance on new chemical families may be worse.")
    with st.expander("Dataset preparation audit"):
        st.json(audit)
        st.write("Unsupported structures are excluded. Equivalent canonical SMILES are grouped before splitting "
                 "and their measured values averaged. The provided ESOL predictions are never used as inputs.")


def show_method():
    """Explain the libraries, scientific limits, and reproducible portfolio narrative."""
    st.subheader("What each library contributes")
    st.markdown("""
| Library | Responsibility |
| --- | --- |
| RDKit | Validate molecules, draw structures, and calculate eight descriptors. |
| scikit-learn | Split data, scale inputs, train the random forest and mean baseline, and evaluate every model. |
| PyTorch | Train a small neural network with 32 and 16 hidden units. |
| TensorFlow / Keras | Train a comparable neural network independently. |

PyTorch and TensorFlow are alternatives here. Their predictions are compared side by side;
one network does not feed the other. Identical architectures do not imply identical learned
weights or scores: framework initialization and training details differ.

**What the prediction means.** The target is log₁₀ aqueous solubility in mol/L. The g/L
conversion multiplies mol/L by molecular weight. A predicted logS of −3 corresponds to
0.001 mol/L. This is an estimate learned from a historical benchmark, not a physical simulation.

**Scientific scope.** This prototype does not model pH, temperature, ionization equilibria,
crystal form, or experimental protocol. It rejects charged and disconnected structures.
It is an educational screening demonstration, not a validated laboratory decision tool.

**Data credit.** Delaney, J. S. (2004), *ESOL: A Simple Model for Aqueous Solubility Based
on Molecular Properties*. [DOI: 10.1021/ci034243x](https://doi.org/10.1021/ci034243x).
Dataset distributed through [DeepChem's Delaney loader](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/delaney_datasets.py).
""")


def main():
    """Coordinate dataset setup, optional framework selection, and the dashboard tabs."""
    st.caption("CHEMISTRY × MACHINE LEARNING")
    st.title("AquaScope")
    st.markdown("### Explore how molecular structure relates to water solubility.")
    st.write("An interpretable chemistry demo comparing classical machine learning with neural networks.")
    with st.sidebar:
        st.header("Experiment settings")
        available = all(importlib.util.find_spec(name) is not None for name in ["torch", "tensorflow"])
        neural = st.checkbox("Compare all three ML libraries", value=False, disabled=not available)
        if not available:
            st.caption("For PyTorch + TensorFlow, install requirements-neural.txt and restart the app.")
        st.caption("First training takes a moment. Results are cached for this dataset and model selection.")
        st.divider()
        st.markdown("**Target:** logS, mol/L\n\n**Data:** Delaney / ESOL\n\n**Split seed:** 42")
        st.caption("Educational prototype · no laboratory validation")
    if not DATA_PATH.exists():
        st.info("Download the public benchmark once to begin. After setup, the app runs with local data.")
        if st.button("Download benchmark dataset", type="primary"):
            try:
                with st.spinner("Downloading and validating benchmark…"):
                    download_dataset()
                st.rerun()
            except Exception as error:
                st.error(f"Download failed: {error}. Check your connection and retry.")
        return
    try:
        dataset_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
        with st.spinner("Preparing chemistry descriptors and training models…"):
            frame, features, targets, audit, bundle = load_experiment(dataset_hash, neural)
    except Exception as error:
        st.error(f"Experiment could not start: {error}")
        st.info("Check the setup instructions in README.md. You can turn off the neural comparison to run the baseline app.")
        return
    predict_tab, benchmark_tab, method_tab = st.tabs(["Molecule explorer", "Model benchmark", "How it works"])
    with predict_tab:
        show_prediction(frame, bundle)
    with benchmark_tab:
        show_benchmark(frame, targets, audit, bundle)
    with method_tab:
        show_method()
    st.divider()
    st.caption("AquaScope · Molecular solubility through the lens of machine learning · Predictions are estimates")


if __name__ == "__main__":
    main()
