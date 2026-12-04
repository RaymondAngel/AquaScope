# AquaScope · Molecular Water Solubility

A chemistry machine-learning portfolio project: enter a molecular structure, view its drawing,
predict aqueous solubility, and compare scikit-learn, PyTorch, and TensorFlow on the same data.

Built with Python, RDKit, Streamlit, scikit-learn, PyTorch, TensorFlow/Keras, and Plotly.
Every Python function has a descriptive docstring. Start with `app.py` for the interface,
`solubility/chemistry.py` for chemistry, and `solubility/models.py` for the learning workflow.

## What you can demonstrate

- Enter a SMILES string or try caffeine, ethanol, aspirin, and naphthalene.
- See the RDKit molecular drawing and eight interpretable descriptors.
- Read predicted logS, mol/L, and g/L; export predictions to CSV.
- Compare a mean baseline, random forest, and optionally two small neural networks.
- Optionally submit anonymous prediction feedback and help build a small monitoring dataset.
- Inspect real held-out MAE, RMSE, R², and a measured-versus-predicted chart.
- Explain data preparation, scientific limits, and each library's responsibility.

## Start on this computer

The project-local Python environment, when installed, is `.venv`. Double-click
**Start AquaScope.cmd**, or use PowerShell from this folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.
If the data is missing, click **Download benchmark dataset** in the app.
The default mode runs a random forest and mean baseline. Select **Compare all three ML libraries**
in the sidebar for PyTorch and TensorFlow as well. Initial neural training takes longer.

## Fresh setup for someone cloning the project

Use 64-bit **Python 3.11** for a conservative common environment across the three ML libraries.
Install Python first if your `python` command opens the Microsoft Store.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --download
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To install and evaluate both neural frameworks:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-neural.txt
.\.venv\Scripts\python.exe train.py --neural
```

The neural dependencies are large. A CPU is sufficient; a GPU is not required.
On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## How the three libraries work together

```text
SMILES → RDKit → 8 molecular descriptors → fixed train/validation/test split
                                             │
                             scikit-learn training-only scaler
                                             │
                     ┌───────────────────────┼─────────────────────┐
                Random forest         PyTorch network      TensorFlow network
                     └───────────────────────┼─────────────────────┘
                               shared held-out test metrics
```

scikit-learn also supplies splitting, evaluation, and a training-mean reference model.
PyTorch and TensorFlow are alternative neural-network frameworks, evaluated independently.
They are not three required stages in one neural network.

The neural networks both have 32 and 16 ReLU hidden units and one numeric output.
They use Adam (learning rate 0.005), full-batch updates, up to 500 epochs, and validation
early stopping (patience 40). Framework initialization and implementation details differ;
matching architecture and seed do not guarantee identical results or strict reproducibility
across platforms. This is an illustrative comparison, not a tuned framework ranking.

## Chemistry and data

**Target:** logS = log10(solubility in mol/L). For example, −3 logS is 0.001 mol/L.
To convert to g/L, multiply mol/L by molecular weight in g/mol.

**Descriptors:** molecular weight, calculated LogP, topological polar surface area,
hydrogen-bond donors, hydrogen-bond acceptors, rotatable bonds, ring count, and aromatic atom fraction.

**Benchmark:** Delaney/ESOL, distributed by DeepChem. The original CSV has 1,128 records;
the app reports the actual retained count after filtering and deduplication. Unsupported structures
are excluded; duplicate canonical isomeric SMILES have their measured logS values averaged.
This is representation-based deduplication, not full tautomer or stereochemical normalization.
Only computed structural descriptors enter the models. Neither measured solubility nor the
CSV's precomputed ESOL predictions enter the feature matrix.

- Delaney, J. S. (2004). *ESOL: A Simple Model for Aqueous Solubility Based on Molecular Properties*.
  https://doi.org/10.1021/ci034243x
- DeepChem loader and download source:
  https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/delaney_datasets.py
- Download: https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv
- RDKit descriptor documentation: https://www.rdkit.org/docs/GettingStartedInPython.html

Data downloads on explicit request and stays local. A source URL and SHA-256 checksum are recorded
in `data/delaney.source.json`. Raw data is excluded from Git; upstream data retains its own rights.
Do not imply ownership of the benchmark or redistribute it under the project's code license.

## Evaluation and limitations

Partition proportions are approximately 60% training, 20% validation, 20% test (seed 42).
The scaler is fitted only on training molecules. Neural stopping uses validation loss, and the
test partition is reserved for reporting. The models displayed in the explorer are the same
training-fitted models used for those metrics; they are not subsequently refitted on all data.

MAE/RMSE are in logS units; lower is better. R² is unitless; higher is better and it can be negative.
The mean baseline checks whether the models improve on always guessing the training mean.

This is one random split, not cross-validation, scaffold validation, or external validation.
Related structures may appear across partitions. Do not describe the resulting scores as proof
of performance on new chemical families. Repeatedly using test scores to choose settings would
also make the test an informal tuning set; use a fresh external set for later validation.

The app does not model pH, temperature, ionization equilibria, crystal form, or measurement
protocol. Charged structures, fragments, and inorganic molecules are rejected. Descriptor-range
warnings detect some extrapolation but do not establish a reliable applicability domain.
No confidence interval is claimed. Estimates are for education and exploratory screening;
they are not validated laboratory measurements or a basis for safety decisions.

## MLOps and user feedback

The optional monitoring layer records a prediction only when a user explicitly submits the feedback form.
It stores the selected model, a dataset/config-derived model version, inference time, the eight descriptors,
whether any descriptor exceeded the training min/max, a helpful/not-helpful rating, and optional comments.
It does **not** store raw SMILES or ask for identity fields. Comments and measurement notes are stored as
entered, so users are asked not to include names or confidential details. Optional measured logS values
are user-reported and are not independently verified. The form explains what is stored before submission.

The protected **MLOps monitor** tab summarizes these opt-in records by model version, shows average
inference time and the share of recorded molecules outside training descriptor ranges, and summarizes
feedback. If users submit measured values, it reports MAE/RMSE against those values and labels them as
unverified. These counts represent submitted records, not all app traffic. Descriptor range excursions
are a simple warning signal, not a validated statistical drift detector. This project does not yet provide
automatic alerts, continuous verified accuracy monitoring, model retraining, or rollback.

To enable feedback and monitoring locally or on Render, configure `DATABASE_URL` with a Neon PostgreSQL
connection string and `AQUASCOPE_ADMIN_TOKEN` with a private dashboard password. Store both as environment
secrets; never commit real credentials. The app creates its two tables on the first submission. Use Neon's
pooled connection string for a service workload and ensure its database role can create tables. The core
predictor still runs when these values are absent; feedback storage and the dashboard stay disabled.

Offline experiment runs can optionally use MLflow. Install the optional dependencies and record a run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-mlops.txt
.\.venv\Scripts\python.exe train.py --download --mlflow
```

Use `--neural` to also compare PyTorch and TensorFlow. Without `MLFLOW_TRACKING_URI`, runs are stored
locally under `artifacts/mlruns`; set that variable to an MLflow tracking server to use a shared tracker.
The script logs run parameters, package versions in the report, held-out metrics, and the report artifact.
MLflow tracks offline experiments here; it is not connected to live prediction monitoring or a deployed
model registry. A shared MLflow deployment also needs durable artifact storage in addition to its database.

## Verify and capture evidence

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe train.py --neural
```

The training command creates local `artifacts/metrics.json`, `test_predictions.csv`, and
partition CSVs. The JSON records dataset checksum, package versions, exclusions, split sizes,
and actual scores. No fabricated benchmark values are included in the interface.
Tests cover chemical input handling, target leakage, duplicate normalization, split isolation,
training-only scaling, baseline improvement, Streamlit rendering, and function documentation.

Dependency ranges are in the requirements files. `requirements-lock.txt`, if present, records
the exact environment used for the included validation report. For an exact recreation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## Share as a portfolio project

See [LINKEDIN.md](LINKEDIN.md) for a post draft, a short demo script, and screenshot suggestions.
See [VALIDATION.md](VALIDATION.md) for the checks actually completed in this workspace.
Create a GitHub repository and upload the source files, documentation, and requirements;
`.gitignore` excludes the environment, downloaded dataset, and generated artifacts.
Review what you upload before publishing. This workspace does not publish to GitHub or LinkedIn automatically.

Future improvements: scaffold-split evaluation, repeated splits, calibrated uncertainty,
an external validation set, statistically tested drift monitoring, verified measurement collection,
alerts, and more complete chemistry standardization.
