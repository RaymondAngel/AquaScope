# Validation status

The validation results below describe the version that was checked on November 10, 2026. The optional
Neon feedback/monitoring layer and MLflow training integration were added afterward and have not yet
been validated or deployed. Do not treat the results below as verification of those additions.

Validated locally on November 10, 2026, on Windows with CPU execution and Python 3.11.18.

## Completed checks

- Downloaded and schema-validated the real Delaney/ESOL benchmark.
- Trained and evaluated the scikit-learn mean baseline and random forest, PyTorch network,
  and TensorFlow/Keras network with shared partitions.
- Ran the automated test suite: **10 passed**. Checks include invalid chemistry, descriptors,
  duplicate handling, target leakage, partition isolation, training-only scaling, useful baseline
  performance, Streamlit component rendering and invalid input, and function docstrings.
- Started the local Streamlit HTTP server successfully.
- Verified the HTTP health endpoint returned **200 / ok**.
- Exercised three-library mode through Streamlit AppTest: all three prediction cards rendered,
  both CSV download controls were present, molecule selection worked, and the benchmark
  selector successfully switched to TensorFlow without an application exception.

## Actual benchmark run

Dataset SHA-256: `8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189`

Of 1,128 source records, 59 were excluded by the supported-chemistry/target checks. The remaining
1,069 records became 1,059 unique canonical molecules after deduplication. The seed-42 split
contained 635 training molecules, 212 validation molecules, and 212 test molecules.

| Model | Test MAE (logS) | Test RMSE (logS) | Test R² |
| --- | ---: | ---: | ---: |
| Training-mean baseline | 1.788 | 2.212 | -0.034 |
| Random forest | 0.485 | 0.662 | 0.907 |
| PyTorch | 0.515 | 0.674 | 0.904 |
| TensorFlow / Keras | 0.524 | 0.691 | 0.899 |

These are real results from one random holdout, not external validation or a framework ranking.
Neural scores may vary with runtime/platform details. See README.md for scientific limitations.
The unrounded run report, package versions, and held-out predictions are in local `artifacts/`.
The exact installed package list is recorded in `requirements-lock.txt`.

## Verification limits

The in-app browser preview service returned “The browser access host is unavailable.”
Streamlit's AppTest was used for component and interaction checks; visual layout has not been
reviewed in a real browser, and no browser screenshots are included. Open http://localhost:8501
for a final visual review before capturing portfolio screenshots.
