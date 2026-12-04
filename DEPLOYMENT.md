# Publish AquaScope

AquaScope uses three separate services when the optional monitoring layer is enabled:

- **Cloudflare Pages** serves the static portfolio showcase from `showcase/`.
- **Render** runs the Python Streamlit application and handles feedback submissions.
- **Neon PostgreSQL** stores only explicitly submitted feedback and monitoring records.

The predictor and static showcase work without Neon. The feedback form and protected MLOps monitor
are disabled until `DATABASE_URL` and `AQUASCOPE_ADMIN_TOKEN` are configured on Render.

## Cloudflare Pages showcase

For direct upload, upload the contents of `showcase/` (or regenerate `aquascope-cloudflare.zip`)
to a Pages project. `index.html` must be at the upload root.

For Git integration, select this repository, use build command `exit 0`, and build output directory
`showcase`. Python is not needed for this static page. Do not put Neon credentials or the monitoring
access token in Cloudflare Pages settings or browser-side files; all database access belongs in the
Render backend.

The example selector displays precomputed predictions and metrics; it does not run inference in the
browser. The live-app button points to the Streamlit application configured in
`showcase/site-config.js`.

## Render Streamlit app

Create a Render Blueprint from `render.yaml`, or create a Python web service using its build and start
commands. Render builds the Python dependencies, downloads the Delaney dataset during build, and binds
Streamlit to Render's `PORT`. The default deployed mode uses scikit-learn; PyTorch and TensorFlow remain
optional because their dependencies are large.

To enable user feedback and monitoring, configure these Render environment variables:

- `DATABASE_URL`: a Neon PostgreSQL connection string. Use the pooled connection string for the running
  web service, keep it secret, and ensure its database role can create tables. The app creates its
  schema on first feedback submission.
- `AQUASCOPE_ADMIN_TOKEN`: a strong, private token used to unlock the MLOps monitor tab. It is not a
  database password and must not be committed to Git.

The feedback form stores the selected model's prediction, model version, inference time, descriptors,
range-excursion flag, helpful/not-helpful rating, and optional comment. It does not store raw SMILES or
request identity fields. Comments and notes are stored as entered, so users are asked not to include
names or confidential details. An optional measured logS value and context are user-reported and unverified. Users must
explicitly agree before submission. The dashboard counts only these submitted records, so it is not a
complete view of site traffic. Range excursions are a simple signal, not a statistical drift test.

The database persists feedback and monitoring rows; the app does not rely on Render's local filesystem
for these records. Render's free instance has resource and idle limitations; verify actual memory use
and first-load behavior before a presentation. Do not select a paid plan without reviewing its cost.

After the service is healthy, the Cloudflare live-app button is already configured in
`showcase/site-config.js`; change it only if the Render URL changes.

## Optional MLflow experiment tracking

Install `requirements-mlops.txt` and run `train.py --mlflow` to log offline benchmark parameters,
versions, held-out metrics, and `metrics.json`. Without `MLFLOW_TRACKING_URI`, MLflow writes locally
under `artifacts/mlruns`. Set the variable to a shared MLflow tracking server to centralize runs.
This does not install or deploy an MLflow server. A hosted MLflow setup needs a PostgreSQL backend
and durable artifact storage; Neon can provide the metadata database, but is not an artifact store.

## Local preview and regeneration

Run `.venv/Scripts/python.exe -m http.server 8765 --directory showcase` from the project root, then
open http://localhost:8765.

To regenerate molecule examples from the current local dataset and code, run
`.venv/Scripts/python.exe scripts/build_showcase.py`. It preserves `artifacts/metrics.json` and copies
that recorded report to the site. If you change the experiment, regenerate the report with
`train.py --neural` and update the displayed table to match it.

Only `showcase/` belongs in the Cloudflare upload. Never upload `.venv`, `.codex`, credentials, or the
entire workspace.

References: [Cloudflare Pages build configuration](https://developers.cloudflare.com/pages/configuration/build-configuration/),
[Render web services](https://render.com/docs/web-services),
[Render environment variables](https://render.com/docs/configure-environment-variables),
[Neon connection pooling](https://neon.com/docs/connect/connection-pooling).
