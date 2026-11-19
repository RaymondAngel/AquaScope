# Publish AquaScope

The `showcase/` directory is a complete static one-page site for Cloudflare Pages. Its example selector uses real precomputed random-forest predictions; it does not run Python in the browser. The full Streamlit application is deployed separately on Render. No database or Neon account is required.

## Cloudflare Pages

For direct upload, upload the contents of `showcase/` (or `aquascope-cloudflare.zip`) to a new Pages project in Cloudflare's Workers & Pages dashboard. `index.html` must be at the upload root. Cloudflare assigns a public `pages.dev` URL; a purchased domain is optional.

For Git integration, select this repository, use build command `exit 0`, and build output directory `showcase`. The generated assets are already included; Python is not needed to deploy the showcase.

## Render live demo

Push the project source to your own Git repository, then create a Render Blueprint from the included `render.yaml`, or create a Python web service using its build and start commands. The build fetches the Delaney dataset from its original source. No local environment, credentials, or raw dataset needs to be uploaded.

The default deployment includes the random forest and mean baseline. PyTorch and TensorFlow remain optional in the live application; installing `requirements-neural.txt` requires a suitably sized service. The showcase's recorded results include all three frameworks from the completed local experiment. Render's free instance has resource and idle limitations; verify actual memory use and first-load behavior before a presentation. Do not select a paid plan without reviewing its cost.

After the service is healthy, copy its public HTTPS URL into `showcase/site-config.js` as `window.AQUASCOPE_DEMO_URL`, then redeploy the Cloudflare site. This enables the live-app button. Until then, the page accurately says deployment is in preparation.

## Local preview and regeneration

Run `.venv/Scripts/python.exe -m http.server 8765 --directory showcase` from the project root, then open http://localhost:8765.

To regenerate molecule examples from the current local dataset and code, run `.venv/Scripts/python.exe scripts/build_showcase.py`. It preserves `artifacts/metrics.json` and copies that recorded report to the site. If you change the experiment, regenerate the full report with `train.py --neural` and update the displayed table to match it.

Only `showcase/` belongs in the Cloudflare upload. Never upload `.venv`, `.codex`, credentials, or the entire workspace.

References: https://developers.cloudflare.com/pages/framework-guides/deploy-anything/ and https://render.com/docs/web-services
