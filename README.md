# NodeForge ML

A local visual studio for building, saving, running and evaluating tabular, text and paired-image ML pipelines. It supports supervised and unsupervised models, forecasting, pix2pix, binary segmentation and paired restoration. 


## Start with Docker

Install Docker with Docker Compose, then run from the project root:

```bash
docker compose up --build --wait
```

- Application is accessible at [http://localhost:5173](http://localhost:5173)
- and API documentation at [http://localhost:8000/docs](http://localhost:8000/docs)

Stop with `docker compose down`.

## Quick first experiment

1. Click "Try the Iris example" in the editor. Alternatively, open "Datasets", upload a CSV, then click "Build a pipeline".
2. Click "Data Source" to choose a dataset, then "Target extractor" to choose the target column. Leave feature checkboxes empty to use all other columns, or select a subset.
3. Click "Train / test split", "Normalization", or "Train model" to change their parameters.
4. Give the pipeline a name. "Save" persists it; "Run pipeline" validates and saves it before queuing training.
5. Inspect results below the editor or in "Experiments". Compare completed runs, inspect logs and download predictions, a report, and the fitted model.

For regression, try the "Diabetes regression" sample in Datasets, or choose Regression in the model stage.

You can explore more pre-built pipelines in the "Example Gallery" tab.

## Some features in this app

- Interactive canvas with draggable stages, zoom, minimap, editable connections and stage configuration.
- Image sources: upload complete directories or provide local paths for lazy, batch-by-batch disk reads.
- CPU pix2pix training with a U-Net generator, conditional PatchGAN discriminator, adversarial + L1 loss, epoch/batch progress, loss curves and generated-image comparisons.
- Backend validation of node contracts, typed connections, cycles, missing stages, targets, features and model/task compatibility.
- Reproducible random splits, optional classification stratification, numeric mean/median imputation, optional standard scaling and categorical one-hot encoding.
- Classification: random forest, decision tree, logistic regression, SVM, k-NN, Gaussian naive Bayes, gradient boosting and MLP.
- Regression: random forest, decision tree, linear/ridge/lasso/elastic-net regression, SVR, k-NN, gradient boosting, quantile regression and MLP.
- Clustering, anomaly detection, PCA/SVD embeddings, numeric and text retrieval, and training-fitted TF-IDF text classifiers.
- Chronological forecasting with explicit history/horizon, rolling-origin evaluation and checkpoint inference from frozen training context.
- Binary U-Net segmentation with BCE/IoU/Dice, and paired U-Net restoration with L1/MAE/PSNR; image checkpoints support periodic saving and resume.
- Tree feature importance, prediction previews, run comparisons and immutable experiment snapshots.
- Downloads: `predictions.csv`, `report.json` and `model.joblib` (the fitted preprocessing and estimator together).




## Custom Python nodes

Add a "Python script" node, choose a `.py` file, inspect its declaration and connect its named ports. Example scripts are under [`apps/api/tests/fixtures/scripts`](apps/api/tests/fixtures/scripts), with a complete source/model/evaluator replacement graph in `apps/api/tests/fixtures/pipelines/custom-regression.json`.

The leading comment declares the contract, for example:

```python
# nodeforge: {"version":1,"inputs":{"data":"paired_data"},"outputs":{"data":"paired_data"}}
def run(inputs, context):
    return {"data": inputs["data"]}
```

Inspection parses declarations without executing code. Each run requires explicit approval because scripts execute with the API user's local permissions. Timeouts, cancellation and captured console logs are supported; a Python subprocess is not an OS security sandbox. `nodeforge_api.script_api` provides payload factories for local tabular sources, aligned pairs, model result metadata and predictions.



## Local development

Prerequisites: Node.js 24, Python 3.12 and uv 0.13.1.

API, in one terminal:

```bash
cd apps/api
uv sync --locked
uv run --locked uvicorn nodeforge_api.main:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

Frontend, in another terminal:

```bash
cd apps/web
npm ci
npm run dev
```

Vite forwards `/api` to `http://127.0.0.1:8000`. `API_PROXY_TARGET` can override that target. The API stores local data under `apps/api/data` by default; set `NODEFORGE_DATA_DIR` to use another directory. Keep that directory out of version control. For predictable local resource usage, set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`; Docker sets these automatically.

## Verify the application

Backend:

```bash
cd apps/api
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest
```

Frontend:

```bash
cd apps/web
npm ci
npm run format:check
npm run lint
npm run typecheck
npm test
npm run build
```






# Have fun on your coding journey

<a href="https://www.buymeacoffee.com/marchartley" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" style="height: 60px !important;width: 217px !important;" ></a>