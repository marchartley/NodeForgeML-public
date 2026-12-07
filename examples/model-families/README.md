# CPU model examples

Run from the repository root:

```sh
python3 examples/model-families/prepare_data.py --download-sms
```

This creates CSV files in `datasets/model-families/` (ignored by Git). Omit
`--download-sms` to generate only deterministic offline smoke data. The SMS
archive is checksum-pinned; `--sms-archive /path/to/archive.zip` also works.
The downloaded corpus is about 199 KB compressed and contains 5,574 messages.

The SMS corpus is **Almeida, T. & Hidalgo, J. (2011), SMS Spam Collection**,
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection),
[DOI:10.24432/C5CC84](https://doi.org/10.24432/C5CC84), licensed **CC BY 4.0**.
The preparation script records the source, checksum, license and attribution
alongside the converted CSV. Keep that attribution when redistributing it.

To execute every stored recipe and check new-data inference automatically:

```sh
python3 examples/model-families/run_examples.py --api http://localhost:8000 --cleanup
```

Omit `--cleanup` to keep these datasets, pipelines, runs and checkpoints in your
workspace. The runner prints task metrics and prediction previews. On the
downloaded SMS dataset, the deterministic held-out smoke run reached 97.2%
accuracy; this random split is an integration check, not an independent benchmark.

Import a CSV in Datasets. In the editor, choose the dataset and configure the
following recipe. Stored executable graphs are also available in
[`apps/api/tests/fixtures/pipelines`](../../apps/api/tests/fixtures/pipelines):
replace `$DATASET` with the imported ID and POST the JSON to `/api/v1/pipelines`.
The files are the same graphs exercised by backend tests.

| Recipe / stored graph | Data | Extractor | Model |
| --- | --- | --- | --- |
| `family-clustering.json` | `clusters.csv` | Features `x,y`; no target | Clustering / k-means |
| `family-anomaly_detection.json` | `clusters.csv` | Features `x,y`; no target | Anomaly detection / Isolation forest |
| `family-dimensionality_reduction.json` | `clusters.csv` | Features `x,y`; no target | Dimensionality reduction / PCA |
| `family-retrieval.json` | `clusters.csv` | Features `x,y`; no target | Retrieval / nearest neighbors |
| `family-forecasting.json` | `forecast.csv` | Feature `value`; target `target`; chronological split | Forecasting / lagged ridge; history 4, horizon 3 |
| `family-regression.json` | `regression.csv` | Features `x,y`; target `target` | Regression / ridge |
| `family-text_classification.json` | `sms.csv` or `text-smoke.csv` | Feature `text`; target `target` | Text classification / TF-IDF + logistic regression |

For text retrieval, use the text graph, clear the target, change task to Retrieval
and algorithm to TF-IDF cosine search. **Omit Normalization for TF-IDF models**:
the model fits its vectorizer on training text and saves it in the checkpoint.
Numeric recipes share the training normalization with testing data. Splitting,
normalization and evaluation remain optional. Classification also supports SVM,
k-NN, Gaussian naive Bayes, gradient boosting and MLP; regression adds
ridge/lasso/elastic net, SVR, k-NN, boosting, quantile regression and MLP.

After running, open the checkpoint in Models and upload a new CSV with the
selected feature columns and no target column. Embedding predictions have one
column per component. Retrieval returns ranked source sample IDs and distances;
those IDs refer to the immutable training snapshot, not incoming row numbers.
Checkpoint bundles preserve the graph, fitted transformations, model parameters,
data signatures and script provenance. Batch estimators produce a final
checkpoint and do not support incremental resume.

Clustering metrics describe structure, not label accuracy. DBSCAN uses a
nearest-core-within-eps rule for unseen samples; hierarchical clustering uses
nearest training cluster centroids. These are explicit inductive extensions to
algorithms that normally assign labels only during fitting. Isolation forest and
one-class SVM return `-1` for anomalies and `1` for inliers. Silhouette is absent
when there are too few non-noise clusters. Synthetic datasets verify software
behavior; they do not establish predictive quality on real applications.

Forecasting requires CSV rows sorted by time. Chronological splitting preserves
that order; random splitting is rejected. History counts observed rows ending at
the current origin, and horizon counts rows into the future. A target at row
`t + horizon` is predicted from inputs through row `t`. Testing uses rolling
origins: earlier testing observations may enter later windows, while future rows
never enter an earlier prediction. Metrics exclude the final `horizon` rows,
whose future targets are unavailable. Inference treats new rows as a chronological
continuation of the saved training history. Separate jobs start from that same
frozen history; they do not update the checkpoint. The model exposes its history,
horizon and number of fitted windows in the result. This is a CPU ridge baseline;
seasonal, probabilistic and neural forecasters remain future work.

## Image segmentation and restoration

```sh
python3 examples/model-families/prepare_images.py
```

This creates 20 deterministic input/target PNG pairs for each task under
`datasets/model-families/images/`. Synthetic noisy rectangles provide a repeatable
software smoke test without external image licensing or large downloads.

In Datasets, choose **Use local paths** and **Separate input and output**. With the
default Docker mount, use these API-visible paths:

| Task | Input path | Target path | Stored recipe |
| --- | --- | --- | --- |
| Binary segmentation | `/datasets/model-families/images/segmentation/inputs` | `/datasets/model-families/images/segmentation/outputs` | `family-image_segmentation.json` |
| Paired restoration | `/datasets/model-families/images/restoration/inputs` | `/datasets/model-families/images/restoration/outputs` | `family-image_restoration.json` |

Set the model task in the editor, or POST the stored recipe with `$DATASET`
replaced. For segmentation, configure **one output channel** and **Nearest** target
interpolation on the connected Normalization nodes. The stored recipes already
set this up at 64px with eight base filters and one epoch for quick CPU tests.
Input and output channels are independent. Segmentation trains U-Net with binary
cross-entropy on logits, interprets target intensity above half range as foreground,
and returns masks at probability threshold 0.5. Evaluation reports global IoU,
Dice and pixel accuracy (an empty prediction and empty mask score 1 for IoU/Dice).
This baseline handles binary masks, not multiclass or instance annotations.

Restoration trains U-Net with L1 reconstruction and reports MAE/PSNR on paired
held-out targets. Supply noisy/degraded inputs and aligned clean outputs. Its
output resolution is the configured image size, so it is not a native-resolution
super-resolution model. Neither baseline uses a discriminator loss.

Both tasks support image upload/path datasets, side-by-side or separate pairs,
optional splitting/normalization/evaluation, live loss charts, periodic and final
checkpoints, resume, portable native bundles and single-image/directory inference.
They reuse the existing U-Net checkpoint container (reported as `pix2pix` format),
while the task and training algorithm are stored separately and checked on resume.
The model's preprocessing and exact graph/data provenance remain attached.
