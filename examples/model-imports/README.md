# Import and portable bundle examples

## Move a locally trained checkpoint

In **Checkpoints & inference**, select a checkpoint and **Download portable bundle**. The ZIP contains the model and a versioned manifest with its checksum, frozen graph, registered dataset versions, scripts and source lineage. Import it using **Import a model or portable checkpoint bundle**. Leave external metadata empty: the bundle contains its manifest.

Click **Inspect model metadata** before importing. Inspection reads metadata and checksums; it does not deserialize model objects. For sklearn bundles, explicitly approve that you trust the file before **Import inspected model**. Select the new imported checkpoint and run inference as usual. Checkpoints imported from a different workspace may refer to dataset IDs that need relinking before continued training. Bundles do not copy the original datasets.

## External scikit-learn model

Create a fitted estimator or a fitted sklearn Pipeline and save it with joblib. Use `sklearn.json` as the metadata template. Ordered feature names must match the model's raw input columns; a standalone estimator must already expect those raw inputs. Include fitted preprocessing in a sklearn Pipeline when needed. Raw files require metadata describing classification/regression and their features. All pickle-based imports require explicit trust because loading can execute Python code.

For example, from `apps/api` with the project's Python environment:

```python
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
x = pd.DataFrame({"x": [1., 2., 3.]})
joblib.dump(LinearRegression().fit(x, [10., 20., 30.]), "/tmp/example-regressor.joblib")
```

Import `/tmp/example-regressor.joblib` with the JSON metadata. Inference on `x\n7\n` should produce approximately 70. The API tests execute this scenario.

## External pix2pix weights

The supported factory is `nodeforge_pix2pix_unet_v1`, the application's U-Net architecture. Save its generator state dictionary as `.pt` or `.pth` and adapt `pix2pix.json` to the **actual** base filters, resolution, channels and pixel normalization. Different pix2pix implementations can use different module layouts; renaming the file does not make their weights compatible.

Native NodeForge `.pt` checkpoint files already contain their settings and can be imported without an external JSON manifest. Raw generator weights are inference-only. A full checkpoint is resumable only when it contains compatible generator/discriminator weights, optimizer states, random/shuffle state and completed epochs. Missing state is not fabricated. Select a compatible full checkpoint in the editor's resume control to train further.

The import tests cover strict architecture mismatch errors, single-image inference, native checkpoint resumption, bundle roundtrip predictions and rejection of unapproved pickle loading. ONNX, Safetensors, Skops and Keras adapters remain future work.
