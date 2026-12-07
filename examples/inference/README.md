# Checkpoint and inference examples

## CSV without targets

1. Import `apps/api/tests/fixtures/linear.csv` in Datasets.
2. Import `apps/api/tests/fixtures/pipelines/regression-inverse.json`, replacing `$DATASET` with the imported dataset ID. This graph fits linear regression with training-fitted feature/target normalization and linked de-normalization.
3. Run it, then open **Checkpoints & inference** and select its final checkpoint.
4. Upload `examples/inference/new_linear.csv` and choose **Run inference**. Predictions should be approximately **307, 607, 907**, in original target units, even though the CSV has no target column.
5. Download `predictions.csv` and `report.json`, or open the checkpoint's saved graph/data/script provenance.

## Images and continued training

1. Upload `apps/web/e2e/fixtures/paired` as side-by-side pairs. The files are small deterministic examples, not a useful real-world training dataset.
2. Build a pix2pix pipeline. Select 64px, 8 base filters, 2 epochs and **Save every N epochs = 1**. Run it.
3. Open **Checkpoints & inference**. There should be an epoch 1 periodic checkpoint and epoch 2 final checkpoint.
4. Select either checkpoint. Upload a single file from `apps/web/e2e/fixtures/separate/input`, or select that whole directory. These files contain input images only; use **Each file is one input image**. Targets are not required.
5. Alternatively register a new image directory path in Datasets, choose **Registered dataset / directory path** in inference, and select it. Files are read lazily and checked against their registration metadata. For registered side-by-side data choose the correct input half.
6. Select epoch 1 and click **Continue training in editor**. The frozen pipeline opens as a new draft with that checkpoint selected and one additional epoch. Train it. Its new final checkpoint records epoch 2 and the parent checkpoint ID.

A checkpoint preserves architecture, preprocessing settings, weights, optimizer states, epoch history, random states, the frozen graph, script sources/hashes, library versions and all registered dataset metadata/fingerprints. Referenced external files are not copied into the checkpoint. Resuming on changed/new data creates a child checkpoint with its own data provenance. For an unchanged CPU pipeline, the automated test verifies that one epoch plus one resumed epoch gives exactly the same generator weights as two uninterrupted epochs.

The API tests execute these workflows with real fitted models. The browser test in `apps/web/e2e/inference.spec.ts` exercises checkpoint selection, provenance inspection and prediction from an unlabeled CSV.
