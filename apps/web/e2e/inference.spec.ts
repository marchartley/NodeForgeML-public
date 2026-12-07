import { test, expect } from "@playwright/test";
import { template } from "../src/types";
import definitions from "../src/ports.json" with { type: "json" };

test("checkpoint lineage and inference from an unlabeled CSV", async ({
  page,
  request,
}) => {
  const uploaded = await request.post("/api/v1/datasets", {
    multipart: {
      file: {
        name: "linear.csv",
        mimeType: "text/csv",
        buffer: Buffer.from(
          "x,target\n" +
            Array.from({ length: 40 }, (_, i) => `${i},${3 * i + 7}`).join(
              "\n",
            ),
        ),
      },
    },
  });
  const dataset = await uploaded.json();
  const graph = template(dataset, "regression");
  graph.nodes.find((n) => n.id === "preprocess")!.params.normalize_targets =
    true;
  graph.nodes.find((n) => n.kind === "model")!.params.algorithm =
    "linear_regression";
  graph.nodes.push({
    id: "denormalize",
    kind: "denormalize",
    params: {},
    position: { x: 1600, y: 400 },
  });
  graph.edges = graph.edges.filter((e) => e.target !== "evaluate");
  graph.edges.push(
    {
      id: "inverse-data",
      source: "model",
      sourceHandle: "predictions",
      target: "denormalize",
      targetHandle: "predictions",
    },
    {
      id: "inverse-transform",
      source: "preprocess",
      sourceHandle: "transform",
      target: "denormalize",
      targetHandle: "transform",
    },
    {
      id: "inverse-evaluate",
      source: "denormalize",
      sourceHandle: "predictions",
      target: "evaluate",
      targetHandle: "predictions",
    },
  );
  const body = { name: "Inference regression", graph };
  const saved = await (
    await request.post("/api/v1/pipelines", { data: body })
  ).json();
  const run = await (
    await request.post("/api/v1/runs", { data: { pipeline_id: saved.id } })
  ).json();
  let checkpointId = "",
    inferenceId = "";
  try {
    await expect
      .poll(
        async () =>
          (await (await request.get(`/api/v1/runs/${run.id}`)).json()).status,
      )
      .toBe("succeeded");
    const checkpoints = await (await request.get("/api/v1/checkpoints")).json();
    checkpointId = checkpoints.find(
      (c: { run_id: string }) => c.run_id === run.id,
    ).id;
    // Built-in port declarations must agree across API and editor.
    expect(await (await request.get("/api/v1/ports")).json()).toEqual(
      definitions,
    );
    await page.goto("/");
    await page
      .getByRole("button", { name: "Checkpoints & inference", exact: true })
      .click();
    await page
      .getByLabel("Model checkpoint", { exact: true })
      .selectOption(checkpointId);
    await page
      .getByText("Saved graph, data versions and scripts", { exact: true })
      .click();
    await expect(page.locator(".checkpoint-summary pre")).toContainText(
      dataset.sha256,
    );
    await page.getByLabel("Inference CSV").setInputFiles({
      name: "unlabeled.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("x\n100\n"),
    });
    const started = page.waitForResponse(
      (r) =>
        r.url().endsWith("/api/v1/inferences") &&
        r.request().method() === "POST",
    );
    await page
      .getByRole("button", { name: "Run inference", exact: true })
      .click();
    inferenceId = (await (await started).json()).id;
    const results = page.getByRole("region", { name: "Inference results" });
    await expect(
      results.getByRole("heading", { name: "Inference: succeeded" }),
    ).toBeVisible();
    await expect(
      results.getByText("1 predictions", { exact: true }),
    ).toBeVisible();
    await expect(
      results.getByRole("link", { name: "predictions.csv", exact: true }),
    ).toBeVisible();
    const predictions = await (
      await request.get(`/api/v1/inferences/${inferenceId}`)
    ).json();
    expect(predictions.result.predictions[0].predicted).toBeCloseTo(307);
    await page.reload();
    await page
      .getByRole("button", { name: "Checkpoints & inference", exact: true })
      .click();
    await expect(
      page.getByRole("heading", { name: "Inference history", exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Inference regression · succeeded/ }),
    ).toBeVisible();
  } finally {
    if (inferenceId) await request.delete(`/api/v1/inferences/${inferenceId}`);
    await request.delete(`/api/v1/pipelines/${saved.id}`);
    await request.delete(`/api/v1/runs/${run.id}`);
    if (checkpointId)
      await request.delete(`/api/v1/checkpoints/${checkpointId}`);
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});

test("pix2pix checkpoint predicts a single input image and resumes in the editor", async ({
  page,
  request,
}) => {
  const datasetResponse = await request.post("/api/v1/datasets/images/path", {
    data: {
      name: "Checkpoint browser images",
      path: "/datasets/paired",
      pairing_layout: "side_by_side",
    },
  });
  expect(datasetResponse.ok()).toBeTruthy();
  const dataset = await datasetResponse.json();
  const graph = template(dataset, "image_translation");
  graph.nodes.find((n) => n.id === "preprocess")!.params.image_size = 64;
  const model = graph.nodes.find((n) => n.kind === "model")!;
  model.params.epochs = 2;
  model.params.base_filters = 8;
  model.params.checkpoint_interval = 1;
  const saved = await (
    await request.post("/api/v1/pipelines", {
      data: { name: "Browser checkpoint pix2pix", graph },
    })
  ).json();
  const run = await (
    await request.post("/api/v1/runs", { data: { pipeline_id: saved.id } })
  ).json();
  const runIds = [run.id],
    pipelineIds = [saved.id];
  let inferenceId = "";
  try {
    await expect
      .poll(
        async () =>
          (await (await request.get(`/api/v1/runs/${run.id}`)).json()).status,
        { timeout: 30_000 },
      )
      .toBe("succeeded");
    const checkpoints = (
      await (await request.get("/api/v1/checkpoints")).json()
    ).filter((c: { run_id: string }) => c.run_id === run.id);
    const periodic = checkpoints.find((c: { epoch: number }) => c.epoch === 1);
    const final = checkpoints.find((c: { final: boolean }) => c.final);
    await page.goto("/");
    await page
      .getByRole("button", { name: "Checkpoints & inference", exact: true })
      .click();
    await page
      .getByLabel("Model checkpoint", { exact: true })
      .selectOption(final.id);
    await page
      .getByLabel("Inference images")
      .setInputFiles("e2e/fixtures/separate/input/pair-0.png");
    const prediction = page.waitForResponse(
      (r) => r.url().endsWith("/inferences") && r.request().method() === "POST",
    );
    await page
      .getByRole("button", { name: "Run inference", exact: true })
      .click();
    inferenceId = (await (await prediction).json()).id;
    const results = page.getByRole("region", { name: "Inference results" });
    await expect(
      results.getByRole("heading", { name: "Inference: succeeded" }),
    ).toBeVisible();
    await expect(
      results.getByRole("img", { name: /Prediction for/ }),
    ).toBeVisible();
    await expect(
      results.getByRole("link", { name: "generated_images.zip", exact: true }),
    ).toBeVisible();
    await page
      .getByLabel("Model checkpoint", { exact: true })
      .selectOption(periodic.id);
    await page
      .getByRole("button", { name: "Continue training in editor", exact: true })
      .click();
    await expect(page.getByLabel("Resume from checkpoint")).toHaveValue(
      periodic.id,
    );
    await expect(page.getByLabel("Epochs", { exact: true })).toHaveValue("1");
    const saving = page.waitForResponse(
      (r) => r.url().endsWith("/pipelines") && r.request().method() === "POST",
    );
    const resuming = page.waitForResponse(
      (r) => r.url().endsWith("/runs") && r.request().method() === "POST",
    );
    await page
      .getByRole("button", { name: "Run pipeline", exact: true })
      .click();
    pipelineIds.push((await (await saving).json()).id);
    const resumed = await (await resuming).json();
    runIds.push(resumed.id);
    await expect
      .poll(
        async () =>
          (await (await request.get(`/api/v1/runs/${resumed.id}`)).json())
            .status,
        { timeout: 30_000 },
      )
      .toBe("succeeded");
    const child = (
      await (await request.get("/api/v1/checkpoints")).json()
    ).find((c: { run_id: string }) => c.run_id === resumed.id);
    expect(child.parent_checkpoint_id).toBe(periodic.id);
    expect(child.epoch).toBe(2);
  } finally {
    if (inferenceId) await request.delete(`/api/v1/inferences/${inferenceId}`);
    for (const id of pipelineIds)
      await request.delete(`/api/v1/pipelines/${id}`);
    for (const id of runIds) await request.delete(`/api/v1/runs/${id}`);
    const checkpoints = (
      await (await request.get("/api/v1/checkpoints")).json()
    ).filter((c: { run_id: string }) => runIds.includes(c.run_id));
    for (const c of checkpoints)
      await request.delete(`/api/v1/checkpoints/${c.id}`);
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});
