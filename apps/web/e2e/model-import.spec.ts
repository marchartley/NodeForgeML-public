import { test, expect } from "@playwright/test";
import { template } from "../src/types";

test("export a checkpoint bundle, inspect it, approve import and predict", async ({
  page,
  request,
}) => {
  const dataset = await (
    await request.post("/api/v1/datasets/sample/diabetes")
  ).json();
  const graph = template(dataset, "regression");
  const pipeline = await (
    await request.post("/api/v1/pipelines", {
      data: { name: "Browser model bundle", graph },
    })
  ).json();
  const run = await (
    await request.post("/api/v1/runs", { data: { pipeline_id: pipeline.id } })
  ).json();
  let originalId = "",
    importedId = "",
    inferenceId = "";
  try {
    await expect
      .poll(
        async () =>
          (await (await request.get(`/api/v1/runs/${run.id}`)).json()).status,
      )
      .toBe("succeeded");
    originalId = (await (await request.get("/api/v1/checkpoints")).json()).find(
      (c: { run_id: string }) => c.run_id === run.id,
    ).id;
    const bundle = await request.get(
      `/api/v1/checkpoints/${originalId}/bundle`,
    );
    expect(bundle.ok()).toBeTruthy();
    await page.goto("/");
    await page
      .getByRole("button", { name: "Checkpoints & inference", exact: true })
      .click();
    await page
      .getByText("Import a model or portable checkpoint bundle", {
        exact: true,
      })
      .click();
    await page.getByLabel("Import model file").setInputFiles({
      name: "portable.zip",
      mimeType: "application/zip",
      buffer: await bundle.body(),
    });
    await page
      .getByRole("button", { name: "Inspect model metadata", exact: true })
      .click();
    const importButton = page.getByRole("button", {
      name: "Import inspected model",
      exact: true,
    });
    await expect(importButton).toBeDisabled();
    await page.getByRole("checkbox", { name: /I trust this file/ }).check();
    const imported = page.waitForResponse(
      (response) =>
        response.url().endsWith("/api/v1/model-imports") &&
        response.request().method() === "POST",
    );
    await importButton.click();
    const result = await imported;
    expect(result.status()).toBe(201);
    importedId = (await result.json()).id;
    expect(importedId).not.toBe(originalId);
    await expect(
      page.getByLabel("Model checkpoint", { exact: true }),
    ).toHaveValue(importedId);
    await page
      .getByText("Saved graph, data versions and scripts", { exact: true })
      .click();
    await expect(page.locator(".checkpoint-summary pre")).toContainText(
      dataset.sha256,
    );
    const columns = dataset.columns
      .filter((c: { name: string }) => c.name !== "target")
      .map((c: { name: string }) => c.name);
    await page.getByLabel("Inference CSV").setInputFiles({
      name: "input.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        columns.join(",") + "\n" + columns.map(() => "0").join(",") + "\n",
      ),
    });
    const started = page.waitForResponse(
      (response) =>
        response.url().endsWith("/api/v1/inferences") &&
        response.request().method() === "POST",
    );
    await page
      .getByRole("button", { name: "Run inference", exact: true })
      .click();
    inferenceId = (await (await started).json()).id;
    await expect(
      page
        .getByRole("region", { name: "Inference results" })
        .getByRole("heading", { name: "Inference: succeeded" }),
    ).toBeVisible();
  } finally {
    if (inferenceId) await request.delete(`/api/v1/inferences/${inferenceId}`);
    await request.delete(`/api/v1/pipelines/${pipeline.id}`);
    await request.delete(`/api/v1/runs/${run.id}`);
    if (importedId) await request.delete(`/api/v1/checkpoints/${importedId}`);
    if (originalId) await request.delete(`/api/v1/checkpoints/${originalId}`);
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});
