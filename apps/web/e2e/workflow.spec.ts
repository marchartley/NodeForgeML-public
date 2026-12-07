import { expect, test } from "@playwright/test";

const prefix = `Browser test ${Date.now()}`;
const pipelineIds: string[] = [];
const datasetIds: string[] = [];
const runIds: string[] = [];

test.afterAll(async ({ request }) => {
  for (const id of pipelineIds) await request.delete(`/api/v1/pipelines/${id}`);
  for (const id of runIds) await request.delete(`/api/v1/runs/${id}`);
  for (const id of datasetIds) await request.delete(`/api/v1/datasets/${id}`);
});

test("Iris quickstart configures the first pipeline", async ({
  page,
  request,
}) => {
  const existing = await (await request.get("/api/v1/datasets")).json();
  test.skip(
    existing.length > 0,
    "Quickstart is displayed only in an empty workspace",
  );
  await page.goto("/");
  const sample = page.waitForResponse((response) =>
    response.url().endsWith("/datasets/sample/iris"),
  );
  await page.getByRole("button", { name: "Try the Iris example" }).click();
  datasetIds.push((await (await sample).json()).id);
  await expect(page.getByLabel("Pipeline name")).toHaveValue(
    "Iris classification",
  );
  await expect(page.getByLabel("Target column")).toHaveValue("target");
  await expect(page.locator(".react-flow__node")).toHaveCount(7);
});

test("CSV upload, visual editing, saving, real training and evaluation", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(
    page.getByRole("textbox", { name: "Pipeline name" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Datasets", exact: true }).click();
  const content =
    "length,width,color,target\n" +
    Array.from(
      { length: 80 },
      (_, i) =>
        `${i},${i % 7},${i % 2 ? "red" : "blue"},${i % 2 ? "yes" : "no"}`,
    ).join("\n");
  const upload = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/v1/datasets") &&
      response.request().method() === "POST",
  );
  await page.getByLabel("Upload CSV dataset").setInputFiles({
    name: `${prefix}.csv`,
    mimeType: "text/csv",
    buffer: Buffer.from(content),
  });
  datasetIds.push((await (await upload).json()).id);
  await expect(page.getByText("Column types & data quality")).toBeVisible();
  await page.getByRole("button", { name: "Build a pipeline" }).click();
  await page.getByLabel("Pipeline name").fill(prefix);
  await expect(page.locator(".react-flow__node")).toHaveCount(7);
  await expect(page.locator(".react-flow__edge")).toHaveCount(8);
  await page.getByLabel("Target column").selectOption("target");
  await page
    .locator(".react-flow__node")
    .filter({ hasText: "Train model" })
    .click();
  await page.getByLabel("Algorithm").selectOption("logistic_regression");
  await page.getByRole("button", { name: "Remove stage" }).click();
  await page.getByRole("button", { name: "Validate", exact: true }).click();
  await expect(
    page.getByText("evaluate: connect required input 'predictions'."),
  ).toBeVisible();
  await page.getByRole("button", { name: "Train model", exact: true }).click();
  await page.getByRole("button", { name: "Connect stages" }).click();
  await expect(page.locator(".react-flow__edge")).toHaveCount(8);
  const saved = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/v1/pipelines") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Save", exact: true }).click();
  pipelineIds.push((await (await saved).json()).id);
  await expect(page.getByText("Saved locally", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByLabel("Pipeline name")).toHaveValue(prefix);
  const started = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/v1/runs") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Run pipeline" }).click();
  runIds.push((await (await started).json()).id);
  const detail = page.getByRole("region", { name: "Run details" });
  await expect(detail.getByText("Accuracy", { exact: true })).toBeVisible();
  await expect(
    detail.getByRole("heading", { name: "Confusion matrix" }),
  ).toBeVisible();
  await expect(detail.getByText("Root mean squared error")).toHaveCount(0);
  const download = page.waitForEvent("download");
  await detail.getByRole("link", { name: "predictions.csv" }).click();
  expect((await download).suggestedFilename()).toContain("predictions.csv");
  await detail.getByRole("button", { name: "Execution log" }).click();
  await expect(
    detail.getByText("Run completed.", { exact: false }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Experiments", exact: true }).click();
  await page
    .getByRole("checkbox", { name: /^Compare run/ })
    .first()
    .check();
  await expect(
    page.getByRole("heading", { name: "Compare selected runs" }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("sample regression workflow produces held-out error metrics", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Datasets", exact: true }).click();
  const sample = page.waitForResponse((response) =>
    response.url().includes("/datasets/sample/diabetes"),
  );
  await page.getByRole("button", { name: /Diabetes regression/ }).click();
  const dataset = await (await sample).json();
  datasetIds.push(dataset.id);
  await page
    .getByRole("button", { name: "Open dataset diabetes.csv", exact: true })
    .click();
  await page.getByRole("button", { name: "Build a pipeline" }).click();
  await page.getByLabel("Pipeline name").fill(`${prefix} regression`);
  await page
    .locator(".react-flow__node")
    .filter({ hasText: "Train model" })
    .click();
  await expect(page.getByLabel("Learning task")).toHaveValue("regression");
  await page.getByLabel("Algorithm").selectOption("linear_regression");
  const saved = page.waitForResponse(
    (response) =>
      response.url().endsWith("/pipelines") &&
      response.request().method() === "POST",
  );
  const started = page.waitForResponse(
    (response) =>
      response.url().endsWith("/runs") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Run pipeline" }).click();
  pipelineIds.push((await (await saved).json()).id);
  runIds.push((await (await started).json()).id);
  const detail = page.getByRole("region", { name: "Run details" });
  await expect(
    detail.getByText("Root mean squared error", { exact: true }),
  ).toBeVisible();
  await expect(detail.getByText("R² score", { exact: true })).toBeVisible();
  await expect(detail.getByText("Predictions", { exact: true })).toBeVisible();
});

test("workspace remains usable on a small screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(
    page.getByRole("button", { name: "Run pipeline" }),
  ).toBeVisible();
  const canvas = await page.getByTestId("pipeline-canvas").boundingBox();
  expect(canvas?.width).toBeGreaterThan(300);
  expect(canvas?.height).toBeGreaterThan(300);
  await page.getByRole("button", { name: "Datasets", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Browse files" }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
});

test("directory selection and side-by-side pix2pix CPU training", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Datasets", exact: true }).click();
  const imported = page.waitForResponse(
    (response) =>
      response.url().endsWith("/datasets/images") &&
      response.request().method() === "POST",
  );
  await page
    .getByLabel("Select image directory")
    .setInputFiles(new URL("./fixtures/paired", import.meta.url).pathname);
  const upload = await imported;
  expect(upload.status()).toBe(201);
  const dataset = await upload.json();
  datasetIds.push(dataset.id);
  await expect(page.getByAltText("pair-0.png", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Build a pipeline" }).click();
  await page.getByLabel("Pipeline name").fill(`${prefix} pix2pix`);
  await expect(page.getByLabel("Pair layout")).toHaveValue("side_by_side");
  await page.getByLabel("Input image half").selectOption("right");
  await expect(page.getByAltText("Selected input image")).toBeVisible();
  await page.getByLabel("Input image half").selectOption("left");
  await expect
    .poll(() =>
      page
        .getByAltText("Selected input image")
        .evaluate((image) => (image as HTMLImageElement).naturalWidth),
    )
    .toBe(128);
  await page.screenshot({
    path: test.info().outputPath("pix2pix-source.png"),
    fullPage: true,
  });
  await page
    .locator(".react-flow__node")
    .filter({ hasText: "Normalization" })
    .first()
    .click();
  await page.getByLabel("Training image size").selectOption("64");
  await page.getByLabel("Input image channels").selectOption("1");
  await page.getByLabel("Output image channels").selectOption("3");
  await page
    .locator(".react-flow__node")
    .filter({ hasText: "Train model" })
    .click();
  await expect(page.getByLabel("Learning task")).toHaveValue(
    "image_translation",
  );
  await expect(page.getByLabel("Algorithm")).toHaveValue("pix2pix");
  await page.getByLabel("Epochs", { exact: true }).fill("1");
  await page.getByLabel("Base filters").selectOption("8");
  const saved = page.waitForResponse(
    (response) =>
      response.url().endsWith("/pipelines") &&
      response.request().method() === "POST",
  );
  const started = page.waitForResponse(
    (response) =>
      response.url().endsWith("/runs") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Run pipeline" }).click();
  pipelineIds.push((await (await saved).json()).id);
  runIds.push((await (await started).json()).id);
  const detail = page.getByRole("region", { name: "Run details" });
  await expect(detail.getByText("PSNR (dB)", { exact: true })).toBeVisible();
  await expect(page.locator(".stage.completed")).toHaveCount(7);
  await expect(
    detail.getByRole("heading", { name: "Training loss history" }),
  ).toBeVisible();
  await expect(
    detail.getByRole("heading", { name: "Image predictions" }),
  ).toBeVisible();
  await expect(detail.locator(".generated-gallery img").first()).toBeVisible();
  await expect
    .poll(() =>
      detail
        .locator(".generated-gallery img")
        .first()
        .evaluate((image) => (image as HTMLImageElement).naturalWidth),
    )
    .toBe(192);
  await page.screenshot({
    path: test.info().outputPath("pix2pix-results.png"),
    fullPage: true,
  });
  const download = page.waitForEvent("download");
  await detail.getByRole("link", { name: /pix2pix\.pt$/ }).click();
  expect((await download).suggestedFilename()).toContain("pix2pix.pt");
});

for (const layout of ["side_by_side", "folders"] as const) {
  test(`path-only ${layout} source trains without uploading image bytes`, async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Datasets", exact: true }).click();
    await page.getByRole("button", { name: "Use local paths" }).click();
    await page.getByLabel("Image pair layout").selectOption(layout);
    await page
      .getByLabel("Dataset name (optional)")
      .fill(`${prefix} path ${layout}`);
    if (layout === "side_by_side")
      await page.getByLabel("Image directory path").fill("/datasets/paired");
    else {
      await page
        .getByLabel("Input directory path")
        .fill("/datasets/separate/input");
      await page
        .getByLabel("Output directory path")
        .fill("/datasets/separate/output");
    }
    const registration = page.waitForResponse((response) =>
      response.url().endsWith("/datasets/images/path"),
    );
    await page.getByRole("button", { name: "Register image paths" }).click();
    const response = await registration;
    expect(response.status()).toBe(201);
    expect(response.request().headers()["content-type"]).toBe(
      "application/json",
    );
    expect(response.request().postDataJSON()).not.toHaveProperty("files");
    const dataset = await response.json();
    datasetIds.push(dataset.id);
    expect(dataset.source_mode).toBe("path");
    await expect(
      page.getByText("Read from local paths", { exact: true }),
    ).toBeVisible();
    await page.getByRole("button", { name: "Build a pipeline" }).click();
    await expect(page.getByLabel("Pair layout")).toHaveValue(layout);
    if (layout === "folders") {
      await expect(page.getByLabel("Input image folder")).toHaveValue("input");
      await expect(page.getByLabel("Output image folder")).toHaveValue(
        "output",
      );
    }
    await expect(page.getByText("6 matched image pairs")).toBeVisible();
    await page
      .locator(".react-flow__node")
      .filter({ hasText: "Normalization" })
      .first()
      .click();
    await page.getByLabel("Training image size").selectOption("64");
    await page
      .locator(".react-flow__node")
      .filter({ hasText: "Train model" })
      .click();
    await page.getByLabel("Epochs", { exact: true }).fill("1");
    await page.getByLabel("Base filters").selectOption("8");
    const saved = page.waitForResponse(
      (response) =>
        response.url().endsWith("/pipelines") &&
        response.request().method() === "POST",
    );
    const started = page.waitForResponse(
      (response) =>
        response.url().endsWith("/runs") &&
        response.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Run pipeline" }).click();
    pipelineIds.push((await (await saved).json()).id);
    runIds.push((await (await started).json()).id);
    await expect(
      page
        .getByRole("region", { name: "Run details" })
        .getByText("PSNR (dB)", { exact: true }),
    ).toBeVisible();
  });
}

test("separate input/output folder uploads preserve the selected layout", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Datasets", exact: true }).click();
  await page.getByLabel("Image pair layout").selectOption("folders");
  await page
    .getByLabel("Select input image directory")
    .setInputFiles(
      new URL("./fixtures/separate/input", import.meta.url).pathname,
    );
  await page
    .getByLabel("Select output image directory")
    .setInputFiles(
      new URL("./fixtures/separate/output", import.meta.url).pathname,
    );
  const upload = page.waitForResponse(
    (response) =>
      response.url().endsWith("/datasets/images") &&
      response.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Upload input and output images" })
    .click();
  const response = await upload;
  expect(response.status()).toBe(201);
  const dataset = await response.json();
  datasetIds.push(dataset.id);
  await page.getByRole("button", { name: "Build a pipeline" }).click();
  await expect(page.getByLabel("Pair layout")).toHaveValue("folders");
  await expect(page.getByLabel("Input image folder")).toHaveValue("input");
  await expect(page.getByLabel("Output image folder")).toHaveValue("output");
  await expect(page.getByText("6 matched image pairs")).toBeVisible();
});

test("renaming a dataset updates existing pipeline editors and survives reload", async ({
  page,
  request,
}) => {
  const dataset = await (
    await request.post("/api/v1/datasets/sample/iris")
  ).json();
  datasetIds.push(dataset.id);
  const { template } = await import("../src/types");
  const names = [`${prefix} name A`, `${prefix} name B`];
  for (const name of names) {
    const saved = await (
      await request.post("/api/v1/pipelines", {
        data: { name, description: "", graph: template(dataset) },
      })
    ).json();
    pipelineIds.push(saved.id);
  }
  await page.goto("/");
  await page.getByRole("button", { name: "Datasets", exact: true }).click();
  await page
    .getByRole("button", { name: "Open dataset iris.csv", exact: true })
    .first()
    .click();
  await page.locator(".dataset-preview .dataset-name-button").click();
  const renamed = `${prefix} renamed flowers`;
  await page.getByLabel("Dataset name", { exact: true }).fill(renamed);
  const update = page.waitForResponse(
    (response) =>
      response.url().endsWith(`/datasets/${dataset.id}`) &&
      response.request().method() === "PATCH",
  );
  await page.getByLabel("Dataset name", { exact: true }).press("Enter");
  expect((await update).status()).toBe(200);
  await page
    .getByRole("button", { name: "Pipeline editor", exact: true })
    .click();
  await expect(
    page
      .locator(".react-flow__node")
      .getByRole("button", { name: `Rename dataset ${renamed}` }),
  ).toBeVisible();
  await page
    .locator(".pipeline-list-item")
    .filter({ hasText: names[0] })
    .click();
  await expect(page.getByLabel("Pipeline name")).toHaveValue(names[0]);
  await expect(
    page
      .locator(".react-flow__node")
      .getByRole("button", { name: `Rename dataset ${renamed}` }),
  ).toBeVisible();
  await page.reload();
  await expect(
    page
      .locator(".react-flow__node")
      .getByRole("button", { name: `Rename dataset ${renamed}` }),
  ).toBeVisible();
  // Dataset labels can also be edited directly on a canvas stage.
  await page
    .locator(".react-flow__node")
    .getByRole("button", { name: `Rename dataset ${renamed}` })
    .click();
  await page
    .getByLabel("Dataset name", { exact: true })
    .fill(`${renamed} again`);
  await page.getByLabel("Dataset name", { exact: true }).press("Enter");
  await expect(
    page
      .locator(".react-flow__node")
      .getByRole("button", { name: `Rename dataset ${renamed} again` }),
  ).toBeVisible();
});
