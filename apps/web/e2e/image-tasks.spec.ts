import { expect, test } from "@playwright/test";
import { template } from "../src/types";

for (const task of ["image_segmentation", "image_restoration"] as const) {
  test(`${task} checkpoint produces an image in browser inference`, async ({
    page,
    request,
  }) => {
    const response = await request.post("/api/v1/datasets/images/path", {
      data: {
        name: task,
        pairing_layout: "folders",
        input_path: "/datasets/separate/input",
        output_path: "/datasets/separate/output",
      },
    });
    expect(response.status()).toBe(201);
    const dataset = await response.json();
    const graph = template(dataset, task);
    graph.nodes.forEach((node) => {
      if (node.kind === "preprocess" || node.kind === "model")
        node.params.image_size = 64;
      if (node.kind === "preprocess") node.params.horizontal_flip = false;
      if (node.kind === "model") {
        node.params.epochs = 1;
        node.params.base_filters = 8;
      }
    });
    const saved = await request.post("/api/v1/pipelines", {
      data: { name: task, graph },
    });
    expect(saved.status()).toBe(201);
    const pipeline = await saved.json();
    const run = await (
      await request.post("/api/v1/runs", { data: { pipeline_id: pipeline.id } })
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
      checkpointId = (
        await (await request.get("/api/v1/checkpoints")).json()
      ).find(
        (checkpoint: { run_id: string }) => checkpoint.run_id === run.id,
      ).id;
      await page.goto("/");
      await page
        .getByRole("button", { name: "Experiments", exact: true })
        .click();
      await page
        .getByRole("button", {
          name: new RegExp(`${task}.*${run.id.slice(0, 8)}`),
        })
        .click();
      const detail = page.getByRole("region", { name: "Run details" });
      await detail
        .getByText("Interactive image comparison", { exact: true })
        .first()
        .click();
      await detail.getByLabel("Comparison mode").first().selectOption("side");
      await expect(
        detail.getByText("Target image", { exact: true }).first(),
      ).toBeVisible();
      await detail
        .getByRole("slider", { name: "Synchronized zoom" })
        .first()
        .evaluate((element) => {
          Object.getOwnPropertyDescriptor(
            HTMLInputElement.prototype,
            "value",
          )!.set!.call(element, "2");
          element.dispatchEvent(new Event("input", { bubbles: true }));
        });
      await expect(
        detail.getByRole("slider", { name: "Synchronized zoom" }).first(),
      ).toHaveValue("2");
      await detail
        .getByRole("button", { name: "Reset view", exact: true })
        .first()
        .click();
      await expect(
        detail.getByRole("slider", { name: "Synchronized zoom" }).first(),
      ).toHaveValue("1");
      await expect(
        detail.getByRole("heading", {
          name: "Per-channel reconstruction errors",
        }),
      ).toBeVisible();

      await page
        .getByRole("button", { name: "Checkpoints & inference", exact: true })
        .click();
      await page
        .getByLabel("Model checkpoint", { exact: true })
        .selectOption(checkpointId);
      await page
        .getByLabel("Inference images", { exact: true })
        .setInputFiles("e2e/fixtures/separate/input/pair-0.png");
      const started = page.waitForResponse(
        (response) =>
          response.url().endsWith("/api/v1/inferences") &&
          response.request().method() === "POST",
      );
      await page
        .getByRole("button", { name: "Run inference", exact: true })
        .click();
      inferenceId = (await (await started).json()).id;
      const results = page.getByRole("region", { name: "Inference results" });
      await expect(
        results.getByRole("heading", { name: "Inference: succeeded" }),
      ).toBeVisible();
      await expect(results.locator("img")).toHaveCount(1);
      await expect(
        results.getByRole("link", {
          name: "generated_images.zip",
          exact: true,
        }),
      ).toBeVisible();
    } finally {
      if (inferenceId)
        await request.delete(`/api/v1/inferences/${inferenceId}`);
      await request.delete(`/api/v1/pipelines/${pipeline.id}`);
      await request.delete(`/api/v1/runs/${run.id}`);
      if (checkpointId)
        await request.delete(`/api/v1/checkpoints/${checkpointId}`);
      await request.delete(`/api/v1/datasets/${dataset.id}`);
    }
  });
}
