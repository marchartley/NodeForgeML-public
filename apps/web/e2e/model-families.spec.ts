import { expect, test } from "@playwright/test";
import { template } from "../src/types";
import catalog from "../src/modelCatalog.json" with { type: "json" };

test("PCA source labels color inference and completed experiment plots", async ({
  page,
  request,
}) => {
  const dataset = await (
    await request.post("/api/v1/datasets", {
      multipart: {
        file: {
          name: "embedding.csv",
          mimeType: "text/csv",
          buffer: Buffer.from(
            "x,y,target\n" +
              Array.from(
                { length: 40 },
                (_, i) => `${i},${i % 7},${i % 2 ? "group A" : "group B"}`,
              ).join("\n"),
          ),
        },
      },
    })
  ).json();
  const graph = template(dataset);
  const extract = graph.nodes.find((node) => node.kind === "extract")!;
  extract.params = { target: "", features: ["x", "y"] };
  graph.nodes.find((node) => node.kind === "model")!.params = {
    task: "dimensionality_reduction",
    algorithm: "pca",
    n_components: 2,
  };
  graph.nodes.find((node) => node.kind === "split")!.params.stratify = false;
  const pipeline = await (
    await request.post("/api/v1/pipelines", {
      data: { name: "PCA browser example", graph },
    })
  ).json();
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
    ).find((checkpoint: { run_id: string }) => checkpoint.run_id === run.id).id;
    await page.goto("/");
    await page
      .getByRole("button", { name: "Checkpoints & inference", exact: true })
      .click();
    await page
      .getByLabel("Model checkpoint", { exact: true })
      .selectOption(checkpointId);
    await page.getByLabel("Inference CSV").setInputFiles({
      name: "new.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("x,y,target\n100,5,setosa\n101,6,virginica\n"),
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
    const results = page.getByRole("region", { name: "Inference results" });
    await expect(
      results.getByRole("heading", { name: "Inference: succeeded" }),
    ).toBeVisible();
    await expect(
      results.getByRole("columnheader", { name: "component_1", exact: true }),
    ).toBeVisible();
    await expect(
      results.getByRole("columnheader", { name: "component_2", exact: true }),
    ).toBeVisible();
    await expect(
      results.getByRole("columnheader", { name: "input.target", exact: true }),
    ).toBeVisible();
    await results.getByLabel("Color by").selectOption("input.target");
    await expect(
      results.locator(".legendtext").filter({ hasText: "setosa" }),
    ).toBeVisible();
    await expect(
      results.locator(".legendtext").filter({ hasText: "virginica" }),
    ).toBeVisible();
    await page
      .getByRole("button", { name: "Experiments", exact: true })
      .click();
    await page
      .getByRole("button", {
        name: new RegExp(`PCA browser example.*${run.id.slice(0, 8)}`),
      })
      .click();
    const experiment = page.getByRole("region", { name: "Run details" });
    await experiment.getByLabel("Color by").selectOption("input.target");
    await expect(
      experiment.locator(".legendtext").filter({ hasText: "group" }).first(),
    ).toBeVisible();
    // All editor catalog entries must be accepted by the API contract.
    for (const [task, algorithms] of Object.entries(catalog)) {
      for (const algorithm of algorithms) {
        const proposed = structuredClone(graph);
        proposed.nodes.find((node) => node.kind === "model")!.params = {
          task: task as typeof extract.params.task,
          algorithm,
        };
        if (task === "forecasting")
          proposed.nodes.find(
            (node) => node.kind === "split",
          )!.params.strategy = "chronological";
        const response = await request.post("/api/v1/validate", {
          data: proposed,
        });
        expect(response.status()).toBe(200);
        expect((await response.json()).valid).toBe(true);
      }
    }
  } finally {
    if (inferenceId) await request.delete(`/api/v1/inferences/${inferenceId}`);
    await request.delete(`/api/v1/pipelines/${pipeline.id}`);
    await request.delete(`/api/v1/runs/${run.id}`);
    if (checkpointId)
      await request.delete(`/api/v1/checkpoints/${checkpointId}`);
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});
