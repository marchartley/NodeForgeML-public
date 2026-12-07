import { expect, test } from "@playwright/test";
import { template } from "../src/types";

for (const task of ["classification", "regression"] as const) {
  test(`${task} evaluation diagnostics and portable report`, async ({
    page,
    request,
  }) => {
    const dataset = await (
      await request.post(
        `/api/v1/datasets/sample/${task === "classification" ? "iris" : "diabetes"}`,
      )
    ).json();
    const graph = template(dataset, task);
    graph.nodes.find((node) => node.kind === "model")!.params.n_estimators = 10;
    const pipeline = await (
      await request.post("/api/v1/pipelines", {
        data: { name: `Evaluation ${task}`, graph },
      })
    ).json();
    const run = await (
      await request.post("/api/v1/runs", { data: { pipeline_id: pipeline.id } })
    ).json();
    try {
      await expect
        .poll(
          async () =>
            (await (await request.get(`/api/v1/runs/${run.id}`)).json()).status,
        )
        .toBe("succeeded");
      await page.goto("/");
      await page
        .getByRole("button", { name: "Experiments", exact: true })
        .click();
      await page
        .getByRole("button", {
          name: new RegExp(`Evaluation ${task}.*${run.id.slice(0, 8)}`),
        })
        .click();
      const detail = page.getByRole("region", { name: "Run details" });
      await expect(
        detail.getByRole("heading", {
          name: "Evaluation diagnostics",
          exact: true,
        }),
      ).toBeVisible();
      if (task === "classification") {
        await expect(
          detail.getByRole("heading", { name: "ROC curve", exact: true }),
        ).toBeVisible();
        await expect(
          detail.getByRole("heading", {
            name: "Reliability diagram",
            exact: true,
          }),
        ).toBeVisible();
        await detail
          .getByRole("slider", { name: /Positive-class probability threshold/ })
          .evaluate((element) => {
            Object.getOwnPropertyDescriptor(
              HTMLInputElement.prototype,
              "value",
            )!.set!.call(element, "0.25");
            element.dispatchEvent(new Event("input", { bubbles: true }));
          });
        await expect(
          detail.getByRole("cell", { name: "0.25", exact: true }),
        ).toBeVisible();
      } else {
        await expect(
          detail.getByRole("heading", {
            name: "Residuals versus predictions",
            exact: true,
          }),
        ).toBeVisible();
        await expect(
          detail.getByRole("heading", {
            name: "Absolute error quantiles",
            exact: true,
          }),
        ).toBeVisible();
      }
      await expect(detail.locator(".js-plotly-plot").first()).toBeVisible();
      await expect(
        detail.getByRole("link", { name: "evaluation.html", exact: true }),
      ).toBeVisible();
      const report = await request.get(
        `/api/v1/runs/${run.id}/artifacts/evaluation.html`,
      );
      expect(report.status()).toBe(200);
      expect(await report.text()).toContain("Complete evaluation record");
      const download = page.waitForEvent("download");
      await detail
        .getByRole("button", { name: "Download chart as SVG" })
        .first()
        .click();
      expect((await download).suggestedFilename()).toMatch(/\.svg$/);
    } finally {
      await request.delete(`/api/v1/pipelines/${pipeline.id}`);
      await request.delete(`/api/v1/runs/${run.id}`);
      for (const checkpoint of await (
        await request.get("/api/v1/checkpoints")
      ).json())
        if (checkpoint.run_id === run.id)
          await request.delete(`/api/v1/checkpoints/${checkpoint.id}`);
      await request.delete(`/api/v1/datasets/${dataset.id}`);
    }
  });
}

test("compare matching split seeds with checkpoint-size Pareto views", async ({
  page,
  request,
}) => {
  const dataset = await (
    await request.post("/api/v1/datasets/sample/iris")
  ).json();
  const records: { pipeline: string; run: string }[] = [];
  try {
    for (const seed of [13, 42]) {
      const graph = template(dataset);
      graph.nodes.find((node) => node.kind === "split")!.params.seed = seed;
      graph.nodes.find((node) => node.kind === "model")!.params.n_estimators =
        10;
      const pipeline = await (
        await request.post("/api/v1/pipelines", {
          data: { name: `Seed comparison ${seed}`, graph },
        })
      ).json();
      const run = await (
        await request.post("/api/v1/runs", {
          data: { pipeline_id: pipeline.id },
        })
      ).json();
      records.push({ pipeline: pipeline.id, run: run.id });
      await expect
        .poll(
          async () =>
            (await (await request.get(`/api/v1/runs/${run.id}`)).json()).status,
        )
        .toBe("succeeded");
    }
    await page.goto("/");
    await page
      .getByRole("button", { name: "Experiments", exact: true })
      .click();
    for (const record of records)
      await page
        .getByLabel(`Compare run ${record.run.slice(0, 8)}`, { exact: true })
        .check();
    const comparison = page.getByRole("region", { name: "Comparison context" });
    await expect(
      comparison.getByRole("heading", {
        name: "Repeated split-seed results",
        exact: true,
      }),
    ).toBeVisible();
    await comparison
      .getByLabel("Resource objective (lower is better)")
      .selectOption("size");
    await expect(
      comparison.getByRole("columnheader", {
        name: "checkpoint_bytes",
        exact: true,
      }),
    ).toBeVisible();
    await expect(comparison.locator(".js-plotly-plot")).toBeVisible();
    await expect(
      comparison.getByText(
        /Selected runs used different pipeline configurations/,
      ),
    ).toBeVisible();
  } finally {
    for (const record of records) {
      await request.delete(`/api/v1/pipelines/${record.pipeline}`);
      await request.delete(`/api/v1/runs/${record.run}`);
      for (const checkpoint of await (
        await request.get("/api/v1/checkpoints")
      ).json())
        if (checkpoint.run_id === record.run)
          await request.delete(`/api/v1/checkpoints/${checkpoint.id}`);
    }
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});
