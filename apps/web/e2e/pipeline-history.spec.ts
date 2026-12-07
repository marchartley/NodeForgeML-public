import { expect, test } from "@playwright/test";
import { template } from "../src/types";

test("save, compare and restore immutable pipeline revisions", async ({
  page,
  request,
}) => {
  const dataset = await (
    await request.post("/api/v1/datasets/sample/iris")
  ).json();
  const pipeline = await (
    await request.post("/api/v1/pipelines", {
      data: { name: "Browser revision history", graph: template(dataset) },
    })
  ).json();
  try {
    await page.goto("/");
    await expect(page.getByLabel("Pipeline name")).toHaveValue(
      "Browser revision history",
    );
    await page
      .locator(".react-flow__node")
      .filter({ hasText: "Train model" })
      .click();
    await page.getByLabel("Number of trees", { exact: true }).fill("20");
    const saving = page.waitForResponse(
      (response) =>
        response.url().endsWith(`/pipelines/${pipeline.id}`) &&
        response.request().method() === "PUT",
    );
    await page.getByRole("button", { name: "Save", exact: true }).click();
    expect((await (await saving).json()).revision).toBe(2);
    await page
      .getByRole("button", { name: "Revision history", exact: true })
      .click();
    const dialog = page.getByRole("dialog", {
      name: "Pipeline revision history",
    });
    await expect(dialog).toBeVisible();
    await dialog
      .getByLabel("Saved revision", { exact: true })
      .selectOption("1");
    await expect(
      dialog
        .getByRole("region", { name: "Changes to current revision" })
        .getByText("model: params", { exact: true }),
    ).toBeVisible();
    const restoring = page.waitForResponse(
      (response) =>
        response.url().endsWith("/revisions/1/restore") &&
        response.request().method() === "POST",
    );
    await dialog
      .getByRole("button", { name: "Restore selected revision", exact: true })
      .click();
    const restored = await (await restoring).json();
    expect(restored.revision).toBe(3);
    await expect(dialog).not.toBeVisible();
    await page
      .locator(".react-flow__node")
      .filter({ hasText: "Train model" })
      .click();
    await expect(
      page.getByLabel("Number of trees", { exact: true }),
    ).toHaveValue("100");
    await page.reload();
    await page
      .getByRole("button", { name: "Revision history", exact: true })
      .click();
    await expect(
      page
        .getByRole("dialog")
        .getByText("Restored from revision 1", { exact: true }),
    ).toBeVisible();
    const history = await (
      await request.get(`/api/v1/pipelines/${pipeline.id}/revisions`)
    ).json();
    expect(
      history.map((revision: { revision: number }) => revision.revision),
    ).toEqual([3, 2, 1]);
  } finally {
    await request.delete(`/api/v1/pipelines/${pipeline.id}`);
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});
