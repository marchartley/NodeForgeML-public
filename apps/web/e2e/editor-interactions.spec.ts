import { test, expect } from "@playwright/test";
import { template } from "../src/types";

test("dragging keeps the viewport and training colors; links can be removed and replaced", async ({
  page,
  request,
}) => {
  const dataset = await (
    await request.post("/api/v1/datasets/sample/iris")
  ).json();
  const pipeline = await (
    await request.post("/api/v1/pipelines", {
      data: { name: "Editor interaction test", graph: template(dataset) },
    })
  ).json();
  let graph = pipeline.graph;
  const mockRun = {
    id: "editor-test-running",
    pipeline_id: pipeline.id,
    pipeline_name: pipeline.name,
    dataset: { id: dataset.id, name: dataset.name, sha256: dataset.sha256 },
    status: "running",
    created_at: new Date().toISOString(),
    started_at: new Date().toISOString(),
    finished_at: null,
    cancel_requested: false,
    error: null,
    metrics: {},
    artifacts: [],
    versions: {},
    snapshot: graph,
    node_states: Object.fromEntries(
      graph.nodes.map((node: { id: string }) => [
        node.id,
        node.id === "model" ? "running" : "completed",
      ]),
    ),
    logs: [],
    result: null,
  };
  try {
    await page.route("**/api/v1/runs**", async (route) => {
      if (route.request().method() === "POST") {
        await route.fulfill({ status: 202, json: mockRun });
        return;
      }
      await route.fulfill({
        json: route.request().url().endsWith("/runs") ? [mockRun] : mockRun,
      });
    });
    await page.goto("/");
    await page
      .getByRole("button", { name: "Run pipeline", exact: true })
      .click();
    await expect(
      page.locator('.react-flow__node[data-id="model"] .stage.running'),
    ).toBeVisible();
    const viewport = page.locator(".react-flow__viewport");
    const before = await viewport.getAttribute("style");
    const node = page.locator('.react-flow__node[data-id="model"]');
    const header = node.locator(".stage-title");
    const box = (await header.boundingBox())!;
    const original = (await node.getAttribute("style"))!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    for (let i = 1; i <= 8; i++) {
      await page.mouse.move(
        box.x + box.width / 2 + i * 5,
        box.y + box.height / 2 + i * 4,
      );
      await expect(node.locator(".stage.running")).toHaveCount(1);
      await expect(viewport).toHaveAttribute("style", before!);
    }
    await page.mouse.up();
    await expect(node).not.toHaveAttribute("style", original);
    await expect(node.locator(".stage.running")).toHaveCount(1);
    // Tooltips live outside the zoomed canvas and have an explicit hover delay.
    const source = page.locator(
      '.react-flow__node[data-id="split"] [data-handleid="testing"].source',
    );
    await source.hover();
    await expect(page.getByRole("tooltip")).toBeVisible();
    await expect(page.getByRole("tooltip")).toContainText("Testing samples");
    const target = page.locator(
      '.react-flow__node[data-id="model"] [data-handleid="training"].target',
    );
    const sourceBox = (await source.boundingBox())!;
    await page.mouse.move(
      sourceBox.x + sourceBox.width / 2,
      sourceBox.y + sourceBox.height / 2,
    );
    await page.mouse.down();
    await page.mouse.move(
      sourceBox.x + sourceBox.width / 2 + 15,
      sourceBox.y + sourceBox.height / 2,
      { steps: 3 },
    );
    const targetBox = (await target.boundingBox())!;
    await page.mouse.move(
      targetBox.x + targetBox.width / 2,
      targetBox.y + targetBox.height / 2,
      { steps: 15 },
    );
    await page.mouse.up();
    const saved = page.waitForResponse(
      (response) =>
        response.url().endsWith(`/pipelines/${pipeline.id}`) &&
        response.request().method() === "PUT",
    );
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await saved;
    graph = (
      await (await request.get(`/api/v1/pipelines/${pipeline.id}`)).json()
    ).graph;
    const replacement = graph.edges.find(
      (e: { target: string; targetHandle: string }) =>
        e.target === "model" && e.targetHandle === "training",
    );
    expect(replacement.source).toBe("split");
    const edge = page.locator(`.react-flow__edge[data-id="${replacement.id}"]`);
    await edge.click({ force: true });
    await page
      .getByRole("button", { name: "Remove connection", exact: true })
      .click();
    await expect(edge).toHaveCount(0);
    const other = page.locator(".react-flow__edge").first();
    await other.click({ force: true });
    const count = await page.locator(".react-flow__edge").count();
    await page.keyboard.press("Delete");
    await expect(page.locator(".react-flow__edge")).toHaveCount(count - 1);
  } finally {
    await request.delete(`/api/v1/pipelines/${pipeline.id}`);
    await request.delete(`/api/v1/datasets/${dataset.id}`);
  }
});
