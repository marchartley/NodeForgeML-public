import "./i18n";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { DataViewer } from "./DataViewer";
const plot = vi.hoisted(() => ({
  react: vi.fn().mockResolvedValue(undefined),
  purge: vi.fn(),
}));
vi.mock("./plotlyLoader", () => ({
  loadPlotly: async () => ({ default: plot }),
}));
it("groups categorical target values and allows coloring to be cleared", async () => {
  render(
    <DataViewer
      rows={[
        { x: 1, y: 2, target: "cat" },
        { x: 2, y: 3, target: "dog" },
        { x: 3, y: 4, target: "cat" },
      ]}
    />,
  );
  fireEvent.change(screen.getByLabelText("Color by"), {
    target: { value: "target" },
  });
  await waitFor(() =>
    expect(plot.react.mock.lastCall?.[1]).toMatchObject([
      { name: "cat", x: [1, 3] },
      { name: "dog", x: [2] },
    ]),
  );
  fireEvent.change(screen.getByLabelText("Color by"), {
    target: { value: "" },
  });
  await waitFor(() => expect(plot.react.mock.lastCall?.[1]).toHaveLength(1));
});
it("uses a continuous scale for numerical measurements", async () => {
  render(
    <DataViewer
      rows={Array.from({ length: 20 }, (_, i) => ({
        x: i,
        y: i * 2,
        target: i * 3,
      }))}
    />,
  );
  fireEvent.change(screen.getByLabelText("Color by"), {
    target: { value: "target" },
  });
  await waitFor(() =>
    expect(plot.react.mock.lastCall?.[1][0].marker).toMatchObject({
      colorscale: "Viridis",
      showscale: true,
      color: Array.from({ length: 20 }, (_, i) => i * 3),
    }),
  );
});
