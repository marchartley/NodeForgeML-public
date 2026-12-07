import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { setLanguage, t } from "./i18n";
import { Status } from "./Runs";
import type { Run } from "./types";
import { titles } from "./types";
import { PortSlot } from "./PortSlot";

vi.mock("@xyflow/react", () => ({
  Handle: ({
    id,
    "aria-label": label,
    "aria-describedby": description,
  }: {
    id: string;
    "aria-label": string;
    "aria-describedby": string;
  }) => (
    <button data-port={id} aria-label={label} aria-describedby={description} />
  ),
  Position: { Left: "left", Right: "right" },
}));
afterEach(async () => {
  vi.useRealTimers();
  await setLanguage("en");
});
describe("translation catalogs", () => {
  it("updates mounted labels and derived node names, with English fallback", async () => {
    render(
      <Status run={{ status: "running", cancel_requested: false } as Run} />,
    );
    expect(screen.getByText("running")).toBeInTheDocument();
    await act(() =>
      setLanguage("test", {
        "terms.running": "En cours",
        "types.data_source": "Source de données",
      }),
    );
    expect(screen.getByText("En cours")).toBeInTheDocument();
    expect(t("terms.testing")).toBe("testing");
    expect(titles.dataset).toBe("Source de données");
  });
  it("handles plural messages and interpolated values without changing user input", () => {
    expect(t("runs.run_count", { count: 1 })).toBe("1 run");
    expect(t("runs.run_count", { count: 2 })).toBe("2 runs");
    expect(
      t("editor.extractor_target_summary", { value1: "<dataset>&name" }),
    ).toBe("Target: <dataset>&name");
  });
  it("shows port help after 500ms and cancels it when the pointer leaves", () => {
    vi.useFakeTimers();
    const view = render(
      <PortSlot
        kind="model"
        port={{ name: "testing", type: "paired_data", required: false }}
        direction="inputs"
      />,
    );
    const row = view.container.querySelector(".port-row")!;
    fireEvent.pointerEnter(row);
    act(() => vi.advanceTimersByTime(499));
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
    act(() => vi.advanceTimersByTime(1));
    expect(screen.getByRole("tooltip")).toHaveTextContent(
      "Optional data for predictions",
    );
    fireEvent.pointerLeave(row);
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
    fireEvent.pointerEnter(row);
    fireEvent.pointerLeave(row);
    act(() => vi.advanceTimersByTime(600));
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
  });
});
