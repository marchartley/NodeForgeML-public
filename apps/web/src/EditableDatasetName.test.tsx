import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Dataset } from "./types";
import { EditableDatasetName } from "./EditableDatasetName";

const dataset: Dataset = {
  id: "same-id",
  name: "Original",
  rows: 5,
  size_bytes: 10,
  sha256: "same-hash",
  created_at: "2026-01-01",
  columns: [],
  preview: [],
};

describe("Dataset name editing", () => {
  it("commits a trimmed name with Enter against the existing ID", async () => {
    const rename = vi.fn().mockResolvedValue({ ...dataset, name: "Renamed" });
    render(<EditableDatasetName dataset={dataset} onRename={rename} />);
    fireEvent.click(
      screen.getByRole("button", { name: "Rename dataset Original" }),
    );
    fireEvent.change(screen.getByLabelText("Dataset name"), {
      target: { value: " Renamed " },
    });
    fireEvent.keyDown(screen.getByLabelText("Dataset name"), { key: "Enter" });
    await waitFor(() =>
      expect(rename).toHaveBeenCalledWith("same-id", "Renamed"),
    );
    await waitFor(() =>
      expect(screen.queryByLabelText("Dataset name")).not.toBeInTheDocument(),
    );
  });
  it("cancels editing without saving when Escape is pressed", () => {
    const rename = vi.fn();
    render(<EditableDatasetName dataset={dataset} onRename={rename} />);
    fireEvent.click(
      screen.getByRole("button", { name: "Rename dataset Original" }),
    );
    fireEvent.change(screen.getByLabelText("Dataset name"), {
      target: { value: "Discarded" },
    });
    fireEvent.keyDown(screen.getByLabelText("Dataset name"), { key: "Escape" });
    expect(rename).not.toHaveBeenCalled();
    expect(screen.getByText("Original")).toBeInTheDocument();
  });
  it("keeps the editor open when renaming fails", async () => {
    const rename = vi.fn().mockRejectedValue(new Error("Connection lost"));
    render(<EditableDatasetName dataset={dataset} onRename={rename} />);
    fireEvent.click(
      screen.getByRole("button", { name: "Rename dataset Original" }),
    );
    fireEvent.change(screen.getByLabelText("Dataset name"), {
      target: { value: "New name" },
    });
    fireEvent.blur(screen.getByLabelText("Dataset name"));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Connection lost",
    );
    expect(screen.getByLabelText("Dataset name")).toHaveValue("New name");
  });
});
