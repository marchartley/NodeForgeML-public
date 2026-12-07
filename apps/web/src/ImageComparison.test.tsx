import "./i18n";
import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { ImageComparison } from "./ImageComparison";
it("switches comparison modes and resets shared zoom", () => {
  render(<ImageComparison src="/preview.png" />);
  fireEvent.click(screen.getByText("Interactive image comparison"));
  fireEvent.change(screen.getByLabelText("Synchronized zoom"), {
    target: { value: "3" },
  });
  expect(screen.getByLabelText("Synchronized zoom")).toHaveValue("3");
  fireEvent.click(screen.getByText("Reset view"));
  expect(screen.getByLabelText("Synchronized zoom")).toHaveValue("1");
  fireEvent.change(screen.getByLabelText("Comparison mode"), {
    target: { value: "side" },
  });
  expect(screen.getByText("Target image")).toBeInTheDocument();
});
