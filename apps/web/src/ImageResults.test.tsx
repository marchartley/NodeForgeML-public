import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LossHistory } from "./ImageResults";

describe("image objective charts", () => {
  it.each([
    ["image_segmentation", "Binary cross-entropy"],
    ["image_restoration", "L1 reconstruction loss"],
  ])("shows the reconstruction objective for %s", (task, title) => {
    render(
      <LossHistory
        task={task}
        points={[
          {
            epoch: 1,
            generator: 0.5,
            discriminator: 0,
            l1: 0.2,
            adversarial: 0,
          },
        ]}
      />,
    );
    expect(screen.getByText(title)).toBeInTheDocument();
    expect(screen.getAllByRole("img")).toHaveLength(1);
    expect(
      screen.queryByText("Discriminator (adversarial)"),
    ).not.toBeInTheDocument();
  });
});
