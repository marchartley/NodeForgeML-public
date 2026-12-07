import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ImageSourceForm } from "./ImageSourceForm";

it("registers separate paths without submitting any files", () => {
  const upload = vi.fn(),
    register = vi.fn().mockResolvedValue(undefined);
  render(
    <ImageSourceForm busy={false} onUpload={upload} onRegister={register} />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Use local paths" }));
  fireEvent.change(screen.getByLabelText("Image pair layout"), {
    target: { value: "folders" },
  });
  fireEvent.change(screen.getByLabelText("Input directory path"), {
    target: { value: "/datasets/input" },
  });
  fireEvent.change(screen.getByLabelText("Output directory path"), {
    target: { value: "/datasets/output" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Register image paths" }));
  expect(register).toHaveBeenCalledWith(
    expect.objectContaining({
      pairing_layout: "folders",
      input_path: "/datasets/input",
      output_path: "/datasets/output",
    }),
  );
  expect(upload).not.toHaveBeenCalled();
});

describe("Separate uploaded directories", () => {
  it("assigns input and output namespaces to independently chosen files", () => {
    const upload = vi.fn().mockResolvedValue(undefined);
    render(
      <ImageSourceForm busy={false} onUpload={upload} onRegister={vi.fn()} />,
    );
    fireEvent.change(screen.getByLabelText("Image pair layout"), {
      target: { value: "folders" },
    });
    fireEvent.change(screen.getByLabelText("Select input image directory"), {
      target: { files: [new File(["a"], "same.png", { type: "image/png" })] },
    });
    fireEvent.change(screen.getByLabelText("Select output image directory"), {
      target: { files: [new File(["b"], "same.png", { type: "image/png" })] },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Upload input and output images" }),
    );
    expect(upload).toHaveBeenCalledWith(
      expect.any(Array),
      expect.objectContaining({
        pairing_layout: "folders",
        paths: ["input/same.png", "output/same.png"],
      }),
    );
  });
});
