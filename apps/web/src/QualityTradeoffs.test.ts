import { expect, it } from "vitest";
import { paretoFront } from "./QualityTradeoffs";
it("keeps quality-cost trade-offs and ties while removing dominated points", () => {
  const points = [
    { id: "a", name: "a", cost: 1, quality: 0.8 },
    { id: "b", name: "b", cost: 2, quality: 0.7 },
    { id: "c", name: "c", cost: 3, quality: 0.9 },
    { id: "d", name: "d", cost: 1, quality: 0.8 },
  ];
  expect([...paretoFront(points, false)]).toEqual(["a", "c", "d"]);
  expect([...paretoFront(points, true)]).toEqual(["a", "b", "d"]);
});
