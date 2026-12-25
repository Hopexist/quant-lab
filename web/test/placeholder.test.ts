import { expect, test } from "vitest";
import config from "../vite.config";

test("site is built for the project Pages path", () => {
  expect(config.base).toBe("/quant-lab/");
});
