import { expect, test } from "vitest";
import { pareto, type Run } from "../src/data";

const run = (name: string, bytes: number, accuracy: number): Run =>
  ({ name, bytes, accuracy }) as Run;

test("pareto keeps only runs that nothing matches or beats", () => {
  const runs = [run("big", 90, 0.9), run("mid", 50, 0.9), run("bad", 60, 0.5), run("small", 20, 0.7), run("tie", 20, 0.6)];
  expect(pareto(runs, "bytes").map((r) => r.name)).toEqual(["small", "mid"]);
});
