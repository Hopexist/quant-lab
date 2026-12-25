import type { Model } from "./engine";

export interface Run {
  name: string;
  model: string;
  method: "float" | "ptq" | "qat";
  w_bits: number;
  a_bits: number;
  granularity: "per-channel" | "per-tensor" | null;
  first_last_8bit?: boolean;
  accuracy: number;
  change?: number;
  ci95?: [number, number];
  verdict?: string;
  n_samples: number;
  epochs_reached?: number;
  bytes: number;
  compute_pj: number;
  sram_pj: number;
  dram_pj: number;
  total_pj: number;
  extrapolated: boolean;
}

export interface SensitivityRow {
  layer: string;
  change: number;
  ci95: [number, number];
  verdict: string;
}

export interface Runs {
  runs: Run[];
  sensitivity: Record<string, SensitivityRow[]>;
  counts: { test: number; val: number };
  constants: Record<string, { pj: number; source: string; extrapolated: boolean }>;
}

export interface Broken {
  nSamples: number;
  broken: number;
  fixed: number;
  items: { image: string; label: number; fp32: number[]; int4: number[] }[];
}

async function get(name: string): Promise<Response> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/${name}`);
  if (!response.ok) throw new Error(`${name} did not load (HTTP ${response.status})`);
  return response;
}

export const loadJson = async <T>(name: string): Promise<T> => (await get(name)).json();
export const loadBytes = async (name: string): Promise<ArrayBuffer> =>
  (await get(name)).arrayBuffer();
export const loadModel = (): Promise<Model> => loadJson<Model>("model.json");

export const MODEL_NAMES: Record<string, string> = {
  "fmnist-cnn": "Fashion-MNIST CNN",
  "cifar-resnet20": "CIFAR-10 ResNet-20",
  "cifar-dscnn": "CIFAR-10 depthwise CNN",
};

export type Axis = "bytes" | "total_pj";

/** Runs that no other run matches or beats on both cost and accuracy. */
export function pareto(runs: Run[], axis: Axis): Run[] {
  const sorted = [...runs].sort((a, b) => a[axis] - b[axis] || b.accuracy - a.accuracy);
  let best = -Infinity;
  return sorted.filter((r) => {
    const better = r.accuracy > best;
    if (better) best = r.accuracy;
    return better;
  });
}
