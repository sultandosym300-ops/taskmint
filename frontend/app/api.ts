import { csrfHeader, clearSession } from "./auth-client";
export const BASE = "/api/v1";
export type Task = "regression" | "classification";
export type Metric = "mae" | "rmse" | "log_loss" | "error_rate";
export const metricText: Record<Metric, string> = {
  mae: "Mean absolute error",
  rmse: "Root mean squared error",
  log_loss: "Log loss",
  error_rate: "Error rate",
};
export const metrics: Record<Task, Metric[]> = {
  regression: ["mae", "rmse"],
  classification: ["log_loss", "error_rate"],
};
type ArtifactBase = { id: string; name: string; sha: string; created: string };
export type Model = ArtifactBase & {
  kind: "model";
  metadata: {
    task: Task;
    format: string;
    features: string[];
    output: string;
    parameters: number;
    layers: number[];
    limitations: string;
    interventions: string[];
    synthetic: boolean;
  };
};
export type Dataset = ArtifactBase & {
  kind: "dataset";
  metadata: {
    task: Task;
    rows: number;
    train: number;
    validation: number;
    test: number;
    synthetic: boolean;
    schema: string[];
    features: {
      name: string;
      mean: number;
      std: number;
      min: number;
      max: number;
    }[];
    groups: { group: string; rows: number }[];
  };
};
export type Config = {
  metric: Metric;
  trials: number;
  epochs: number;
  seconds: number;
  tolerance: number;
  seed: number;
};
export type Diagnostic = {
  baseline: number;
  rows: number;
  interpretation: string;
  pattern: string;
  slices: {
    group: string;
    rows: number;
    loss: number;
    adjusted_p: number | null;
  }[];
  acquisition: {
    group: string;
    train_rows: number;
    validation_rows: number;
    priority: number;
    unit_cost: number;
    request: string;
  }[];
};
export type Method = { id: string; reason: string; matching_cases: number };
export type Trial = {
  method: string;
  validation_loss: number;
  validation_gain: number;
  best_epoch: number;
  epochs: number;
  early_stop: boolean;
  wall_seconds: number;
  cpu_seconds: number;
  state: string;
};
export type Proof = {
  metric: Metric;
  baseline: number;
  candidate: number;
  gain: number;
  gain_percent: number | null;
  interval: [number, number];
  accepted: boolean;
  reason: string;
  rows: number;
  tolerance: number;
  groups: {
    group: string;
    rows: number;
    baseline: number;
    candidate: number;
    regression: boolean;
    guarded: boolean;
  }[];
  sensitivity: {
    noise_sigma: number;
    baseline_shift: number;
    candidate_shift: number;
  };
  secondary: { metric: Metric; baseline: number; candidate: number }[];
};
export type Report = {
  diagnostics: Diagnostic;
  plan: Method[];
  trials: Trial[];
  proof: Proof;
  chosen_method: string;
  download_available: boolean;
  split: { train: number; validation: number; test: number };
  wall_seconds: number;
  cpu_seconds: number;
  seed: number;
  model_sha256: string;
  dataset_sha256: string;
  synthetic: boolean;
  algorithm_version: string;
  split_version: string;
};
type EventBase = { seq: number; at: string };
export type RunEvent = EventBase &
  (
    | { type: "epoch"; method: string; epoch: number; loss: number }
    | { type: "trial"; method: string }
    | ({ type: "trial_complete" } & Trial)
    | { type: "diagnostics"; diagnostics: Diagnostic; plan: Method[] }
    | { type: "proof"; selected: string }
  );
export type Run = {
  id: string;
  model: string;
  dataset: string;
  created: string;
  updated: string;
  config: Config;
  state: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: { stage?: string; epoch?: number; method?: string; loss?: number };
  error: string | null;
};
export type RunDetail = Run & { report: Report | null; events: RunEvent[] };
export type Memory = {
  run: string;
  task: Task;
  model_type: string;
  pattern: string;
  metric: Metric;
  method: string;
  validation_gain: number;
  test_gain: number | null;
  hypothesis: string;
  seconds: number;
  cpu_seconds: number;
  epochs: number;
  result: string;
  confidence: [number, number] | null;
  regressions: number | null;
  synthetic: boolean;
};
export type World = "shop" | "dispatch";
export type Episode = {
  passed: boolean;
  goal: string;
  trace: { action: string; message: string; allowed: boolean }[];
  state: { inspected: boolean; selection: string | null; complete: boolean };
};
export type Transfer = {
  domains: Record<
    World,
    {
      before: number;
      after: number;
      episodes: number;
      counterfactual: {
        limit: number;
        options: Record<string, number>;
        baseline: Episode;
        candidate: Episode;
      }[];
    }
  >;
  seed: number;
  policy: string;
  note: string;
};

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const method = init?.method?.toUpperCase() ?? "GET";
  if (
    !["GET", "HEAD", "OPTIONS"].includes(method) &&
    !["/auth/login", "/auth/register"].includes(path)
  ) {
    const csrf = await csrfHeader();
    for (const [key, value] of Object.entries(csrf)) headers.set(key, value);
  }
  const result = await fetch(BASE + path, {
    cache: "no-store",
    ...init,
    headers,
    credentials: "same-origin",
  });
  if (result.status === 401 && !path.startsWith("/auth/")) {
    clearSession();
    location.assign(
      "/login/?next=" +
        encodeURIComponent(location.pathname + location.search + location.hash),
    );
  }
  const data = await result.json();
  if (!result.ok) {
    const message =
      typeof data.detail === "string"
        ? data.detail
        : Array.isArray(data.detail)
          ? data.detail.map((part: { msg: string }) => part.msg).join(". ")
          : "Request failed";
    throw new Error(message);
  }
  return data as T;
}
export function post<T>(path: string, body?: unknown) {
  return request<T>(path, {
    method: "POST",
    ...(body === undefined
      ? {}
      : {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
}
export const fmt = (value: number) =>
  new Intl.NumberFormat("en", { maximumFractionDigits: 4 }).format(value);
export const methodLabel = (method: string) =>
  ({
    nonlinear: "Nonlinear refit",
    regularized: "Regularized refit",
    balanced: "Group-balanced refit",
    finetune: "Fine-tune",
  })[method] ?? method;
export const isActive = (run: Run) =>
  run.state === "queued" || run.state === "running";
