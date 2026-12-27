export type Json =
  null | boolean | number | string | Json[] | { [key: string]: Json };
export const benchmarkMethods = {
  original: "Original",
  finetune: "Standard fine-tuning",
  optuna: "Optuna",
  taskmint_cold: "TASKMINT without memory",
  taskmint_full: "TASKMINT full",
  taskmint_no_targeting: "Without targeting",
  taskmint_explore: "Exploration variant · preliminary",
} as const;
export type BenchmarkMethod = keyof typeof benchmarkMethods;
export type BenchmarkConfig = {
  device?: "cpu" | "cuda";
  datasets: string[];
  seeds: number[];
  methods: BenchmarkMethod[];
  trials: number;
  epochs: number;
  seconds: number;
  hidden: 16 | 32;
  metric: string;
  memory_warmup: boolean;
};
export type BenchmarkTrial = {
  number: number;
  params: Record<string, Json>;
  reason: string;
  validation_gain: number;
  validation_loss: number;
  epochs: number;
  samples_seen: number;
  wall_seconds: number;
  cpu_seconds: number;
};
export type BenchmarkRow = {
  dataset: string;
  task: string;
  seed: number;
  method: BenchmarkMethod;
  metric: string;
  validation_loss: number;
  test_loss: number;
  diagnostics: Record<string, Json>;
  hypotheses: { id: string; claim: string; evidence: Json; priority: number }[];
  trials: BenchmarkTrial[];
  costs: {
    wall_seconds: number;
    cpu_seconds: number;
    gpu_seconds: number;
    training_runs: number;
    epochs: number;
    samples_seen: number;
    budget_exhausted: boolean;
  };
  memory_matches: number;
  failed_experiments: number;
  first_useful_trial: number | null;
  first_useful_cpu_seconds: number | null;
  proof: Json;
  test_metrics: Record<string, Json>;
};
export type BenchmarkResult = {
  source_report?: string;
  config: BenchmarkConfig;
  rows: BenchmarkRow[];
  comparisons: Json[];
  memory_cases: Json[];
  environment: Json;
  limitations: string[];
  donor_costs: Json;
  common_setup: Json;
};
export type BenchmarkJob = {
  id: string;
  state: "queued" | "running" | "completed" | "failed" | "cancelled";
  config: BenchmarkConfig;
  result: BenchmarkResult | null;
  error: string | null;
  created: string;
  updated: string;
  events: ({ seq: number; at: string } & Record<string, Json>)[];
};
