import type { Json } from "./benchmark-types";

export const repairMethods = {
  original: "Original",
  finetune: "Standard fine-tuning",
  optuna: "Optuna",
  data_centric: "Data-centric baseline",
  taskmint2: "TASKMINT 2.0",
  repair3_cold: "3.0 without memory",
  repair3_full: "3.0 full",
  specialist: "Specialist baseline",
} as const;
export type RepairMethod = keyof typeof repairMethods;
export type RepairConfig = {
  include_scheduler?: boolean;
  protocol: "repair3";
  suite: "controlled" | "natural" | "both";
  datasets: string[];
  issues: string[];
  controlled_tasks: string[];
  families: string[];
  seeds: number[];
  methods: RepairMethod[];
  trials: number;
  epochs: number;
  seconds: number;
  hidden: number;
  metric: string;
  memory_warmup: boolean;
  device: "cpu";
};
export type Finding = {
  id: string;
  hypothesis: string;
  evidence: Json[];
  evidence_score: number;
  confidence: number;
  status: string;
  causal_status: string;
  supporting_experiments: Json[];
  refuting_experiments: Json[];
  alternatives: Json[];
  proposed_repairs: Json[];
};
export type Investigation = {
  case_id: string;
  dataset: string;
  seed: number;
  family: string;
  task: string;
  hypotheses: Finding[];
  observations: Record<string, Json>;
  costs: { cpu_seconds: number; wall_seconds: number };
  suspect_rows: Json[];
};
export type Influence = {
  case_id: string;
  source_id: string;
  action: string;
  similarity: number;
  reward: number;
  cost: number;
  rank_contribution: number;
  model_transfer: Json;
};
export type Decision = {
  trial: number;
  action: string;
  action_class: string;
  hypothesis: string;
  reason: string;
  expected_gain_fraction: number;
  expected_cpu_seconds: number;
  risk: Json;
  alternatives: Json[];
  memory_influences: Influence[];
  observed_validation_gain: number;
};
export type RepairRow = {
  dataset: string;
  seed: number;
  family: string;
  task: string;
  method: RepairMethod;
  metric: string;
  investigation_id: string;
  selected_action: string;
  validation_loss: number;
  test_loss: number;
  costs: {
    cpu_seconds: number;
    wall_seconds: number;
    gpu_seconds: number;
    training_runs: number;
    epochs: number;
    budget_exhausted: boolean;
  };
  decision_log: Decision[];
  trials: Json[];
  proof: Json;
  checkpoint: Json;
  test_metrics: Json;
  [key: string]: unknown;
};
export type RepairResult = {
  config: RepairConfig;
  rows: RepairRow[];
  investigations: Investigation[];
  decision_logs: Json[];
  memory_influences: Json[];
  controlled_diagnostic_scores: {
    by_issue: {
      injected_issue: string;
      cases: number;
      suspected_recall: number | null;
      top1_accuracy: number | null;
      false_positive_rate: number | null;
    }[];
    [key: string]: unknown;
  };
  comparisons: Json[];
  memory_cases: Json[];
  donor_costs: Json;
  environment: Json;
  limitations: string[];
  source_report?: string;
};
export type RepairJob = {
  id: string;
  state: "queued" | "running" | "completed" | "failed" | "cancelled";
  config: RepairConfig;
  result: RepairResult | null;
  error: string | null;
  created: string;
  events: ({ seq: number; at: string } & Record<string, Json>)[];
};
