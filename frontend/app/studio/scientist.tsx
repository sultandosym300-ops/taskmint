"use client";

import { useEffect, useState } from "react";
import { Download, Play, Square } from "lucide-react";
import { BASE, fmt, post, request } from "../api";
import { Empty, Grid, Status } from "./panels";
import type { Json } from "./benchmark-types";
import {
  repairMethods,
  type RepairConfig,
  type RepairJob,
  type RepairMethod,
  type RepairResult,
} from "./scientist-types";

const issues = {
  label_noise: "Label noise",
  class_imbalance: "Class imbalance",
  overfitting: "Overfitting",
  underfitting: "Underfitting",
  distribution_shift: "Distribution shift",
  missing_features: "Missing information",
  optimization: "Optimization failure",
  poor_calibration: "Poor calibration",
  data_leakage: "Data leakage",
  preprocessing: "Preprocessing error",
  clean: "Clean control",
};
const initial: RepairConfig = {
  protocol: "repair3",
  suite: "natural",
  datasets: ["diabetes", "breast_cancer", "wine"],
  issues: [
    "label_noise",
    "class_imbalance",
    "overfitting",
    "underfitting",
    "distribution_shift",
    "missing_features",
    "optimization",
  ],
  controlled_tasks: ["regression", "classification"],
  families: ["mlp", "linear"],
  seeds: [101, 211, 307],
  methods: [
    "original",
    "finetune",
    "optuna",
    "data_centric",
    "taskmint2",
    "repair3_cold",
    "repair3_full",
  ],
  trials: 3,
  epochs: 12,
  seconds: 3,
  hidden: 16,
  metric: "auto",
  memory_warmup: true,
  device: "cpu",
};
const views = [
  "Failure Investigation",
  "Experiment Brain",
  "Repair Memory",
  "Scientific Benchmark",
  "Proof Reports",
] as const;
type View = (typeof views)[number];
function pretty(value: unknown) {
  return typeof value === "string" ? value : JSON.stringify(value);
}
function Evidence({ title, value }: { title: string; value: unknown }) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className="benchmark-evidence"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>{title}</summary>
      {open && <pre>{JSON.stringify(value, null, 2)}</pre>}
    </details>
  );
}

export default function Scientist() {
  const [config, setConfig] = useState<RepairConfig>(initial);
  const [jobs, setJobs] = useState<RepairJob[]>([]);
  const [job, setJob] = useState<RepairJob>();
  const [id, setId] = useState("");
  const [caseId, setCaseId] = useState("");
  const [view, setView] = useState<View>("Failure Investigation");
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState("");
  const result = job?.result;
  const active = job?.state === "queued" || job?.state === "running";
  useEffect(() => {
    let stopped = false;
    void request<RepairJob[]>("/repair-studies")
      .then((rows) => {
        if (!stopped) {
          setJobs(rows);
          setId(rows[0]?.id ?? "");
          setLoaded(true);
        }
      })
      .catch((e) => {
        if (!stopped) {
          setError(e.message);
          setLoaded(true);
        }
      });
    return () => {
      stopped = true;
    };
  }, []);
  useEffect(() => {
    if (!id) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    async function poll() {
      try {
        const next = await request<RepairJob>("/repair-studies/" + id, {
          signal: controller.signal,
        });
        if (stopped) return;
        setJob(next);
        setCaseId((old) =>
          next.result?.investigations.some((i) => i.case_id === old)
            ? old
            : (next.result?.investigations[0]?.case_id ?? ""),
        );
        if (["queued", "running"].includes(next.state))
          timer = setTimeout(poll, 900);
      } catch (e) {
        if (!stopped) setError((e as Error).message);
      }
    }
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [id]);
  async function perform(action: () => Promise<RepairJob>) {
    setBusy(true);
    setError("");
    try {
      const next = await action();
      setJob(next);
      setJobs((old) =>
        old.some((row) => row.id === next.id)
          ? old.map((row) => (row.id === next.id ? next : row))
          : [next, ...old],
      );
      setId(next.id);
      setCaseId(next.result?.investigations[0]?.case_id ?? "");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function number(key: "trials" | "epochs" | "seconds", value: number) {
    setConfig((old) => ({ ...old, [key]: value }));
  }
  const investigation =
    result?.investigations.find((i) => i.case_id === caseId) ??
    result?.investigations[0];
  const rows =
    result?.rows.filter(
      (row) => row.investigation_id === investigation?.case_id,
    ) ?? [];
  const max = Math.max(...rows.map((row) => row.test_loss), 1e-8);
  const full = rows.find((row) => row.method === "repair3_full");
  const cold = rows.find((row) => row.method === "repair3_cold");
  const influences =
    full?.decision_log.flatMap((decision) => decision.memory_influences) ?? [];
  return (
    <div className="benchmark scientist stack">
      <div className="actions">
        <button
          className="button secondary"
          disabled={busy || active}
          onClick={() =>
            void perform(() => post<RepairJob>("/repair-studies/reference"))
          }
        >
          Load published 3.0 study
        </button>
        <span className="muted">
          Recorded evidence is labeled separately from new execution.
        </span>
      </div>
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
      <section className="panel stack">
        <h2>Research protocol</h2>
        <p>
          Diagnose, test a repair against its control, then open the independent
          test partition. Statistical rules guide the plan; they are not a
          universal learned repair AI.
        </p>
        <form
          className="stack"
          onSubmit={(event) => {
            event.preventDefault();
            void perform(() => post<RepairJob>("/repair-studies", config));
          }}
        >
          <fieldset className="benchmark-fields" disabled={busy || active}>
            <div className="form-grid">
              <label className="field">
                Study suite
                <select
                  value={config.suite}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      suite: e.target.value as RepairConfig["suite"],
                    })
                  }
                >
                  <option value="natural">Real datasets · observational</option>
                  <option value="controlled">
                    Controlled injected failures
                  </option>
                  <option value="both">Controlled and real datasets</option>
                </select>
              </label>
              <label className="field">
                Natural dataset
                <select
                  value={
                    config.datasets.length === 3 ? "all" : config.datasets[0]
                  }
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      datasets:
                        e.target.value === "all"
                          ? initial.datasets
                          : [e.target.value],
                    })
                  }
                >
                  <option value="all">Diabetes, Breast Cancer and Wine</option>
                  <option value="diabetes">Diabetes · regression</option>
                  <option value="breast_cancer">
                    Breast Cancer · classification
                  </option>
                  <option value="wine">Wine · multiclass</option>
                </select>
              </label>
              <label className="field">
                Injected issue
                <select
                  value={config.issues.length > 1 ? "all" : config.issues[0]}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      issues:
                        e.target.value === "all"
                          ? initial.issues
                          : [e.target.value],
                    })
                  }
                >
                  <option value="all">Seven primary failure modes</option>
                  {Object.entries(issues).map(([key, name]) => (
                    <option key={key} value={key}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                Model family
                <select
                  value={
                    config.families.length === 2 ? "both" : config.families[0]
                  }
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      families:
                        e.target.value === "both"
                          ? ["mlp", "linear"]
                          : [e.target.value],
                    })
                  }
                >
                  <option value="both">MLP and linear SGD</option>
                  <option value="mlp">MLP · ReLU</option>
                  <option value="linear">Linear SGD</option>
                </select>
              </label>
              <label className="field">
                Seeds
                <input
                  type="number"
                  required
                  min={1}
                  max={5}
                  value={config.seeds.length}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      seeds: Array.from(
                        {
                          length: Math.max(
                            1,
                            Math.min(5, Number(e.target.value)),
                          ),
                        },
                        (_, i) => 101 + i * 106,
                      ),
                    })
                  }
                />
              </label>
              <label className="field">
                Trials per arm
                <input
                  type="number"
                  required
                  min={1}
                  max={8}
                  value={config.trials}
                  onChange={(e) => number("trials", Number(e.target.value))}
                />
              </label>
              <label className="field">
                Epochs per trial
                <input
                  type="number"
                  required
                  min={2}
                  max={60}
                  value={config.epochs}
                  onChange={(e) => number("epochs", Number(e.target.value))}
                />
              </label>
              <label className="field">
                Inclusive CPU / wall cap per arm (s)
                <input
                  type="number"
                  required
                  min={0.2}
                  max={15}
                  step={0.2}
                  value={config.seconds}
                  onChange={(e) => number("seconds", Number(e.target.value))}
                />
              </label>
            </div>
            <fieldset className="benchmark-methods">
              <legend>Comparison arms</legend>
              {(Object.entries(repairMethods) as [RepairMethod, string][]).map(
                ([key, name]) => (
                  <label key={key}>
                    <input
                      type="checkbox"
                      checked={config.methods.includes(key)}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          methods: e.target.checked
                            ? [...config.methods, key]
                            : config.methods.filter((m) => m !== key),
                        })
                      }
                    />
                    {name}
                  </label>
                ),
              )}
            </fieldset>
            <label className="benchmark-check">
              <input
                type="checkbox"
                checked={config.memory_warmup}
                onChange={(e) =>
                  setConfig({ ...config, memory_warmup: e.target.checked })
                }
              />
              Build a separately charged history on independent donor tasks.
              Exclude the target source.
            </label>
            <label className="benchmark-check">
              <input
                type="checkbox"
                checked={config.include_scheduler ?? false}
                onChange={(e) =>
                  setConfig({ ...config, include_scheduler: e.target.checked })
                }
              />
              Include the optional learning-rate scheduler. It was not included
              in the published study.
            </label>
          </fieldset>
          <div className="actions">
            <button
              className="button primary"
              type="submit"
              disabled={busy || active || config.methods.length < 2}
            >
              <Play size={15} />
              {busy ? "Submitting…" : "Run repair study"}
            </button>
            <span className="muted">
              Local CPU · bounded adapters · no uploaded Python
            </span>
          </div>
        </form>
      </section>
      <section className="panel stack">
        <div className="benchmark-heading">
          <h2>Experiment journal</h2>
          {job && <Status good={job.state === "completed"}>{job.state}</Status>}
        </div>
        {jobs.length > 0 && (
          <label className="field">
            Saved repair study
            <select
              value={id}
              onChange={(e) => {
                setId(e.target.value);
                setJob(undefined);
              }}
            >
              {jobs.map((row) => (
                <option key={row.id} value={row.id}>
                  {row.id.slice(0, 10)} · {row.config.suite} ·{" "}
                  {new Date(row.created).toLocaleString()}
                </option>
              ))}
            </select>
          </label>
        )}
        {!loaded ? (
          <p role="status">Loading saved studies…</p>
        ) : !job ? (
          <Empty>
            Run a controlled or observational study to collect diagnoses,
            interventions and independent evidence.
          </Empty>
        ) : (
          <>
            <p className="mono">Run {job.id}</p>
            {job.error && (
              <p className="error" role="alert">
                {job.error}
              </p>
            )}
            {active && (
              <div className="actions">
                <p role="status">
                  {job.state === "queued"
                    ? "Waiting for the shared local worker."
                    : "The worker is recording actual experiments."}
                </p>
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() =>
                    void perform(() =>
                      post<RepairJob>(`/repair-studies/${id}/cancel`),
                    )
                  }
                >
                  <Square size={13} />
                  Cancel study
                </button>
              </div>
            )}
            {job.events.length > 0 && (
              <details open={active}>
                <summary>Actual events · {job.events.length} recent</summary>
                <div
                  className="benchmark-log"
                  role="log"
                  aria-label="Repair experiment journal"
                >
                  {job.events.slice(-24).map((event) => (
                    <div key={event.seq}>
                      <time>{new Date(event.at).toLocaleTimeString()}</time>
                      <code>
                        {JSON.stringify(
                          Object.fromEntries(
                            Object.entries(event).filter(
                              ([key]) => !["seq", "at"].includes(key),
                            ),
                          ),
                        )}
                      </code>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </>
        )}
      </section>
      {result && (
        <section className="panel stack">
          {result.source_report && (
            <p className="muted">
              Published 3.0 study · recorded measurements, loaded explicitly. No
              new training was launched.
            </p>
          )}
          <div className="benchmark-heading">
            <h2>Repair science</h2>
            <label className="field">
              Investigated model
              <select
                value={investigation?.case_id ?? ""}
                onChange={(e) => setCaseId(e.target.value)}
              >
                {result.investigations.map((item) => (
                  <option value={item.case_id} key={item.case_id}>
                    {item.dataset} · {item.family} · seed {item.seed}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="benchmark-views" aria-label="Repair science views">
            {views.map((name) => (
              <button
                key={name}
                className={view === name ? "active" : ""}
                aria-pressed={view === name}
                onClick={() => setView(name)}
              >
                {name}
              </button>
            ))}
          </div>
          {view === "Failure Investigation" && (
            <div className="stack">
              <p>
                These are testable hypotheses. The score describes evidence
                strength, not the probability that a causal explanation is true.
                Model disagreement alone does not establish an incorrect label.
              </p>
              <Evidence
                title="Observed errors, groups and distributions"
                value={investigation?.observations}
              />
              {investigation?.hypotheses.map((finding) => (
                <details className="scientist-finding" key={finding.id}>
                  <summary>
                    <span>{finding.hypothesis}</span>
                    <span className="muted">
                      {finding.status.replaceAll("_", " ")} · score{" "}
                      {fmt(finding.evidence_score ?? finding.confidence)}
                    </span>
                  </summary>
                  <ul>
                    {finding.evidence.map((line, i) => (
                      <li key={i}>{pretty(line)}</li>
                    ))}
                  </ul>
                  <Evidence
                    title="Supporting and refuting experiments"
                    value={{
                      supporting: finding.supporting_experiments,
                      refuting: finding.refuting_experiments,
                      causal_status: finding.causal_status,
                    }}
                  />
                  <Evidence
                    title="Alternative explanations and proposed repairs"
                    value={{
                      alternatives: finding.alternatives,
                      repairs: finding.proposed_repairs,
                    }}
                  />
                </details>
              ))}
              <Evidence
                title="Examples recommended for label review"
                value={investigation?.suspect_rows}
              />
            </div>
          )}
          {view === "Experiment Brain" && (
            <div className="stack">
              <p>
                Choices combine observed evidence, expected benefit, estimated
                costs, risk and compatible prior experience. Each candidate is
                compared with its declared control; the final test is excluded
                from selection.
              </p>
              {rows
                .filter(
                  (row) =>
                    row.method === "repair3_full" ||
                    row.method === "repair3_cold",
                )
                .map((row) => (
                  <details
                    key={row.method}
                    open={row.method === "repair3_full"}
                  >
                    <summary>
                      {repairMethods[row.method]} · selected{" "}
                      {row.selected_action ?? "original checkpoint"}
                    </summary>
                    <Grid
                      heads={[
                        "Trial / hypothesis",
                        "Intervention",
                        "Prior gain estimate",
                        "CPU estimate s",
                        "Risk",
                        "Observed validation gain",
                      ]}
                      rows={row.decision_log.map((decision) => [
                        `${decision.trial} / ${decision.hypothesis}`,
                        `${decision.action_class} / ${decision.action}`,
                        fmt(decision.expected_gain_fraction),
                        fmt(decision.expected_cpu_seconds),
                        pretty(decision.risk),
                        fmt(decision.observed_validation_gain),
                      ])}
                    />
                    <Evidence
                      title="Decision reasons, alternatives and controlled experiments"
                      value={{
                        decisions: row.decision_log,
                        trials: row.trials,
                      }}
                    />
                  </details>
                ))}
            </div>
          )}
          {view === "Repair Memory" && (
            <div className="stack">
              <p>
                Similar past problems are evidence to weigh, not identical
                situations. Only source-independent compatible validation
                outcomes may influence this decision.
              </p>
              <Grid
                heads={[
                  "Mode",
                  "Selected action",
                  "Validation loss",
                  "Test loss",
                  "CPU s",
                ]}
                rows={[cold, full]
                  .filter((row) => !!row)
                  .map((row) => [
                    repairMethods[row.method],
                    row.selected_action ?? "original",
                    fmt(row.validation_loss),
                    fmt(row.test_loss),
                    fmt(row.costs.cpu_seconds),
                  ])}
              />
              {influences.length ? (
                <Grid
                  heads={[
                    "Past source",
                    "Intervention",
                    "Similarity",
                    "Validation reward",
                    "Cost",
                    "Rank contribution",
                  ]}
                  rows={influences.map((item) => [
                    item.source_id,
                    item.action,
                    fmt(item.similarity),
                    fmt(item.reward),
                    fmt(item.cost),
                    fmt(item.rank_contribution),
                  ])}
                />
              ) : (
                <Empty>
                  No compatible prior case influenced this model. This is a
                  measured absence, not evidence that memory helped.
                </Empty>
              )}
              <Evidence
                title="Complete retrieved-case provenance"
                value={influences}
              />
              <Evidence
                title="Donor construction costs"
                value={result.donor_costs}
              />
              <Evidence
                title="Recorded successful and unsuccessful cases"
                value={result.memory_cases}
              />
            </div>
          )}
          {view === "Scientific Benchmark" && (
            <div className="stack">
              {result.controlled_diagnostic_scores.by_issue.length > 0 && (
                <>
                  <h3>Diagnostic detection and false alarms</h3>
                  <p>
                    Heuristic threshold 0.5. Clean controls are evaluated by
                    false alarms; they are not a tenth fault class. These
                    small-sample results do not establish causal diagnostic
                    accuracy.
                  </p>
                  <Grid
                    heads={[
                      "Injected condition",
                      "Cases",
                      "Suspected recall",
                      "Top-1",
                      "Clean false alarms",
                    ]}
                    rows={result.controlled_diagnostic_scores.by_issue.map(
                      (score) => [
                        score.injected_issue,
                        score.cases,
                        score.suspected_recall === null
                          ? "Not applicable"
                          : fmt(score.suspected_recall),
                        score.top1_accuracy === null
                          ? "Not applicable"
                          : fmt(score.top1_accuracy),
                        score.false_positive_rate === null
                          ? "Not applicable"
                          : fmt(score.false_positive_rate),
                      ],
                    )}
                  />
                </>
              )}
              <p>
                Selected model / seed · primary {rows[0]?.metric}. Lower loss is
                better. Controlled diagnostic accuracy and held-out repair
                quality are evaluated separately.
              </p>
              <div className="benchmark-bars">
                {rows.map((row) => (
                  <div className="benchmark-bar-row" key={row.method}>
                    <span>{repairMethods[row.method]}</span>
                    <div className="benchmark-bar-track">
                      <div
                        style={{ width: `${(row.test_loss / max) * 100}%` }}
                      />
                    </div>
                    <strong>{fmt(row.test_loss)}</strong>
                  </div>
                ))}
              </div>
              <Grid
                heads={[
                  "Method",
                  "Validation",
                  "Test",
                  "CPU s",
                  "Epochs",
                  "Training runs",
                  "Cap exhausted",
                ]}
                rows={rows.map((row) => [
                  repairMethods[row.method],
                  fmt(row.validation_loss),
                  fmt(row.test_loss),
                  fmt(row.costs.cpu_seconds),
                  row.costs.epochs,
                  row.costs.training_runs,
                  row.costs.budget_exhausted ? "Yes" : "No",
                ])}
              />
              <Evidence
                title="Known injected faults and diagnostic accuracy"
                value={result.controlled_diagnostic_scores}
              />
              <Evidence
                title="Across-seed comparisons and uncertainty"
                value={result.comparisons}
              />
            </div>
          )}
          {view === "Proof Reports" && (
            <div className="stack">
              <h3>Independent evidence and limits</h3>
              <p>
                A repair can improve validation and fail on test. An accurate
                diagnosis can lead to an ineffective repair. Neither outcome is
                hidden or relabeled as success.
              </p>
              <Grid
                heads={[
                  "Method",
                  "Final independent proof",
                  "Recorded checkpoint",
                ]}
                rows={rows.map((row) => [
                  repairMethods[row.method],
                  <Evidence
                    key="proof"
                    title="Inspect proof and regressions"
                    value={row.proof}
                  />,
                  <Evidence
                    key="checkpoint"
                    title="Inspect numeric checkpoint"
                    value={row.checkpoint}
                  />,
                ])}
              />
              <ul>
                {result.limitations.map((line, i) => (
                  <li key={i}>{line}</li>
                ))}
              </ul>
              <Evidence
                title="Environment and frozen configuration"
                value={{
                  environment: result.environment,
                  config: result.config,
                }}
              />
              <div className="actions">
                {["json", "csv", "pdf"].map((format) => (
                  <a
                    className="button secondary"
                    key={format}
                    href={`${BASE}/repair-studies/${id}/export/${format}`}
                  >
                    <Download size={15} />
                    Export {format.toUpperCase()}
                  </a>
                ))}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
