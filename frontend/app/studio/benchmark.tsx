"use client";

import { useEffect, useState } from "react";
import { Download, Play, Square } from "lucide-react";
import { BASE, fmt, post, request } from "../api";
import { Empty, Grid, Status } from "./panels";
import {
  benchmarkMethods,
  type BenchmarkConfig,
  type BenchmarkJob,
  type BenchmarkMethod,
  type Json,
} from "./benchmark-types";

const initial: BenchmarkConfig = {
  datasets: ["diabetes", "breast_cancer", "wine"],
  seeds: [11, 23, 37],
  methods: (Object.keys(benchmarkMethods) as BenchmarkMethod[]).filter(
    (method) => method !== "taskmint_explore",
  ),
  trials: 4,
  epochs: 15,
  seconds: 5,
  hidden: 16,
  metric: "auto",
  memory_warmup: true,
  device: "cpu",
};
const views = [
  "Comparison",
  "Experiment Brain",
  "Memory Impact",
  "Scientific Report",
] as const;
type View = (typeof views)[number];
function Evidence({
  title,
  value,
}: {
  title: string;
  value: Json | undefined;
}) {
  return (
    <details className="benchmark-evidence">
      <summary>{title}</summary>
      <pre>{JSON.stringify(value, null, 2)}</pre>
    </details>
  );
}

export default function Benchmark() {
  const [config, setConfig] = useState<BenchmarkConfig>(initial);
  const [jobs, setJobs] = useState<BenchmarkJob[]>([]);
  const [job, setJob] = useState<BenchmarkJob>();
  const [id, setId] = useState("");
  const [view, setView] = useState<View>("Comparison");
  const [dataset, setDataset] = useState("diabetes");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [loaded, setLoaded] = useState(false);
  const active = job?.state === "running" || job?.state === "queued";
  const result = job?.result;

  useEffect(() => {
    let stopped = false;
    void request<BenchmarkJob[]>("/benchmarks")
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
        const next = await request<BenchmarkJob>("/benchmarks/" + id, {
          signal: controller.signal,
        });
        if (stopped) return;
        setJob(next);
        setDataset((old) =>
          next.config.datasets.includes(old) ? old : next.config.datasets[0],
        );
        if (["queued", "running"].includes(next.state))
          timer = setTimeout(poll, 800);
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

  async function start(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const next = await post<BenchmarkJob>("/benchmarks", config);
      setJobs((old) => [next, ...old]);
      setJob(next);
      setId(next.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function cancel() {
    if (!job) return;
    setBusy(true);
    setError("");
    try {
      setJob(await post<BenchmarkJob>(`/benchmarks/${job.id}/cancel`));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function loadReference() {
    setBusy(true);
    setError("");
    try {
      const next = await post<BenchmarkJob>("/benchmarks/reference");
      setJobs((old) => [next, ...old]);
      setJob(next);
      setId(next.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function numeric(key: "trials" | "epochs" | "seconds", value: number) {
    setConfig((old) => ({ ...old, [key]: value }));
  }
  const rows = result?.rows.filter((row) => row.dataset === dataset) ?? [];
  const means = (Object.keys(benchmarkMethods) as BenchmarkMethod[]).flatMap(
    (method) => {
      const group = rows.filter((row) => row.method === method);
      if (!group.length) return [];
      const average = (key: "test_loss" | "validation_loss") =>
        group.reduce((sum, row) => sum + row[key], 0) / group.length;
      return [
        {
          method,
          test: average("test_loss"),
          validation: average("validation_loss"),
          n: group.length,
          cpu: group.reduce((sum, row) => sum + row.costs.cpu_seconds, 0),
          gpu: group.reduce((sum, row) => sum + row.costs.gpu_seconds, 0),
          wall: group.reduce((sum, row) => sum + row.costs.wall_seconds, 0),
          fits: group.reduce((sum, row) => sum + row.costs.training_runs, 0),
        },
      ];
    },
  );
  const maxLoss = Math.max(...means.map((row) => row.test), 1e-8);

  return (
    <div className="benchmark stack">
      <div className="actions">
        <button
          className="button secondary"
          onClick={loadReference}
          disabled={busy || active}
        >
          Load published study
        </button>
        <span className="muted">
          Inspect the recorded 90-result study, or run your own configuration
          below.
        </span>
      </div>
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
      <section className="panel stack">
        <div className="benchmark-heading">
          <div>
            <h2>Benchmark configuration</h2>
            <p>
              Compare copied starting weights on real data. Freeze the protocol
              before opening test results.
            </p>
          </div>
        </div>
        <form className="stack" onSubmit={start}>
          <fieldset disabled={busy || active} className="benchmark-fields">
            <div className="form-grid">
              <label className="field">
                Compute device
                <select
                  value={config.device ?? "cpu"}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      device: e.target.value as "cpu" | "cuda",
                    })
                  }
                >
                  <option value="cpu">CPU · sklearn benchmark</option>
                  <option value="cuda">CUDA · optional PyTorch adapter</option>
                </select>
              </label>
              <label className="field">
                Model
                <select
                  value={config.hidden}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      hidden: Number(e.target.value) as 16 | 32,
                    })
                  }
                >
                  <option value={16}>Benchmark MLP · 16 hidden units</option>
                  <option value={32}>Benchmark MLP · 32 hidden units</option>
                </select>
              </label>
              <label className="field">
                Dataset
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
                      metric: "auto",
                    })
                  }
                >
                  <option value="all">All three real datasets</option>
                  <option value="diabetes">Diabetes · regression</option>
                  <option value="breast_cancer">Breast Cancer Wisconsin</option>
                  <option value="wine">Wine · three classes</option>
                </select>
              </label>
              <label className="field">
                Primary metric
                <select
                  value={config.metric}
                  onChange={(e) =>
                    setConfig({ ...config, metric: e.target.value })
                  }
                >
                  <option value="auto">Auto · MAE / log loss</option>
                  <option value="mae">MAE · regression</option>
                  <option value="rmse">RMSE · regression</option>
                  <option value="log_loss">Log loss · classification</option>
                  <option value="error_rate">
                    Error rate · classification
                  </option>
                </select>
              </label>
              <label className="field">
                Seeds
                <input
                  type="number"
                  min={1}
                  max={10}
                  required
                  value={config.seeds.length}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      seeds: Array.from(
                        {
                          length: Math.max(
                            1,
                            Math.min(10, Number(e.target.value)),
                          ),
                        },
                        (_, i) => 11 + i * 12,
                      ),
                    })
                  }
                />
              </label>
              <label className="field">
                Maximum trials per search
                <input
                  type="number"
                  min={1}
                  max={12}
                  required
                  value={config.trials}
                  onChange={(e) => numeric("trials", Number(e.target.value))}
                />
              </label>
              <label className="field">
                Epochs per search trial
                <input
                  type="number"
                  min={2}
                  max={100}
                  required
                  value={config.epochs}
                  onChange={(e) => numeric("epochs", Number(e.target.value))}
                />
              </label>
              <label className="field">
                CPU and wall cap per arm (s)
                <input
                  type="number"
                  min={0.2}
                  max={30}
                  step={0.1}
                  required
                  value={config.seconds}
                  onChange={(e) => numeric("seconds", Number(e.target.value))}
                />
              </label>
            </div>
            <fieldset className="benchmark-methods">
              <legend>Comparison methods</legend>
              {(
                Object.entries(benchmarkMethods) as [BenchmarkMethod, string][]
              ).map(([method, label]) => (
                <label key={method}>
                  <input
                    type="checkbox"
                    checked={config.methods.includes(method)}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        methods: e.target.checked
                          ? [...config.methods, method]
                          : config.methods.filter((m) => m !== method),
                      })
                    }
                  />
                  {label}
                </label>
              ))}
            </fieldset>
            <label className="benchmark-check">
              <input
                type="checkbox"
                checked={config.memory_warmup}
                onChange={(e) =>
                  setConfig({ ...config, memory_warmup: e.target.checked })
                }
              />
              Build validation-only donor history on other selected datasets.
              Show its cost separately.
            </label>
          </fieldset>
          <div className="actions">
            <button
              className="button primary"
              disabled={busy || active || config.methods.length < 2}
              type="submit"
            >
              <Play size={15} />
              {busy ? "Submitting…" : "Run benchmark"}
            </button>
            <span className="muted">
              Local compute · no paid APIs · fixed architecture across arms
            </span>
          </div>
        </form>
      </section>
      <section className="panel stack" aria-labelledby="benchmark-live-title">
        <div className="benchmark-heading">
          <h2 id="benchmark-live-title">Live experiments</h2>
          {job && <Status good={job.state === "completed"}>{job.state}</Status>}
        </div>
        {jobs.length > 0 && (
          <label className="field">
            Saved benchmark
            <select
              value={id}
              onChange={(e) => {
                setId(e.target.value);
                setJob(undefined);
              }}
            >
              {jobs.map((row) => (
                <option key={row.id} value={row.id}>
                  {row.id.slice(0, 10)} · {row.config.datasets.join(", ")} ·{" "}
                  {new Date(row.created).toLocaleString()}
                </option>
              ))}
            </select>
          </label>
        )}
        {!loaded ? (
          <p role="status">Loading saved benchmarks…</p>
        ) : !job ? (
          <Empty>
            Choose a configuration and run a benchmark. Training events and
            measured results will appear here.
          </Empty>
        ) : (
          <>
            <p className="mono">Run {job.id}</p>
            {job.error && (
              <p role="alert" className="error">
                {job.error}
              </p>
            )}
            {active && (
              <div className="actions">
                <p role="status">
                  {job.state === "queued"
                    ? "Waiting for the local worker."
                    : "The worker is measuring real experiments."}
                </p>
                <button
                  className="button secondary"
                  onClick={cancel}
                  disabled={busy}
                >
                  <Square size={13} />
                  Cancel benchmark
                </button>
              </div>
            )}
            {job.events.length > 0 && (
              <details open={active}>
                <summary>
                  Measured event log · {job.events.length} recent events
                </summary>
                <div
                  className="benchmark-log"
                  role="log"
                  aria-label="Benchmark event log"
                >
                  {job.events.slice(-30).map((event) => (
                    <div key={event.seq}>
                      <time>{new Date(event.at).toLocaleTimeString()}</time>
                      <code>
                        {JSON.stringify(
                          Object.fromEntries(
                            Object.entries(event).filter(
                              ([key]) => !["at", "seq"].includes(key),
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
              Published reference study · recorded measurements, loaded into
              your history. This action did not launch new training.
            </p>
          )}
          <div className="benchmark-heading">
            <h2>Research evidence</h2>
            <label className="field">
              Inspect dataset
              <select
                value={dataset}
                onChange={(e) => setDataset(e.target.value)}
              >
                {job?.config.datasets.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
            </label>
          </div>
          <div className="benchmark-views" aria-label="Research evidence views">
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
          {view === "Comparison" && (
            <div className="stack">
              <p>
                Mean held-out {rows[0]?.metric} across {means[0]?.n} seed(s).
                Lower is better. Bars show measured loss, without rescaling
                datasets together.
              </p>
              <div className="benchmark-bars">
                {means.map((row) => (
                  <div className="benchmark-bar-row" key={row.method}>
                    <span>{benchmarkMethods[row.method]}</span>
                    <div className="benchmark-bar-track">
                      <div
                        style={{ width: `${(row.test / maxLoss) * 100}%` }}
                      />
                    </div>
                    <strong>{fmt(row.test)}</strong>
                  </div>
                ))}
              </div>
              <Grid
                heads={[
                  "Method",
                  "Validation mean",
                  "Test mean",
                  "CPU s / total",
                  "GPU training s / total",
                  "Wall s / total",
                  "Training runs",
                ]}
                rows={means.map((row) => [
                  benchmarkMethods[row.method],
                  fmt(row.validation),
                  fmt(row.test),
                  fmt(row.cpu),
                  fmt(row.gpu),
                  fmt(row.wall),
                  row.fits,
                ])}
              />
              <Evidence
                title="Paired comparisons and uncertainty"
                value={result.comparisons}
              />
            </div>
          )}
          {view === "Experiment Brain" && (
            <div className="stack">
              <p>
                A reproducible statistical heuristic ranks hypotheses and
                updates choices from observed validation gain and cost. It is
                not a newly trained AI.
              </p>
              {rows
                .filter(
                  (row) =>
                    row.method === "taskmint_full" ||
                    row.method === "taskmint_cold",
                )
                .map((row) => (
                  <details key={`${row.method}-${row.seed}`}>
                    <summary>
                      {benchmarkMethods[row.method]} · seed {row.seed}
                    </summary>
                    <Evidence
                      title="Detected validation weaknesses"
                      value={row.diagnostics}
                    />
                    <ul>
                      {row.hypotheses.map((h) => (
                        <li key={h.id}>{h.claim}</li>
                      ))}
                    </ul>
                    <Grid
                      heads={[
                        "Trial",
                        "Reason",
                        "Validation loss",
                        "Gain",
                        "CPU s",
                      ]}
                      rows={row.trials.map((trial) => [
                        trial.number,
                        trial.reason,
                        fmt(trial.validation_loss),
                        fmt(trial.validation_gain),
                        fmt(trial.cpu_seconds),
                      ])}
                    />
                    <Evidence
                      title="Exact trial settings and measurements"
                      value={row.trials as unknown as Json}
                    />
                  </details>
                ))}
            </div>
          )}
          {view === "Memory Impact" && (
            <div className="stack">
              <p>
                Cold start and memory-assisted runs use the same ceilings. Donor
                cases exclude the current dataset; all advice comes from
                validation outcomes. A small number of independent datasets
                makes transfer evidence preliminary.
              </p>
              <Grid
                heads={[
                  "Mode / seed",
                  "Matching cases",
                  "First useful trial",
                  "First useful CPU s",
                  "Failed trials",
                  "Test loss",
                ]}
                rows={rows
                  .filter(
                    (row) =>
                      row.method === "taskmint_cold" ||
                      row.method === "taskmint_full",
                  )
                  .map((row) => [
                    `${benchmarkMethods[row.method]} / ${row.seed}`,
                    row.memory_matches,
                    row.first_useful_trial ?? "None",
                    row.first_useful_cpu_seconds === null
                      ? "None"
                      : fmt(row.first_useful_cpu_seconds),
                    row.failed_experiments,
                    fmt(row.test_loss),
                  ])}
              />
              <Evidence
                title="Donor construction costs"
                value={result.donor_costs}
              />
              <Evidence
                title="Recorded validation-only memory cases"
                value={result.memory_cases}
              />
            </div>
          )}
          {view === "Scientific Report" && (
            <div className="stack">
              <h3>Measured findings and limits</h3>
              <p>
                Validation improvement and held-out improvement are reported
                separately. Intervals across overlapping splits are descriptive.
                An uncertain comparison does not establish superiority.
              </p>
              <ul>
                {result.limitations.map((line, i) => (
                  <li key={i}>{line}</li>
                ))}
              </ul>
              <Grid
                heads={["Method / seed", "Held-out metrics", "Proof"]}
                rows={rows.map((row) => [
                  `${benchmarkMethods[row.method]} / ${row.seed}`,
                  <Evidence
                    key="metrics"
                    title="Inspect metrics"
                    value={row.test_metrics}
                  />,
                  <Evidence
                    key="proof"
                    title="Inspect paired evidence"
                    value={row.proof}
                  />,
                ])}
              />
              <Evidence
                title="Environment and versions"
                value={result.environment}
              />
              <Evidence
                title="Complete frozen configuration"
                value={result.config as unknown as Json}
              />
              <div className="actions">
                {["json", "csv", "pdf"].map((format) => (
                  <a
                    className="button secondary"
                    href={`${BASE}/benchmarks/${job?.id}/export/${format}`}
                    key={format}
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
