"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowDownToLine,
  Check,
  Database,
  FlaskConical,
  Play,
  RotateCcw,
  Terminal,
  Upload,
} from "lucide-react";
import {
  BASE,
  fmt,
  isActive,
  methodLabel,
  metrics,
  metricText,
  post,
  request,
  type Config,
  type Dataset,
  type Diagnostic,
  type Episode,
  type Method,
  type Model,
  type RunDetail,
  type RunEvent,
  type Transfer,
  type Trial,
  type World,
} from "../api";

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="empty">
      <FlaskConical size={23} aria-hidden="true" />
      <p>{children}</p>
    </div>
  );
}
export function Status({
  children,
  good = false,
}: {
  children: ReactNode;
  good?: boolean;
}) {
  return (
    <span className={"status" + (good ? " good" : "")}>
      <i aria-hidden="true" />
      {children}
    </span>
  );
}
export function Grid({
  heads,
  rows,
}: {
  heads: string[];
  rows: ReactNode[][];
}) {
  return (
    <div
      className="table-wrap"
      tabIndex={0}
      role="region"
      aria-label={heads[0] + " table"}
    >
      <table>
        <thead>
          <tr>
            {heads.map((head) => (
              <th scope="col" key={head}>
                {head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ImportPanel({
  kind,
  model,
  saved,
}: {
  kind: "model" | "dataset";
  model?: Model;
  saved: (item: Model | Dataset) => void;
}) {
  const [file, setFile] = useState<File>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const locked = kind === "dataset" && !model;
  async function upload(event: React.FormEvent) {
    event.preventDefault();
    if (!file || locked) return;
    setLoading(true);
    setError("");
    try {
      const query = new URLSearchParams({ name: file.name.slice(0, 80) });
      if (kind === "dataset" && model) query.set("model_id", model.id);
      const result = await request<Model | Dataset>(
        "/imports/" + kind + "?" + query,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        },
      );
      saved(result);
      if (input.current) input.current.value = "";
      setFile(undefined);
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setLoading(false);
    }
  }
  return (
    <form className="panel stack" onSubmit={upload}>
      <div className="panel-title">
        <Upload size={17} />
        <h2>Import {kind}</h2>
      </div>
      {kind === "model" ? (
        <p>Choose a taskmint.mlp/1 JSON file containing numeric weights.</p>
      ) : (
        <p>
          {model
            ? "CSV columns must match " +
              model.name +
              ", plus target and optional group."
            : "Select a model before importing its dataset."}
        </p>
      )}
      <label className="field">
        {" "}
        {kind === "model" ? "Model file" : "Dataset file"}
        <input
          ref={input}
          type="file"
          accept={kind === "model" ? ".json" : ".csv"}
          required
          disabled={locked || loading}
          onChange={(event) => {
            setFile(event.currentTarget.files?.[0]);
            setError("");
          }}
        />
      </label>
      <div className="actions">
        <button
          className="button primary"
          disabled={locked || !file || loading}
        >
          {loading ? "Validating…" : "Register " + kind}
        </button>
        <a href={BASE + "/samples/regression/" + kind}>
          Download example <ArrowDownToLine size={14} />
        </a>
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </form>
  );
}

export function RenameArtifact({
  item,
  saved,
}: {
  item: Model | Dataset;
  saved: (item: Model | Dataset) => void;
}) {
  const [name, setName] = useState(item.name);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [failed, setFailed] = useState(false);
  async function rename(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    setFailed(false);
    try {
      const result = await request<Model | Dataset>("/artifacts/" + item.id, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      saved(result);
      setName(result.name);
      setMessage("Name saved.");
    } catch (error) {
      setFailed(true);
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <details className="panel">
      <summary>Rename {item.kind}</summary>
      <form className="stack rename-form" onSubmit={rename}>
        <label className="field">
          Display name
          <input
            value={name}
            required
            maxLength={80}
            onChange={(event) => {
              setName(event.target.value);
              setMessage("");
            }}
          />
        </label>
        <div className="actions">
          <button
            className="button secondary"
            disabled={busy || !name.trim() || name.trim() === item.name}
          >
            Save name
          </button>
          {message && (
            <span
              role={failed ? "alert" : "status"}
              className={failed ? "error" : undefined}
            >
              {message}
            </span>
          )}
        </div>
      </form>
    </details>
  );
}

export function ModelCard({ model }: { model?: Model }) {
  if (!model)
    return (
      <Empty>
        Register a model to inspect its inputs and supported interventions.
      </Empty>
    );
  const m = model.metadata;
  return (
    <section className="panel stack">
      <div className="panel-title">
        <h2>{model.name}</h2>
        <Status>{m.task}</Status>
      </div>
      <dl className="facts">
        {[
          ["Format", m.format],
          ["Output", m.output],
          ["Parameters", m.parameters],
          ["Inputs", m.features.join(", ")],
          ["Layer widths", m.layers.join(" → ")],
          ["Interventions", m.interventions.join(", ")],
        ].map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <p>{m.limitations}</p>
    </section>
  );
}
export function DatasetCard({ dataset }: { dataset?: Dataset }) {
  if (!dataset)
    return (
      <Empty>
        Register a compatible dataset to inspect its schema and partitions.
      </Empty>
    );
  const d = dataset.metadata;
  return (
    <section className="panel stack">
      <div className="panel-title">
        <Database size={17} />
        <h2>{dataset.name}</h2>
        {d.synthetic && <Status>Synthetic</Status>}
      </div>
      <div className="stats-grid">
        {(
          [
            ["Rows", d.rows],
            ["Train", d.train],
            ["Validation", d.validation],
            ["Held-out test", d.test],
          ] as const
        ).map(([key, value]) => (
          <div key={key} className="stat">
            <span>{key}</span>
            <strong>{fmt(value)}</strong>
          </div>
        ))}
      </div>
      <h3>Training distributions</h3>
      <Grid
        heads={["Feature", "Mean", "Std. dev.", "Minimum", "Maximum"]}
        rows={d.features.map((row) => [
          row.name,
          fmt(row.mean),
          fmt(row.std),
          fmt(row.min),
          fmt(row.max),
        ])}
      />
      <Grid
        heads={["Group", "Training rows"]}
        rows={d.groups.map((row) => [row.group, fmt(row.rows)])}
      />
    </section>
  );
}
export const defaults = {
  trials: 3,
  epochs: 32,
  seconds: 45,
  tolerance: 0.07,
  seed: 42,
};

export function Lab({
  model,
  dataset,
  start,
  busy,
}: {
  model?: Model;
  dataset?: Dataset;
  start: (config: Config) => void;
  busy: boolean;
}) {
  const allowed = metrics[model?.metadata.task ?? "regression"];
  const [metric, setMetric] = useState(allowed[0]);
  const [values, setValues] = useState(defaults);
  const activeMetric = allowed.includes(metric) ? metric : allowed[0];
  const match =
    model &&
    dataset &&
    model.metadata.task === dataset.metadata.task &&
    model.metadata.features.join() === dataset.metadata.schema.join();
  const fields = [
    ["trials", "Trials", 1, 4, 1],
    ["epochs", "Epochs per trial", 5, 100, 1],
    ["seconds", "Time budget (s)", 5, 180, 1],
    ["tolerance", "Allowed group loss increase (%)", 0, 30, 1],
    ["seed", "Random seed", 0, 2147483647, 1],
  ] as const;
  return (
    <form
      className="panel stack"
      onSubmit={(event) => {
        event.preventDefault();
        start({ ...values, metric: activeMetric });
      }}
    >
      <div className="panel-title">
        <FlaskConical size={17} />
        <h2>Configure an experiment</h2>
      </div>
      <p>
        {match
          ? model.name + " / " + dataset.name
          : "Select a model and a compatible dataset to continue."}
      </p>
      <div className="form-grid">
        <label className="field">
          Primary metric
          <select
            value={activeMetric}
            onChange={(event) =>
              setMetric(event.target.value as Config["metric"])
            }
          >
            {allowed.map((value) => (
              <option value={value} key={value}>
                {metricText[value]}
              </option>
            ))}
          </select>
        </label>
        {fields.map(([key, title, min, max, step]) => (
          <label className="field" key={key}>
            {title}
            <input
              type="number"
              required
              min={min}
              max={max}
              step={step}
              value={
                Number.isNaN(values[key])
                  ? ""
                  : key === "tolerance"
                    ? Math.round(values[key] * 100)
                    : values[key]
              }
              onChange={(event) =>
                setValues((old) => ({
                  ...old,
                  [key]:
                    event.target.valueAsNumber /
                    (key === "tolerance" ? 100 : 1),
                }))
              }
            />
          </label>
        ))}
      </div>
      <div className="actions">
        <button className="button primary" disabled={!match || busy}>
          <Play size={15} /> {busy ? "Submitting…" : "Start experiment"}
        </button>
      </div>
    </form>
  );
}

export function Diagnostics({
  detail,
  plan,
}: {
  detail?: Diagnostic;
  plan: Method[];
}) {
  if (!detail)
    return (
      <Empty>
        The baseline diagnostic appears when an experiment evaluates its
        validation partition.
      </Empty>
    );
  return (
    <div className="stack">
      <section className="panel stack">
        <div className="panel-title">
          <h2>Validation baseline</h2>
          <strong className="mono">{fmt(detail.baseline)}</strong>
        </div>
        <p>
          {detail.interpretation} Evaluated {fmt(detail.rows)} validation rows.
        </p>
        <Grid
          heads={["Group", "Rows", "Loss", "Adjusted p"]}
          rows={detail.slices.map((slice) => [
            slice.group,
            slice.rows,
            fmt(slice.loss),
            slice.adjusted_p === null ? "—" : fmt(slice.adjusted_p),
          ])}
        />
      </section>
      <section className="panel stack">
        <h2>Experiment plan</h2>
        <Grid
          heads={["Intervention", "Hypothesis", "Matching cases"]}
          rows={plan.map((method) => [
            methodLabel(method.id),
            method.reason,
            method.matching_cases,
          ])}
        />
      </section>
      <section className="panel stack">
        <h2>Data acquisition</h2>
        <p>Relative priority assumes equal collection cost per example.</p>
        <Grid
          heads={["Group", "Train rows", "Priority", "Recommended examples"]}
          rows={detail.acquisition.map((item) => [
            item.group,
            item.train_rows,
            fmt(item.priority),
            item.request,
          ])}
        />
      </section>
    </div>
  );
}

function eventText(event: RunEvent) {
  switch (event.type) {
    case "epoch":
      return (
        methodLabel(event.method) +
        " · epoch " +
        event.epoch +
        " · validation loss " +
        fmt(event.loss)
      );
    case "trial":
      return "Started " + methodLabel(event.method);
    case "trial_complete":
      return (
        "Saved " +
        methodLabel(event.method) +
        " · best epoch " +
        event.best_epoch
      );
    case "diagnostics":
      return "Baseline and plan recorded";
    case "proof":
      return "Opened held-out evaluation for " + methodLabel(event.selected);
  }
}

export function TraceChart({ events }: { events: RunEvent[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const draw = () => {
      const context = element.getContext("2d");
      if (!context) return;
      const width = element.clientWidth,
        height = element.clientHeight;
      const dpr = Math.min(devicePixelRatio, 2);
      element.width = width * dpr;
      element.height = height * dpr;
      context.scale(dpr, dpr);
      const points = events.filter((event) => event.type === "epoch");
      const values = points.map((event) => event.loss);
      const min = Math.min(...values),
        max = Math.max(...values);
      const styles = getComputedStyle(element);
      context.strokeStyle = styles.getPropertyValue("--line");
      for (let i = 1; i < 5; i++) {
        context.beginPath();
        context.moveTo(0, (height * i) / 5);
        context.lineTo(width, (height * i) / 5);
        context.stroke();
      }
      context.strokeStyle = styles.getPropertyValue("--accent");
      context.lineWidth = 2;
      context.beginPath();
      points.forEach((point, i) => {
        const x = 6 + ((width - 12) * i) / Math.max(1, points.length - 1);
        const y =
          9 +
          (height - 18) * (1 - (point.loss - min) / Math.max(1e-10, max - min));
        if (i && point.method === points[i - 1].method) context.lineTo(x, y);
        else context.moveTo(x, y);
      });
      context.stroke();
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    const theme = new MutationObserver(draw);
    theme.observe(document.querySelector(".studio") ?? document.body, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
    return () => {
      observer.disconnect();
      theme.disconnect();
    };
  }, [events]);
  return (
    <canvas
      ref={canvas}
      className="trace-chart"
      aria-label="Validation loss at each recorded epoch. Exact values are in the event log."
      role="img"
    />
  );
}

export function Training({
  run,
  cancel,
  busy,
}: {
  run?: RunDetail;
  cancel: () => void;
  busy: boolean;
}) {
  if (!run)
    return (
      <Empty>
        Choose a run or start an experiment to see its measured training trace.
      </Empty>
    );
  const trials: Trial[] =
    run.report?.trials ??
    run.events.filter((event) => event.type === "trial_complete");
  const latest = run.events.slice(-90).reverse();
  const hasMetrics = run.events.some((event) => event.type === "epoch");
  return (
    <div className="stack">
      <section className="panel stack">
        <div className="panel-title">
          <h2>{run.id.slice(0, 10)}</h2>
          <Status good={run.state === "completed"}>{run.state}</Status>
          {isActive(run) && (
            <button
              className="button secondary end"
              disabled={busy}
              onClick={cancel}
            >
              Cancel run
            </button>
          )}
        </div>
        <p role="status">
          {run.error ||
            (run.state === "running"
              ? [
                  run.progress.stage,
                  run.progress.method && methodLabel(run.progress.method),
                  run.progress.epoch !== undefined &&
                    "Epoch " + run.progress.epoch + " / " + run.config.epochs,
                ]
                  .filter(Boolean)
                  .join(" · ")
              : run.state)}
        </p>
        {hasMetrics && (
          <>
            <h3>Validation loss</h3>
            <TraceChart events={run.events} />
          </>
        )}
        {trials.length > 0 && (
          <Grid
            heads={[
              "Trial",
              "Best loss",
              "Best epoch",
              "Epochs run",
              "Wall (s)",
              "CPU (s)",
            ]}
            rows={trials.map((row) => [
              methodLabel(row.method),
              fmt(row.validation_loss),
              row.best_epoch,
              row.epochs,
              fmt(row.wall_seconds),
              fmt(row.cpu_seconds ?? 0),
            ])}
          />
        )}
      </section>
      <section className="panel stack">
        <div className="panel-title">
          <Terminal size={17} />
          <h2>Event log</h2>
        </div>
        {latest.length ? (
          <ol className="logs">
            {latest.map((event) => (
              <li key={event.seq}>
                <time dateTime={event.at}>
                  {new Date(event.at).toLocaleTimeString()}
                </time>
                <span>{eventText(event)}</span>
              </li>
            ))}
          </ol>
        ) : (
          <p>Waiting for the worker.</p>
        )}
      </section>
    </div>
  );
}

export function ProofReport({ run }: { run?: RunDetail }) {
  if (!run?.report)
    return (
      <Empty>
        A proof report is available when training and held-out verification
        complete.
      </Empty>
    );
  const r = run.report,
    p = r.proof;
  return (
    <div className="stack">
      <section className="panel proof-panel stack">
        <div className="panel-title">
          <h2>Held-out evaluation</h2>
          <Status good={p.accepted}>
            {p.accepted ? "Verified improvement" : "Improvement unconfirmed"}
          </Status>
        </div>
        <p>
          {p.reason} {r.synthetic ? "Synthetic benchmark. " : ""}
          {fmt(p.rows)} held-out rows · {metricText[p.metric]} · lower is
          better.
        </p>
        <div className="stats-grid">
          {(
            [
              ["Baseline", fmt(p.baseline)],
              ["Candidate", fmt(p.candidate)],
              [
                "Relative gain",
                p.gain_percent === null ? "—" : fmt(p.gain_percent) + "%",
              ],
              ["Paired 95% interval", p.interval.map(fmt).join(" to ")],
            ] as const
          ).map(([title, value]) => (
            <div className="stat" key={title}>
              <span>{title}</span>
              <strong>{value}</strong>
            </div>
          ))}
        </div>
        <div className="actions">
          {r.download_available && (
            <a
              className="button primary"
              href={BASE + "/runs/" + run.id + "/checkpoint"}
            >
              <ArrowDownToLine size={16} /> Download verified model
            </a>
          )}
          <a
            className="button secondary"
            href={BASE + "/runs/" + run.id + "/report"}
          >
            <ArrowDownToLine size={16} /> Download report
          </a>
        </div>
      </section>
      <section className="panel stack">
        <h2>Group regression checks</h2>
        <Grid
          heads={["Group", "Rows", "Baseline", "Candidate", "Guard"]}
          rows={p.groups.map((group) => [
            group.group,
            group.rows,
            fmt(group.baseline),
            fmt(group.candidate),
            group.regression
              ? "Exceeded"
              : group.guarded
                ? "Passed"
                : "Small group",
          ])}
        />
        <p>
          Allowed increase {fmt(p.tolerance * 100)}% per guarded group. Groups
          with fewer than 12 rows are reported descriptively.
        </p>
      </section>
      <section className="panel stack">
        <h2>Reliability and reproduction</h2>
        <Grid
          heads={["Check", "Baseline", "Candidate"]}
          rows={p.secondary
            .map((row) => [
              metricText[row.metric],
              fmt(row.baseline),
              fmt(row.candidate),
            ])
            .concat([
              [
                "Mean prediction shift under input noise",
                fmt(p.sensitivity.baseline_shift),
                fmt(p.sensitivity.candidate_shift),
              ],
            ])}
        />
        <dl className="facts">
          <div>
            <dt>Selected</dt>
            <dd>{methodLabel(r.chosen_method)}</dd>
          </div>
          <div>
            <dt>Seed</dt>
            <dd>{r.seed}</dd>
          </div>
          <div>
            <dt>Worker time</dt>
            <dd>
              {fmt(r.wall_seconds)} s wall · {fmt(r.cpu_seconds ?? 0)} s CPU
            </dd>
          </div>
          <div>
            <dt>Split / algorithm</dt>
            <dd>
              {r.split_version} / v{r.algorithm_version}
            </dd>
          </div>
          <div>
            <dt>Model SHA-256</dt>
            <dd className="mono">{r.model_sha256}</dd>
          </div>
          <div>
            <dt>Dataset SHA-256</dt>
            <dd className="mono">{r.dataset_sha256}</dd>
          </div>
        </dl>
      </section>
    </div>
  );
}

export function Worlds() {
  const [world, setWorld] = useState<World>("shop");
  const [actions, setActions] = useState<string[]>([]);
  const [result, setResult] = useState<Episode>();
  const [transfer, setTransfer] = useState<Transfer>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  function reset(next = world) {
    setWorld(next);
    setActions([]);
    setResult(undefined);
    setError("");
  }
  async function act(action: string) {
    setBusy(true);
    setError("");
    try {
      const sequence = [...actions, action];
      setResult(await post<Episode>("/worlds/" + world, { actions: sequence }));
      setActions(sequence);
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function compare() {
    setBusy(true);
    setError("");
    try {
      setTransfer(await request<Transfer>("/transfer"));
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="stack">
      <section className="panel stack">
        <div className="panel-title">
          <h2>Agent environment</h2>
          {result?.state.complete && (
            <Status good={result.passed}>
              {result.passed ? "Verified" : "Completed with violations"}
            </Status>
          )}
        </div>
        <label className="field">
          World
          <select
            value={world}
            disabled={busy}
            onChange={(event) => reset(event.target.value as World)}
          >
            <option value="shop">Supply shop</option>
            <option value="dispatch">Payload dispatch</option>
          </select>
        </label>
        <p>
          {result?.goal ??
            "Inspect the constraint, select an option and commit it for verification."}
        </p>
        <div className="actions">
          {[
            ["inspect", "Inspect"],
            ["select:standard", "Select standard"],
            ["select:premium", "Select premium"],
            ["commit", "Commit"],
          ].map(([action, label]) => (
            <button
              className="button secondary"
              key={action}
              disabled={busy || result?.state.complete || actions.length >= 32}
              onClick={() => act(action)}
            >
              {label}
            </button>
          ))}
          <button
            className="button ghost"
            disabled={busy}
            onClick={() => reset()}
          >
            <RotateCcw size={14} /> Reset
          </button>
        </div>
        {result && (
          <Grid
            heads={["Action", "Rule check", "Observation"]}
            rows={result.trace.map((event) => [
              event.action,
              event.allowed ? (
                <Check size={16} aria-label="Allowed" />
              ) : (
                "Blocked"
              ),
              event.message,
            ])}
          />
        )}
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
      </section>
      <section className="panel stack">
        <h2>Evaluate rule transfer</h2>
        <p>
          Compare a fixed selection policy with a constraint-checking policy in
          both generated environments.
        </p>
        <div>
          <button className="button primary" disabled={busy} onClick={compare}>
            <Play size={15} /> Evaluate transfer
          </button>
        </div>
        {transfer && (
          <>
            <p>
              {transfer.policy} {transfer.note}
            </p>
            <Grid
              heads={["World", "Before", "After", "Episodes"]}
              rows={Object.entries(transfer.domains).map(([name, result]) => [
                name,
                result.before,
                result.after,
                result.episodes,
              ])}
            />
            {Object.entries(transfer.domains).map(([name, domain]) =>
              domain.counterfactual.map((evidence) => (
                <details key={name}>
                  <summary>{name} paired scenario</summary>
                  <p>
                    Limit {evidence.limit} ·{" "}
                    {Object.entries(evidence.options)
                      .map(([option, cost]) => option + " " + cost)
                      .join(" · ")}
                  </p>
                  <Grid
                    heads={["Policy", "Result", "Actions"]}
                    rows={["baseline", "candidate"].map((policy) => {
                      const episode =
                        evidence[policy as "baseline" | "candidate"];
                      return [
                        policy,
                        episode.passed ? "Passed" : "Failed",
                        episode.trace.map((event) => event.action).join(" → "),
                      ];
                    })}
                  />
                </details>
              )),
            )}
          </>
        )}
      </section>
    </div>
  );
}
