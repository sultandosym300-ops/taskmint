"use client";

import { useCallback, useEffect, useState } from "react";
import { ArrowRight, Download, Square } from "lucide-react";
import { BASE, fmt, post, request } from "../api";
import { Empty, Grid, Status } from "./panels";

export type RecordValue = Record<string, unknown>;
export type LocalJob = {
  id: string;
  state: string;
  created: string;
  error: string | null;
  config: RecordValue;
  result: RecordValue | null;
  events: RecordValue[];
};
export const record = (value: unknown): RecordValue =>
  value && typeof value === "object" && !Array.isArray(value)
    ? (value as RecordValue)
    : {};
export function Evidence({ title, value }: { title: string; value: unknown }) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className="benchmark-evidence"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>{title}</summary>
      {open && <pre>{JSON.stringify(value, null, 2)}</pre>}
    </details>
  );
}
type Asset = {
  id: string;
  name: string;
  kind: string;
  metadata: {
    task?: string;
    features?: string[];
    rows?: number;
    family?: string;
  };
};

export function ReliableMemory() {
  const [data, setData] = useState<RecordValue>(),
    [assets, setAssets] = useState<Asset[]>([]),
    [model, setModel] = useState(""),
    [dataset, setDataset] = useState(""),
    [error, setError] = useState("");
  useEffect(() => {
    void request<Asset[]>("/artifacts")
      .then(setAssets)
      .catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    let stopped = false;
    setError("");
    void request<RecordValue>(
      "/autonomy/memory" +
        (model && dataset ? "?model=" + model + "&dataset=" + dataset : ""),
    )
      .then((result) => {
        if (!stopped) setData(result);
      })
      .catch((e) => {
        if (!stopped) setError(e.message);
      });
    return () => {
      stopped = true;
    };
  }, [model, dataset]);
  const cases = Array.isArray(data?.cases) ? data.cases : [];
  return (
    <section className="panel stack">
      <h2>Guarded memory explorer</h2>
      <p>
        New autonomous runs accumulate separate control-validation evidence.
        Final test outcomes are excluded. Transfer stays optional and requires
        compatible, independent positive sources.
      </p>
      {error && (
        <p role="alert" className="notice error">
          {error}
        </p>
      )}
      <div className="form-grid">
        <label className="field">
          Target model
          <select
            value={model}
            onChange={(e) => {
              setModel(e.target.value);
              setDataset("");
            }}
          >
            <option value="">Inspect all owned evidence</option>
            {assets
              .filter((a) => a.kind === "autonomy_model")
              .map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
          </select>
        </label>
        <label className="field">
          Target dataset
          <select
            value={dataset}
            disabled={!model}
            onChange={(e) => setDataset(e.target.value)}
          >
            <option value="">Choose target data</option>
            {assets
              .filter(
                (a) =>
                  a.kind === "autonomy_dataset" &&
                  record(a.metadata).model === model,
              )
              .map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
          </select>
        </label>
      </div>
      {cases.length ? (
        <Grid
          heads={[
            "Action",
            "Task / family",
            "Validation gain",
            "Independent control interval",
          ]}
          rows={cases.map((value) => {
            const row = record(value),
              comparison = record(row.control_comparison);
            return [
              String(row.action),
              String(row.task) + " / " + String(row.family),
              typeof row.validation_gain_fraction === "number"
                ? fmt(row.validation_gain_fraction)
                : "—",
              Array.isArray(comparison.interval)
                ? comparison.interval
                    .map((v) => (typeof v === "number" ? fmt(v) : String(v)))
                    .join(" to ")
                : "Insufficient evidence",
            ];
          })}
        />
      ) : (
        <Empty>
          Run an autonomous improvement to accumulate genuine control-validation
          cases.
        </Empty>
      )}
      {data && (
        <Evidence
          title="Transfer eligibility, exclusions and full provenance"
          value={data}
        />
      )}
    </section>
  );
}
const allowed = [
  ["fine_tune", "Fine-tuning"],
  ["learning_rate", "Learning rate"],
  ["regularize", "Regularization"],
  ["robust", "Robust training"],
  ["balance", "Class balancing"],
  ["calibrate", "Calibration"],
  ["capacity", "Model capacity"],
  ["scheduler", "Learning-rate schedule"],
] as const;

export default function Improve() {
  const [assets, setAssets] = useState<Asset[]>([]),
    [modelId, setModelId] = useState(""),
    [datasetId, setDatasetId] = useState("");
  const [jobs, setJobs] = useState<LocalJob[]>([]),
    [id, setId] = useState(""),
    [job, setJob] = useState<LocalJob>();
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [metric, setMetric] = useState("mae");
  const [config, setConfig] = useState({
    seconds: 20,
    trials: 4,
    epochs: 15,
    max_risk: 0.3,
    max_regression: 0.07,
    seed: 42,
    memory_enabled: false,
  });
  const [actions, setActions] = useState<string[]>(
    allowed.slice(0, 6).map((row) => row[0]),
  );
  const [provider, setProvider] = useState("ollama"),
    [adviserModel, setAdviserModel] = useState(""),
    [apiKey, setApiKey] = useState(""),
    [consent, setConsent] = useState(false),
    [advice, setAdvice] = useState<RecordValue>();
  const models = assets.filter((a) => a.kind === "autonomy_model"),
    model = models.find((a) => a.id === modelId);
  const datasets = assets.filter(
    (a) =>
      a.kind === "autonomy_dataset" && record(a.metadata).model === modelId,
  );
  const active = job?.state === "queued" || job?.state === "running";
  const refresh = useCallback(async () => {
    const [next, history] = await Promise.all([
      request<Asset[]>("/artifacts"),
      request<LocalJob[]>("/autonomy/jobs"),
    ]);
    setAssets(next);
    setJobs(history);
    setId((old) => old || history[0]?.id || "");
  }, []);
  useEffect(() => {
    void refresh().catch((e) => setError(e.message));
  }, [refresh]);
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    let stopped = false,
      timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await request<LocalJob>("/autonomy/jobs/" + id, {
          signal: controller.signal,
        });
        if (stopped) return;
        setJob(next);
        if (["queued", "running"].includes(next.state))
          timer = setTimeout(poll, 900);
        else void refresh();
      } catch (e) {
        if (!stopped) setError((e as Error).message);
      }
    }
    void poll();
    return () => {
      stopped = true;
      controller.abort();
      clearTimeout(timer);
    };
  }, [id, refresh]);
  async function act(work: () => Promise<void>) {
    setError("");
    setBusy(true);
    try {
      await work();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function chooseModel(value: string) {
    setModelId(value);
    setDatasetId("");
    setMetric(
      models.find((m) => m.id === value)?.metadata.task === "classification"
        ? "log_loss"
        : "mae",
    );
  }
  async function example(task: string) {
    await act(async () => {
      const data = await post<{ model: Asset; dataset: Asset }>(
        "/autonomy/examples/" + task,
      );
      await refresh();
      setModelId(data.model.id);
      setDatasetId(data.dataset.id);
      setMetric(task === "classification" ? "log_loss" : "mae");
    });
  }
  async function upload(file: File | undefined, kind: "model" | "dataset") {
    if (!file) return;
    await act(async () => {
      if (file.size > (kind === "model" ? 1_000_000 : 8_000_000))
        throw Error("File exceeds the supported upload limit.");
      const path =
        "/autonomy/imports/" +
        kind +
        "?name=" +
        encodeURIComponent(file.name) +
        (kind === "dataset" ? "&model=" + modelId : "");
      const asset = await request<Asset>(path, {
        method: "POST",
        headers: {
          "Content-Type": kind === "model" ? "application/json" : "text/csv",
        },
        body: file,
      });
      await refresh();
      if (kind === "model") {
        setModelId(asset.id);
        setDatasetId("");
        setMetric(
          asset.metadata.task === "classification" ? "log_loss" : "mae",
        );
      } else setDatasetId(asset.id);
    });
  }
  const result = job?.result,
    diagnosis = record(result?.diagnosis),
    proof = record(result?.proof),
    selection = record(result?.selection);
  return (
    <div className="stack improve-flow">
      <ol className="flow-steps" aria-label="Model improvement workflow">
        {["Upload", "Diagnose", "Improve", "Verify", "Download"].map(
          (label, i) => (
            <li
              key={label}
              aria-current={
                (!job && i === 0) ||
                (active && i === 2) ||
                (job?.state === "completed" && i === 4)
                  ? "step"
                  : undefined
              }
            >
              {label}
            </li>
          ),
        )}
      </ol>
      <p className="muted">
        Upload a supported numeric model and labeled CSV. Every experiment
        starts from a copy; the original remains available.
      </p>
      {error && (
        <p role="alert" className="notice error">
          {error}
        </p>
      )}
      <section className="panel stack">
        <h2>Model and data</h2>
        <div className="form-grid">
          <label className="field">
            Model
            <select
              value={modelId}
              onChange={(e) => chooseModel(e.target.value)}
              disabled={busy || active}
            >
              <option value="">Choose an uploaded model</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Dataset
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              disabled={busy || active || !modelId}
            >
              <option value="">Choose compatible data</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} · {d.metadata.rows} rows
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="form-grid">
          <label className="field">
            Upload model · numeric JSON, up to 1 MB
            <input
              type="file"
              accept=".json,application/json"
              disabled={busy || active}
              onChange={(e) => {
                void upload(e.target.files?.[0], "model");
                e.target.value = "";
              }}
            />
          </label>
          <label className="field">
            Upload data · CSV, up to 8 MB
            <input
              type="file"
              accept=".csv,text/csv"
              disabled={busy || active || !modelId}
              onChange={(e) => {
                void upload(e.target.files?.[0], "dataset");
                e.target.value = "";
              }}
            />
          </label>
        </div>
        <p className="muted">
          Numeric MLP and compatible linear scikit-learn exports. No pickle or
          uploaded Python. CSV columns must match the model features, with
          target and optional group.
        </p>
        {model && (
          <p>
            {model.metadata.task} · {model.metadata.family} ·{" "}
            {model.metadata.features?.join(", ")}
          </p>
        )}
        <div className="actions">
          <button
            className="button secondary"
            disabled={busy || active}
            onClick={() => void example("regression")}
          >
            Load regression example
          </button>
          <button
            className="button secondary"
            disabled={busy || active}
            onClick={() => void example("classification")}
          >
            Load classification example
          </button>
        </div>
      </section>
      <section className="panel stack">
        <h2>Improvement limits</h2>
        <div className="form-grid">
          <label className="field">
            Target metric
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value)}
              disabled={active}
            >
              {(model?.metadata.task === "classification"
                ? ["log_loss", "error_rate"]
                : ["mae", "rmse"]
              ).map((m) => (
                <option key={m}>{m}</option>
              ))}
            </select>
          </label>
          {(
            [
              ["seconds", "Total budget (seconds)", 1, 180, 1],
              ["trials", "Maximum trials", 1, 12, 1],
              ["epochs", "Epochs per trial", 1, 100, 1],
              ["max_risk", "Maximum intervention risk", 0, 1, 0.05],
              ["max_regression", "Allowed group regression", 0, 0.3, 0.01],
              ["seed", "Random seed", 0, 1000000, 1],
            ] as const
          ).map(([key, label, min, max, step]) => (
            <label className="field" key={key}>
              {label}
              <input
                type="number"
                min={min}
                max={max}
                step={step}
                value={config[key]}
                disabled={active}
                onChange={(e) =>
                  setConfig({ ...config, [key]: Number(e.target.value) })
                }
              />
            </label>
          ))}
        </div>
        <fieldset className="intervention-options">
          <legend>Allowed interventions</legend>
          {allowed.map(([key, label]) => (
            <label key={key}>
              <input
                type="checkbox"
                checked={actions.includes(key)}
                disabled={active}
                onChange={(e) =>
                  setActions((old) =>
                    e.target.checked
                      ? [...old, key]
                      : old.filter((a) => a !== key),
                  )
                }
              />
              {label}
            </label>
          ))}
        </fieldset>
        <label className="check-line">
          <input
            type="checkbox"
            checked={config.memory_enabled}
            disabled={active}
            onChange={(e) =>
              setConfig({ ...config, memory_enabled: e.target.checked })
            }
          />
          Use guarded Repair Memory · optional, benefit not established
        </label>
        <details className="benchmark-evidence">
          <summary>Optional AI Research Scientist</summary>
          <div className="stack">
            <p>
              Advisory experiments only. Diagnosis and model promotion remain
              controlled by measurements. No raw model, data, names or file
              paths are sent.
            </p>
            <div className="form-grid">
              <label className="field">
                Advisory provider
                <select
                  value={provider}
                  disabled={active}
                  onChange={(e) => {
                    setProvider(e.target.value);
                    setAdvice(undefined);
                    setApiKey("");
                    setConsent(false);
                  }}
                >
                  <option value="ollama">Local Ollama</option>
                  <option value="gemini">Owner-configured Gemini</option>
                </select>
              </label>
              <label className="field">
                Installed or configured model
                <input
                  value={adviserModel}
                  disabled={active}
                  placeholder="model-name:tag"
                  onChange={(e) => {
                    setAdviserModel(e.target.value);
                    setAdvice(undefined);
                  }}
                />
              </label>
            </div>
            {provider === "gemini" && (
              <>
                <label className="field">
                  Your Gemini API key
                  <input
                    type="password"
                    autoComplete="off"
                    value={apiKey}
                    disabled={active}
                    onChange={(e) => setApiKey(e.target.value)}
                  />
                </label>
                <label className="check-line">
                  <input
                    type="checkbox"
                    checked={consent}
                    disabled={active}
                    onChange={(e) => setConsent(e.target.checked)}
                  />
                  I agree to send whitelisted aggregate task statistics to
                  Google for this request. The key is not stored.
                </label>
              </>
            )}
            <div>
              <button
                className="button secondary"
                disabled={
                  busy ||
                  active ||
                  !adviserModel ||
                  (provider === "gemini" && (!consent || !apiKey))
                }
                onClick={() =>
                  void act(async () => {
                    try {
                      setAdvice(
                        await post<RecordValue>("/scientist/advice", {
                          provider,
                          model: adviserModel,
                          ...(provider === "gemini"
                            ? { api_key: apiKey, consent }
                            : {}),
                          summary: {
                            task: model?.metadata.task,
                            metric,
                            rows: datasets.find((d) => d.id === datasetId)
                              ?.metadata.rows,
                            features: model?.metadata.features?.length,
                            trials: config.trials,
                            seconds: config.seconds,
                          },
                        }),
                      );
                    } finally {
                      setApiKey("");
                    }
                  })
                }
              >
                Request validated advice
              </button>
            </div>
            {advice && (
              <>
                <p role="status">
                  Advisory service: {String(advice.status)}. Experimental
                  usefulness has not been established.
                </p>
                <Evidence
                  title="Validated proposals and rejected output"
                  value={advice}
                />
              </>
            )}
          </div>
        </details>
        <div className="actions">
          <button
            className="button primary"
            disabled={
              busy || active || !modelId || !datasetId || !actions.length
            }
            onClick={() =>
              void act(async () => {
                const proposals = Array.isArray(advice?.proposals)
                  ? advice.proposals.map((p) => String(record(p).action_id))
                  : [];
                const next = await post<LocalJob>("/autonomy/jobs", {
                  ...config,
                  metric,
                  model: modelId,
                  dataset: datasetId,
                  allowed_interventions: actions,
                  advisory_actions: proposals,
                });
                setJob(next);
                setId(next.id);
                await refresh();
              })
            }
          >
            {busy ? "Working…" : "Improve Model"}
            <ArrowRight size={15} />
          </button>
          {active && (
            <button
              className="button secondary"
              disabled={busy}
              onClick={() =>
                void act(async () =>
                  setJob(
                    await post<LocalJob>("/autonomy/jobs/" + id + "/cancel"),
                  ),
                )
              }
            >
              <Square size={14} />
              Cancel experiment
            </button>
          )}
        </div>
        <p className="muted">
          Final test examples are reserved once. A new attempt on owner data
          requires fresh held-out examples; example data is labeled synthetic.
        </p>
      </section>
      <section className="panel stack">
        <div className="panel-title">
          <h2>Evidence and versions</h2>
          {job && <Status good={job.state === "completed"}>{job.state}</Status>}
        </div>
        <label className="field">
          Saved experiment
          <select value={id} onChange={(e) => setId(e.target.value)}>
            <option value="">Choose an experiment</option>
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.id.slice(0, 10)} · {j.state}
              </option>
            ))}
          </select>
        </label>
        {!job && (
          <Empty>
            Start an improvement to see real diagnostics, training events and
            verification here.
          </Empty>
        )}
        {job?.error && (
          <p role="alert" className="notice error">
            {job.error}
          </p>
        )}
        {active && (
          <p role="status">
            The local worker is running. Measurements will appear as each stage
            completes.
          </p>
        )}
        {result && (
          <>
            <h3>
              {proof.accepted
                ? "Verified candidate available"
                : "Improvement not confirmed · original retained"}
            </h3>
            <p>
              {String(diagnosis.overall_state ?? "Domain-specific evaluation")}{" "}
              · {String(proof.reason ?? proof.status ?? "")}
            </p>
            <Grid
              heads={["Original loss", "Candidate loss", "Selected version"]}
              rows={[
                [
                  typeof proof.baseline === "number"
                    ? fmt(proof.baseline)
                    : "—",
                  typeof proof.candidate === "number"
                    ? fmt(proof.candidate)
                    : "—",
                  String(
                    record(result.selected).version ??
                      (proof.accepted ? "candidate" : "original"),
                  ),
                ],
              ]}
            />
            <div className="actions">
              <a
                className="button primary"
                href={
                  BASE + "/autonomy/jobs/" + id + "/download?version=selected"
                }
              >
                <Download size={15} />
                Download selected model
              </a>
              <a
                className="button secondary"
                href={
                  BASE + "/autonomy/jobs/" + id + "/download?version=original"
                }
              >
                Original model
              </a>
              <a
                className="button secondary"
                href={BASE + "/autonomy/jobs/" + id + "/report"}
              >
                Proof report
              </a>
            </div>
            <Evidence
              title="Diagnosis and alternative explanations"
              value={diagnosis}
            />
            <Evidence
              title="Adaptive decisions and memory influence"
              value={selection}
            />
            <Evidence
              title="Independent verification and versions"
              value={{
                proof,
                versions: result.versions,
                manifest: result.manifest,
              }}
            />
          </>
        )}
        {!!job?.events?.length && (
          <Evidence
            title={"Experiment log · " + job.events.length + " recorded events"}
            value={job.events}
          />
        )}
      </section>
    </div>
  );
}
