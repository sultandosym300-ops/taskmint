"use client";

import { useEffect, useState } from "react";
import { ArrowRight, Download, Square } from "lucide-react";
import { BASE, fmt, post, request } from "../api";
import { Empty, Grid, Status } from "./panels";
import { Evidence, record, type LocalJob, type RecordValue } from "./improve";

type View =
  "creation" | "knowledge" | "architecture" | "evolution" | "verification";
export default function CreateAI({ view }: { view: View }) {
  const [prompt, setPrompt] = useState(
    "Создай ИИ, классифицирующий вино по химическому составу",
  );
  const [seconds, setSeconds] = useState(20),
    [plan, setPlan] = useState<RecordValue>();
  const [csv, setCsv] = useState(""),
    [target, setTarget] = useState("target"),
    [rights, setRights] = useState(false);
  const [jobs, setJobs] = useState<LocalJob[]>([]),
    [job, setJob] = useState<LocalJob>(),
    [id, setId] = useState("");
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const [source, setSource] = useState("commons"),
    [query, setQuery] = useState("wine chemistry"),
    [sources, setSources] = useState<RecordValue>();
  const [useLocalPlanner, setUseLocalPlanner] = useState(false),
    [localStatus, setLocalStatus] = useState<RecordValue>();
  const [resources, setResources] = useState<RecordValue>();
  const active = job?.state === "running" || job?.state === "queued";
  const body = {
    request: prompt,
    seconds,
    seed: 17,
    use_local_planner: useLocalPlanner,
    ...(csv
      ? { dataset: "csv", csv_text: csv, target, rights_confirmed: rights }
      : {}),
  };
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
  useEffect(() => {
    void request<RecordValue>("/platform10/local-planner")
      .then(setLocalStatus)
      .catch(() => setLocalStatus({ status: "unavailable" }));
    void request<RecordValue>("/resources")
      .then(setResources)
      .catch(() => {});
    let stopped = false;
    void request<LocalJob[]>("/platform10/jobs")
      .then((rows) => {
        if (!stopped) {
          setJobs(rows);
          setId(rows[0]?.id ?? "");
        }
      })
      .catch((e) => {
        if (!stopped) setError(e.message);
      });
    return () => {
      stopped = true;
    };
  }, []);
  useEffect(() => {
    if (!id) return;
    let stopped = false,
      timer: ReturnType<typeof setTimeout>;
    const abort = new AbortController();
    async function poll() {
      try {
        const next = await request<LocalJob>("/platform10/jobs/" + id, {
          signal: abort.signal,
        });
        if (stopped) return;
        setJob(next);
        setJobs((old) => [next, ...old.filter((j) => j.id !== next.id)]);
        if (["queued", "running"].includes(next.state))
          timer = setTimeout(poll, 900);
      } catch (e) {
        if (!stopped) setError((e as Error).message);
      }
    }
    void poll();
    return () => {
      stopped = true;
      abort.abort();
      clearTimeout(timer);
    };
  }, [id]);
  const result = job?.result,
    proof = record(result?.proof),
    currentPlan = plan ?? record(result?.plan);
  return (
    <div className="stack create-ai">
      {error && (
        <p role="alert" className="notice error">
          {error}
        </p>
      )}
      {view === "creation" && (
        <section className="panel stack">
          <h2>What should your AI do?</h2>
          <p>
            Describe a supported task. TaskMint validates a local training plan
            before using data or starting work.
          </p>
          <label className="field">
            Try a supported scenario
            <select
              defaultValue="wine"
              disabled={active}
              onChange={(e) => {
                setPrompt(
                  (
                    {
                      wine: "Создай ИИ, классифицирующий вино по химическому составу",
                      digits: "Create an AI to classify handwritten digits",
                      sms: "Create an AI to classify SMS spam",
                      audio: "Create an AI to classify spoken digits",
                      forecast: "Forecast monthly NOAA CO2 time series",
                      world:
                        "Create a virtual warehouse mobile robot simulation",
                    } as Record<string, string>
                  )[e.target.value],
                );
                setPlan(undefined);
                setCsv("");
              }}
            >
              {[
                ["wine", "Tabular · wine chemistry"],
                ["digits", "Vision · handwritten digits"],
                ["sms", "Language · SMS spam"],
                ["audio", "Audio · two spoken digits"],
                ["forecast", "Time series · NOAA CO2"],
                ["world", "World · simulated warehouse"],
              ].map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Task description
            <textarea
              rows={4}
              maxLength={2000}
              value={prompt}
              disabled={active}
              onChange={(e) => {
                setPrompt(e.target.value);
                setPlan(undefined);
              }}
            />
          </label>
          <details className="benchmark-evidence">
            <summary>Optional local language planner</summary>
            <div className="stack">
              <p>
                For supported requests that the deterministic planner cannot
                match. A small local model can suggest a validated adapter; it
                cannot run code or override data and task checks. Its usefulness
                is experimental.
              </p>
              <p>
                Model status: {String(localStatus?.status ?? "checking")}. No
                prompt is sent to the model host.
              </p>
              <label className="check-line">
                <input
                  type="checkbox"
                  checked={useLocalPlanner}
                  disabled={active || localStatus?.status !== "ready"}
                  onChange={(e) => {
                    setUseLocalPlanner(e.target.checked);
                    setPlan(undefined);
                  }}
                />
                Enable the optional offline planner
              </label>
              {localStatus?.status !== "ready" && (
                <div>
                  <button
                    className="button secondary"
                    disabled={busy || active}
                    onClick={() =>
                      void act(async () =>
                        setLocalStatus(
                          await post<RecordValue>(
                            "/platform10/local-planner/prepare",
                          ),
                        ),
                      )
                    }
                  >
                    Download optional local model · about 270 MB
                  </button>
                </div>
              )}
            </div>
          </details>
          {resources && (
            <p className="muted">
              Local engine · {String(resources.logical_cpus ?? "—")} logical CPU
              cores ·{" "}
              {typeof resources.ram_available_bytes === "number"
                ? (resources.ram_available_bytes / 1024 ** 3).toFixed(1)
                : "—"}{" "}
              GB RAM available at inspection. This release runs training on CPU.
            </p>
          )}
          <label className="field">
            Resource preset
            <select
              value={[6, 20, 90].includes(seconds) ? String(seconds) : "custom"}
              disabled={active}
              onChange={(e) => {
                if (e.target.value !== "custom")
                  setSeconds(Number(e.target.value));
              }}
            >
              <option value="6">Economy · 6-second ceiling</option>
              <option value="20">Balanced · 20-second ceiling</option>
              <option value="90">Performance · 90-second ceiling</option>
              <option value="custom">Custom budget</option>
            </select>
          </label>
          <div className="form-grid">
            <label className="field">
              Local CPU budget (seconds)
              <input
                type="number"
                min={1}
                max={180}
                value={seconds}
                disabled={active}
                onChange={(e) => setSeconds(Number(e.target.value))}
              />
            </label>
            <label className="field">
              Data source
              <select
                value={csv ? "owner" : "packaged"}
                disabled={active}
                onChange={(e) => {
                  if (e.target.value === "packaged") setCsv("");
                  else setCsv("feature,target\n");
                }}
              >
                <option value="packaged">Verified built-in dataset</option>
                <option value="owner">My numeric CSV</option>
              </select>
            </label>
          </div>
          {csv && (
            <>
              <div className="form-grid">
                <label className="field">
                  CSV file · up to 4 MB
                  <input
                    type="file"
                    accept=".csv,text/csv"
                    disabled={active}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file)
                        void act(async () => {
                          if (file.size > 4_000_000)
                            throw Error("CSV exceeds 4 MB.");
                          setCsv(await file.text());
                          setPlan(undefined);
                        });
                    }}
                  />
                </label>
                <label className="field">
                  Target column
                  <input
                    value={target}
                    disabled={active}
                    onChange={(e) => setTarget(e.target.value)}
                  />
                </label>
              </div>
              <label className="check-line">
                <input
                  type="checkbox"
                  checked={rights}
                  onChange={(e) => setRights(e.target.checked)}
                  disabled={active}
                />
                I have permission to use these labeled data for training.
              </label>
            </>
          )}
          <div className="actions">
            <button
              className="button secondary"
              disabled={busy || active || prompt.trim().length < 3}
              onClick={() =>
                void act(async () =>
                  setPlan(await post<RecordValue>("/platform10/plan", body)),
                )
              }
            >
              Build training plan
            </button>
            <button
              className="button primary"
              disabled={
                busy || active || !currentPlan.executable || (!!csv && !rights)
              }
              onClick={() =>
                void act(async () => {
                  const next = await post<LocalJob>("/platform10/jobs", body);
                  setJob(next);
                  setId(next.id);
                })
              }
            >
              {busy ? "Working…" : "Create and train AI"}
              <ArrowRight size={15} />
            </button>
          </div>
          <p className="muted">
            Available local scenarios include numeric tabular tasks, next-value
            forecasting, labeled WAV features, Digits CNN and SMS Transformer
            adaptation. Each plan states its data requirements. General requests
            can be unsupported.
          </p>
        </section>
      )}
      {(view === "creation" || view === "architecture") &&
        Object.keys(currentPlan).length > 0 && (
          <section className="panel stack">
            <h2>
              {view === "architecture"
                ? "Architecture and constraints"
                : "Your executable plan"}
            </h2>
            <Status good={currentPlan.status === "ready"}>
              {String(currentPlan.status ?? "saved")}
            </Status>
            {Boolean(currentPlan.reason) && <p>{String(currentPlan.reason)}</p>}
            <Grid
              heads={["Engine", "Task", "Metric", "Budget"]}
              rows={[
                [
                  String(currentPlan.engine ?? "—"),
                  String(currentPlan.task ?? "—"),
                  String(currentPlan.metric ?? "—"),
                  String(currentPlan.seconds ?? seconds) + " s",
                ],
              ]}
            />
            <Evidence
              title="Data requirements, architecture choices and stop criteria"
              value={currentPlan}
            />
          </section>
        )}
      {view === "architecture" && !Object.keys(currentPlan).length && (
        <Empty>
          Build a plan in Create AI or open a saved experiment to inspect its
          architecture.
        </Empty>
      )}
      {view === "knowledge" && (
        <section className="panel stack">
          <h2>Find open training material</h2>
          <p>
            Search published sources with provenance and license checks. A
            search result is only training material after the selected adapter
            validates its format and labels.
          </p>
          <div className="form-grid">
            <label className="field">
              Source
              <select
                value={source}
                onChange={(e) => setSource(e.target.value)}
              >
                {[
                  "commons",
                  "openverse",
                  "huggingface",
                  "openstax",
                  "gutenberg",
                  "arxiv",
                ].map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
            <label className="field">
              Search query
              <input
                value={query}
                maxLength={160}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
          </div>
          <div>
            <button
              className="button primary"
              disabled={busy || !query.trim()}
              onClick={() =>
                void act(async () =>
                  setSources(
                    await post<RecordValue>("/platform10/knowledge/search", {
                      source,
                      query,
                      limit: 3,
                    }),
                  ),
                )
              }
            >
              Search open sources
            </button>
          </div>
          {sources && (
            <>
              <p role="status">
                {String(sources.status ?? "Search completed")}
              </p>
              {Array.isArray(sources.items) && (
                <Grid
                  heads={[
                    "Material",
                    "License",
                    "Training eligibility",
                    "Acquire",
                  ]}
                  rows={sources.items.map((item) => {
                    const row = record(item);
                    const url = String(row.url ?? "");
                    return [
                      /^https?:\/\//.test(url) ? (
                        <a
                          key={url}
                          href={url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {String(row.title ?? url)}
                        </a>
                      ) : (
                        String(row.title ?? "Material")
                      ),
                      String(
                        row.license ?? row.license_status ?? "Requires review",
                      ),
                      row.training_eligible
                        ? "Format and license still require adapter validation"
                        : "Review required",
                      row.training_eligible &&
                      String(row.download_url ?? "").startsWith(
                        "https://upload.wikimedia.org/",
                      ) ? (
                        <button
                          className="button secondary"
                          key="acquire"
                          disabled={busy}
                          onClick={() =>
                            void act(async () => {
                              const acquisition = await post<RecordValue>(
                                "/platform10/knowledge/acquire",
                                { id: row.id },
                              );
                              setSources((old) => ({ ...old, acquisition }));
                            })
                          }
                        >
                          Cache licensed material
                        </button>
                      ) : (
                        "Metadata only"
                      ),
                    ];
                  })}
                />
              )}
              <Evidence
                title="Source provenance and response"
                value={sources}
              />
            </>
          )}
        </section>
      )}
      <section className="panel stack">
        <div className="panel-title">
          <h2>
            {view === "verification"
              ? "Independent verification"
              : view === "evolution"
                ? "Experiment history"
                : "Local training and export"}
          </h2>
          {job && <Status good={job.state === "completed"}>{job.state}</Status>}
        </div>
        <label className="field">
          Saved AI experiment
          <select
            value={id}
            onChange={(e) => {
              setId(e.target.value);
              setPlan(undefined);
            }}
          >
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
            Your plans, real training measurements and model bundles will appear
            here.
          </Empty>
        )}
        {job?.error && (
          <p role="alert" className="notice error">
            {job.error}
          </p>
        )}
        {active && (
          <>
            <p role="status">
              Running on this computer. The worker records real stages and
              measurements.
            </p>
            <div>
              <button
                className="button secondary"
                disabled={busy}
                onClick={() =>
                  void act(async () =>
                    setJob(
                      await post<LocalJob>(
                        "/platform10/jobs/" + id + "/cancel",
                      ),
                    ),
                  )
                }
              >
                <Square size={14} />
                Stop experiment
              </button>
            </div>
          </>
        )}
        {(job?.state === "cancelled" || job?.state === "failed") && (
          <div>
            <button
              className="button secondary"
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  const next = await post<LocalJob>(
                    "/platform10/jobs/" + id + "/resume",
                  );
                  setId(next.id);
                  setJob(next);
                })
              }
            >
              Resume saved experiment
            </button>
            <p className="muted">
              Resume behavior and checkpoint availability are recorded in the
              next job.
            </p>
          </div>
        )}
        {result && (
          <>
            <h3>
              {proof.accepted
                ? "Candidate passed the held-out gate"
                : "Baseline retained by the verification gate"}
            </h3>
            <p>
              {String(
                proof.reason ??
                  proof.statement ??
                  "The exported bundle includes the measured comparison and its limits.",
              )}
            </p>
            {Object.keys(record(result.metrics)).length > 0 && (
              <Grid
                heads={["Metric", "Baseline", "Candidate"]}
                rows={Object.entries(record(record(result.metrics).candidate))
                  .filter(([, value]) => typeof value === "number")
                  .map(([key, value]) => [
                    key,
                    typeof record(record(result.metrics).baseline)[key] ===
                    "number"
                      ? fmt(
                          record(record(result.metrics).baseline)[
                            key
                          ] as number,
                        )
                      : "—",
                    fmt(value as number),
                  ])}
              />
            )}
            <div className="actions">
              <a
                className="button primary"
                href={BASE + "/platform10/jobs/" + id + "/export"}
              >
                <Download size={15} />
                Download AI bundle
              </a>
              <a
                className="button secondary"
                href={
                  BASE + "/platform10/jobs/" + id + "/export?version=original"
                }
              >
                Original baseline bundle
              </a>
              {!proof.accepted && (
                <a
                  className="button secondary"
                  href={
                    BASE +
                    "/platform10/jobs/" +
                    id +
                    "/export?version=candidate"
                  }
                >
                  Trained candidate · improvement unconfirmed
                </a>
              )}
            </div>
            <p className="muted">
              Includes numeric weights, inference code, model card, dataset
              provenance and measured results. Runs independently of TaskMint.
            </p>
            <Evidence
              title="Training results and architecture comparison"
              value={result.training ?? result.trials ?? result}
            />
            <Evidence title="Independent proof" value={proof} />
          </>
        )}
        {!!job?.events?.length && (
          <Evidence
            title={"Live event history · " + job.events.length + " events"}
            value={job.events}
          />
        )}
      </section>
    </div>
  );
}
