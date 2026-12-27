"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowDownRight,
  ArrowRight,
  BookOpen,
  Boxes,
  CircleCheck,
  Database,
  FlaskConical,
  Gauge,
  Layers3,
  ListTree,
  Microscope,
  Moon,
  Sun,
  UserRound,
  type LucideIcon,
} from "lucide-react";
import { Brand } from "../brand";
import Benchmark from "./benchmark";
import Scientist from "./scientist";
import ResearchSessions from "./research-sessions";
import Improve, { ReliableMemory } from "./improve";
import CreateAI from "./create-ai";
import PhysicalWorlds from "./physical-worlds";
import {
  fmt,
  isActive,
  methodLabel,
  metrics,
  post,
  request,
  type Config,
  type Dataset,
  type Memory,
  type Model,
  type Run,
  type RunDetail,
  type Task,
} from "../api";
import {
  DatasetCard,
  Diagnostics,
  Empty,
  Grid,
  ImportPanel,
  Lab,
  ModelCard,
  ProofReport,
  RenameArtifact,
  Status,
  Training,
  Worlds,
  defaults,
} from "./panels";

const navigation = [
  ["overview", "Overview", Gauge],
  ["creation", "Create AI", FlaskConical],
  ["improve", "Improve Model", Microscope],
  ["knowledge", "Knowledge", BookOpen],
  ["architecture", "Architecture", Boxes],
  ["evolution", "Evolution", Activity],
  ["verification", "Verification", CircleCheck],
  ["physical-worlds", "Physical Worlds", Layers3],
  ["models", "Models", Boxes],
  ["datasets", "Datasets", Database],
  ["diagnostics", "Diagnostics", Microscope],
  ["lab", "Experiment Lab", FlaskConical],
  ["benchmark", "Research Benchmark", FlaskConical],
  ["research-sessions", "Research Sessions", FlaskConical],
  ["scientist", "AI Repair Scientist", Microscope],
  ["training", "Live Training", Activity],
  ["memory", "Repair Memory", ListTree],
  ["proof", "Proof Reports", CircleCheck],
  ["worlds", "Worlds", Layers3],
  ["documentation", "Documentation", BookOpen],
] as const satisfies readonly [string, string, LucideIcon][];
type Section = (typeof navigation)[number][0];
const subtitles: Record<Section, string> = {
  creation:
    "Describe a supported task, validate the plan, train locally and export a usable model.",
  improve:
    "Upload a model, run bounded repairs and download the independently verified version.",
  knowledge:
    "Find open materials with source provenance, license review and bounded acquisition.",
  architecture:
    "Inspect the executable architecture choices, data requirements and resource limits.",
  evolution:
    "Follow saved plans, real training measurements and candidate decisions.",
  verification:
    "Inspect independent evidence before selecting a model for export.",
  "physical-worlds":
    "Generate MuJoCo environments, train a local policy and inspect actual simulation states.",
  overview: "Manage models, experiments and evidence in one local workspace.",
  models: "Inspect a model and the interventions its format supports.",
  datasets: "Validate a dataset and inspect its training partition.",
  diagnostics: "Inspect validation errors and the hypotheses they suggest.",
  lab: "Set the metric and resource limits before opening any held-out data.",
  benchmark:
    "Compare improvement methods under a frozen protocol and equal resource ceilings.",
  "research-sessions":
    "Create auditable assisted sessions and inspect persisted evidence gaps.",
  scientist:
    "Investigate failure hypotheses, compare controlled repairs and inspect independent evidence.",
  training: "Watch measurements from the worker as it trains each candidate.",
  memory: "Review measured outcomes that inform future experiments.",
  proof: "Compare the baseline and selected candidate on held-out data.",
  worlds:
    "Verify tool use and constraint checking across deterministic environments.",
  documentation:
    "Read the model format, evaluation rules and adapter integration guide.",
};
type Library = {
  artifacts: (Model | Dataset)[];
  runs: Run[];
  memory: Memory[];
};
const blank: Library = { artifacts: [], runs: [], memory: [] };

const primarySections = [
  { label: "Overview", target: "overview", sections: ["overview"] },
  {
    label: "Workspace",
    target: "creation",
    sections: [
      "creation",
      "improve",
      "knowledge",
      "architecture",
      "models",
      "datasets",
    ],
  },
  {
    label: "Research",
    target: "lab",
    sections: [
      "lab",
      "benchmark",
      "scientist",
      "training",
      "diagnostics",
      "evolution",
    ],
  },
  {
    label: "Evidence",
    target: "proof",
    sections: ["verification", "proof", "memory"],
  },
  {
    label: "Agents",
    target: "worlds",
    sections: ["physical-worlds", "worlds"],
  },
] as const;

export default function Studio() {
  const [section, setSection] = useState<Section>("overview");
  const [theme, setTheme] = useState<"dark" | "light">("light");
  const [library, setLibrary] = useState<Library>(blank);
  const [ready, setReady] = useState(false);
  const [modelId, setModelId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [runId, setRunId] = useState("");
  const [details, setDetails] = useState<RunDetail>();
  const [error, setError] = useState("");
  useEffect(() => {
    const link = document.querySelector<HTMLAnchorElement>(
      '.secondary-tabs a[aria-current="page"]',
    );
    const rail = link?.parentElement;
    if (link && rail) {
      const box = link.getBoundingClientRect(),
        parent = rail.getBoundingClientRect();
      if (box.right > parent.right)
        rail.scrollLeft += box.right - parent.right + 12;
      if (box.left < parent.left)
        rail.scrollLeft -= parent.left - box.left + 12;
    }
  }, [section]);
  const [busy, setBusy] = useState(false);
  const models = library.artifacts.filter((item) => item.kind === "model");
  const datasets = library.artifacts.filter((item) => item.kind === "dataset");
  const model = models.find((item) => item.id === modelId) ?? models[0];
  const compatible = datasets.filter(
    (item) =>
      item.metadata.task === model?.metadata.task &&
      item.metadata.schema.join() === model.metadata.features.join(),
  );
  const dataset =
    compatible.find((item) => item.id === datasetId) ?? compatible[0];
  const run = details?.id === runId ? details : undefined;
  const title =
    navigation.find((item) => item[0] === section)?.[1] ?? "Overview";

  const refresh = useCallback(async () => {
    const [artifacts, runs, memory] = await Promise.all([
      request<Library["artifacts"]>("/artifacts"),
      request<Run[]>("/runs"),
      request<Memory[]>("/memory"),
    ]);
    setLibrary({ artifacts, runs, memory });
    setReady(true);
    setRunId((old) => old || runs[0]?.id || "");
  }, []);

  useEffect(() => {
    const fromHash = () => {
      const slug = location.hash.slice(1);
      if (navigation.some((section) => section[0] === slug))
        setSection(slug as Section);
      else setSection("overview");
    };
    const saved = localStorage.getItem("taskmint-theme");
    if (saved === "light" || saved === "dark") setTheme(saved);
    const fromLink = new URLSearchParams(location.search);
    const initialRun = fromLink.get("run");
    if (initialRun && /^[a-f0-9]{32}$/.test(initialRun)) setRunId(initialRun);
    fromHash();
    window.addEventListener("hashchange", fromHash);
    void refresh().catch((error) => setError(error.message));
    return () => window.removeEventListener("hashchange", fromHash);
  }, [refresh]);

  useEffect(() => {
    if (!runId) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    async function poll() {
      try {
        const result = await request<RunDetail>("/runs/" + runId, {
          signal: controller.signal,
        });
        if (stopped) return;
        setDetails(result);
        if (isActive(result)) timer = setTimeout(poll, 600);
        else
          void refresh().catch((error) => {
            if (!stopped) setError(error.message);
          });
      } catch (error) {
        if (!stopped) setError((error as Error).message);
      }
    }
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [runId, refresh]);

  function navigate(next: Section) {
    location.hash = next;
    setSection(next);
    requestAnimationFrame(() =>
      document.getElementById("studio-title")?.focus({ preventScroll: true }),
    );
    window.scrollTo({ top: 0 });
  }

  async function action(fn: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await fn();
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function start(config: Config) {
    if (!model || !dataset) return;
    return action(async () => {
      const next = await post<RunDetail>("/runs", {
        model: model.id,
        dataset: dataset.id,
        ...config,
      });
      setRunId(next.id);
      setDetails(next);
      navigate("training");
      await refresh();
    });
  }
  function sample(task: Task) {
    return action(async () => {
      const pair = await post<{ model: Model; dataset: Dataset }>(
        "/samples/" + task,
      );
      const next = await post<RunDetail>("/runs", {
        model: pair.model.id,
        dataset: pair.dataset.id,
        metric: metrics[task][0],
        ...defaults,
      });
      setModelId(pair.model.id);
      setDatasetId(pair.dataset.id);
      setRunId(next.id);
      setDetails(next);
      navigate("training");
      await refresh();
    });
  }
  function saved(item: Model | Dataset) {
    if (item.kind === "model") setModelId(item.id);
    else setDatasetId(item.id);
    void refresh().catch((error) => setError(error.message));
  }
  const modelSelect = (
    <label className="field select-wide">
      Model
      <select
        value={model?.id || ""}
        onChange={(event) => setModelId(event.target.value)}
      >
        {!models.length && <option value="">No models registered</option>}
        {models.map((item) => (
          <option key={item.id} value={item.id}>
            {item.name}
          </option>
        ))}
      </select>
    </label>
  );
  const datasetSelect = (
    <label className="field select-wide">
      Dataset
      <select
        value={dataset?.id || ""}
        onChange={(event) => setDatasetId(event.target.value)}
      >
        {!compatible.length && <option value="">No compatible datasets</option>}
        {compatible.map((item) => (
          <option key={item.id} value={item.id}>
            {item.name}
          </option>
        ))}
      </select>
    </label>
  );
  const runSelect = (
    <label className="field select-wide">
      Run
      <select value={runId} onChange={(event) => setRunId(event.target.value)}>
        {!library.runs.length && <option value="">No runs</option>}
        {run && !library.runs.some((item) => item.id === run.id) && (
          <option value={run.id}>
            {run.id.slice(0, 10)} · {run.state}
          </option>
        )}
        {library.runs.map((item) => (
          <option key={item.id} value={item.id}>
            {item.id.slice(0, 10)} · {item.state}
          </option>
        ))}
      </select>
    </label>
  );
  const diagnosticEvent = run?.events.find(
    (event) => event.type === "diagnostics",
  );
  const activePrimary =
    primarySections.find((group) =>
      (group.sections as readonly string[]).includes(section),
    ) ?? primarySections[0];
  const secondary = navigation.filter(([key]) =>
    (activePrimary.sections as readonly string[]).includes(key),
  );
  const recent = library.runs.slice(0, 8);
  const showRuns =
    section === "diagnostics" || section === "training" || section === "proof";

  return (
    <div className="studio" data-theme={theme}>
      <header className="studio-top">
        <div>
          <Brand />
          <span className="studio-divider" />
          <span>Studio</span>
        </div>
        <div>
          <a className="studio-doc-link" href="/guide/">
            Documentation
          </a>
          <Status good={ready}>{ready ? "Local engine" : "Connecting"}</Status>
          <a
            className="icon-button"
            href="/account/"
            aria-label="Account settings"
          >
            <UserRound size={17} />
          </a>
          <button
            aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}
            className="icon-button"
            onClick={() => {
              const next = theme === "dark" ? "light" : "dark";
              setTheme(next);
              localStorage.setItem("taskmint-theme", next);
            }}
          >
            {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
          </button>
        </div>
      </header>
      <div className="studio-shell">
        <div className="workspace-navigation">
          <nav aria-label="Studio sections" className="primary-tabs">
            {primarySections.map((group) => (
              <a
                key={group.label}
                href={"#" + group.target}
                aria-current={group === activePrimary ? "page" : undefined}
                onClick={(event) => {
                  event.preventDefault();
                  navigate(group.target);
                }}
              >
                {group.label}
              </a>
            ))}
          </nav>
          {secondary.length > 1 && (
            <nav
              className="secondary-tabs"
              aria-label={activePrimary.label + " views"}
            >
              {secondary.map(([key, label]) => (
                <a
                  key={key}
                  href={"#" + key}
                  aria-current={section === key ? "page" : undefined}
                  onClick={(event) => {
                    event.preventDefault();
                    navigate(key);
                  }}
                >
                  {label}
                </a>
              ))}
            </nav>
          )}
        </div>
        <main id="main" className="studio-main">
          <div className="studio-head">
            <div>
              <h1 tabIndex={-1} id="studio-title">
                {title}
              </h1>
              <p>{subtitles[section]}</p>
            </div>
            {section === "overview" && (
              <button
                className="button secondary"
                onClick={() => navigate("lab")}
              >
                Configure experiment <ArrowRight size={15} />
              </button>
            )}
          </div>
          {!ready && !error && (
            <p role="status">Connecting to the local engine…</p>
          )}
          {error && (
            <div role="alert" className="notice error">
              {error}{" "}
              <button
                className="button ghost"
                onClick={() => action(refresh)}
                disabled={busy}
              >
                Refresh
              </button>
            </div>
          )}
          {section === "overview" && (
            <div className="stack">
              <section className="panel stack">
                <h2>From a task to a working model.</h2>
                <p>
                  Describe a supported AI task or improve a model you already
                  have. Training runs locally, with recorded limits and
                  independent verification.
                </p>
                <div className="actions">
                  <button
                    className="button primary"
                    onClick={() => navigate("creation")}
                  >
                    Create AI <ArrowRight size={15} />
                  </button>
                  <button
                    className="button secondary"
                    onClick={() => navigate("improve")}
                  >
                    Improve a model
                  </button>
                  <button
                    className="button secondary"
                    onClick={() => navigate("physical-worlds")}
                  >
                    Open physical worlds
                  </button>
                </div>
              </section>
              <section className="sample-panel">
                <div className="sample-copy">
                  <h2>Run your first repair.</h2>
                  <p>
                    Start with generated tabular data and a baseline neural
                    network. The local engine trains candidates and publishes
                    the held-out comparison.
                  </p>
                  <div className="actions">
                    <button
                      className="button primary"
                      disabled={busy || !ready}
                      onClick={() => sample("regression")}
                    >
                      Run regression demo <ArrowRight size={15} />
                    </button>
                    <button
                      className="button secondary"
                      disabled={busy || !ready}
                      onClick={() => sample("classification")}
                    >
                      Try classification
                    </button>
                  </div>
                </div>
                <div className="sample-visual" aria-hidden="true">
                  <div />
                  <div />
                  <div />
                  <FlaskConical size={92} strokeWidth={0.8} />
                </div>
              </section>
              <div className="stats-grid">
                {(
                  [
                    ["Registered models", models.length, Boxes],
                    ["Datasets", datasets.length, Database],
                    [
                      "Active runs",
                      library.runs.filter(isActive).length,
                      Activity,
                    ],
                    [
                      "Verified runs",
                      new Set(
                        library.memory
                          .filter((row) => row.result === "verified")
                          .map((row) => row.run),
                      ).size,
                      CircleCheck,
                    ],
                  ] as const
                ).map(([label, value, Icon]) => (
                  <div className="stat" key={label}>
                    <span>
                      <Icon size={15} />
                      {label}
                    </span>
                    <strong>{fmt(value)}</strong>
                  </div>
                ))}
              </div>
              <section className="panel stack">
                <div className="panel-title">
                  <h2>Recent experiments</h2>
                  <Activity size={16} />
                </div>
                {recent.length ? (
                  <Grid
                    heads={["Run", "Status", "Metric", "Open"]}
                    rows={recent.map((item) => [
                      <span className="mono" key="id">
                        {item.id.slice(0, 10)}
                      </span>,
                      <Status key="status" good={item.state === "completed"}>
                        {item.state}
                      </Status>,
                      item.config.metric,
                      <button
                        key="open"
                        className="button ghost"
                        aria-label={"Open run " + item.id.slice(0, 10)}
                        onClick={() => {
                          setRunId(item.id);
                          navigate(
                            item.state === "completed" ? "proof" : "training",
                          );
                        }}
                      >
                        View <ArrowDownRight size={15} />
                      </button>,
                    ])}
                  />
                ) : (
                  <Empty>
                    Your runs will appear here after you start an experiment.
                  </Empty>
                )}
              </section>
            </div>
          )}
          {section === "models" && (
            <div className="stack">
              {modelSelect}
              <ModelCard model={model} />
              {model && (
                <RenameArtifact key={model.id} item={model} saved={saved} />
              )}
              <ImportPanel kind="model" saved={saved} />
            </div>
          )}
          {section === "datasets" && (
            <div className="stack">
              <div className="form-grid">
                {modelSelect}
                {datasetSelect}
              </div>
              <DatasetCard dataset={dataset} />
              {dataset && (
                <RenameArtifact key={dataset.id} item={dataset} saved={saved} />
              )}
              <ImportPanel kind="dataset" model={model} saved={saved} />
            </div>
          )}
          {section === "lab" && (
            <div className="stack">
              <div className="form-grid">
                {modelSelect}
                {datasetSelect}
              </div>
              <Lab model={model} dataset={dataset} start={start} busy={busy} />
            </div>
          )}
          {showRuns && (
            <div className="stack">
              {runSelect}
              {section === "diagnostics" && (
                <Diagnostics
                  detail={
                    run?.report?.diagnostics ?? diagnosticEvent?.diagnostics
                  }
                  plan={run?.report?.plan ?? diagnosticEvent?.plan ?? []}
                />
              )}
              {section === "training" && (
                <>
                  <Training
                    run={run}
                    busy={busy}
                    cancel={() =>
                      action(async () => {
                        const cancelled = await post<RunDetail>(
                          "/runs/" + runId + "/cancel",
                        );
                        setDetails(cancelled);
                        await refresh();
                      })
                    }
                  />
                  {run?.report && (
                    <div>
                      <button
                        className="button primary"
                        onClick={() => navigate("proof")}
                      >
                        Read proof report <ArrowRight size={15} />
                      </button>
                    </div>
                  )}
                </>
              )}
              {section === "proof" && <ProofReport run={run} />}
            </div>
          )}
          {section === "memory" && (
            <div className="stack">
              <ReliableMemory />
              <section className="panel stack">
                <h2>Recorded interventions</h2>
                {library.memory.length ? (
                  <Grid
                    heads={[
                      "Intervention",
                      "Task / pattern",
                      "Validation gain",
                      "Test gain",
                      "Result",
                      "Time (s)",
                    ]}
                    rows={library.memory.map((row) => [
                      <button
                        className="plain-link"
                        key={row.run + row.method}
                        onClick={() => {
                          setRunId(row.run);
                          navigate("proof");
                        }}
                      >
                        {methodLabel(row.method)}
                      </button>,
                      row.task + " / " + row.pattern.replaceAll("_", " "),
                      fmt(row.validation_gain),
                      row.test_gain === null ? "—" : fmt(row.test_gain),
                      row.result + (row.synthetic ? " · synthetic" : ""),
                      fmt(row.seconds),
                    ])}
                  />
                ) : (
                  <Empty>
                    Completed experiments will populate Repair Memory.
                  </Empty>
                )}
              </section>
            </div>
          )}
          {section === "worlds" && (
            <>
              <div className="actions">
                <button
                  className="button primary"
                  onClick={() => navigate("physical-worlds")}
                >
                  Open live physical worlds <ArrowRight size={15} />
                </button>
              </div>
              <Worlds />
            </>
          )}
          {section === "improve" && <Improve />}
          {(section === "creation" ||
            section === "knowledge" ||
            section === "architecture" ||
            section === "evolution" ||
            section === "verification") && <CreateAI view={section} />}
          {section === "physical-worlds" && <PhysicalWorlds />}
          {section === "benchmark" && <Benchmark />}
          {section === "research-sessions" && <ResearchSessions />}
          {section === "scientist" && <Scientist />}
          {section === "documentation" && (
            <section className="panel stack">
              <h2>Connect a model</h2>
              <p>
                Explore the weight schema, CSV contract, experiment lifecycle
                and held-out acceptance criteria.
              </p>
              <div className="actions">
                <a className="button primary" href="/guide/">
                  Read integration guide <ArrowRight size={15} />
                </a>
                <a className="button secondary" href="/api/v1/schema">
                  OpenAPI JSON
                </a>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
