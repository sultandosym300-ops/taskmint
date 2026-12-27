"use client";

import { useEffect, useRef, useState } from "react";
import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Download, Pause, Play, RotateCcw } from "lucide-react";
import { BASE, fmt, post, request } from "../api";
import { Empty, Grid, Status } from "./panels";
import { Evidence, record, type RecordValue } from "./improve";

type Vec3 = [number, number, number];
type Obstacle = { position: Vec3; size: Vec3 };
type WorldState = {
  position: Vec3;
  goal: Vec3;
  obstacles: Obstacle[];
  terrain: Obstacle[];
  size: number;
  agent_radius: number;
  step: number;
  reward: number;
  collisions: number;
  energy: number;
  terminated: boolean;
  truncated: boolean;
  engine: string;
  action: number[];
};
type Spec = {
  family: string;
  seed: number;
  size: number;
  obstacles: number;
  friction: number;
  mass: number;
  sensor_noise: number;
  terrain_height: number;
  horizon: number;
  goal_radius: number;
  difficulty: number;
};
type Session = { id: string; spec: Spec; state: WorldState };
type TrainingJob = {
  id: string;
  state: string;
  config: RecordValue;
  progress?: RecordValue;
  result?: RecordValue;
  error?: string;
};
const initial: Spec = {
  family: "warehouse",
  seed: 42,
  size: 10,
  obstacles: 5,
  friction: 0.35,
  mass: 1,
  sensor_noise: 0,
  terrain_height: 0.06,
  horizon: 160,
  goal_radius: 0.65,
  difficulty: 1,
};

function Scene({ session }: { session: Session }) {
  const host = useRef<HTMLDivElement>(null),
    latest = useRef(session.state);
  useEffect(() => {
    latest.current = session.state;
  }, [session.state]);
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let renderer: T.WebGLRenderer;
    try {
      renderer = new T.WebGLRenderer({ antialias: true });
    } catch {
      return;
    }
    renderer.setClearColor(0xf4f5f7);
    renderer.domElement.setAttribute("aria-hidden", "true");
    element.appendChild(renderer.domElement);
    const scene = new T.Scene(),
      camera = new T.PerspectiveCamera(44, 1, 0.1, 100);
    const size = session.state.size;
    camera.position.set(size * 0.5, size * 1.1, size * 1.5);
    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.target.set(size / 2, 0, size / 2);
    orbit.maxPolarAngle = Math.PI * 0.47;
    orbit.minDistance = 4;
    orbit.maxDistance = 40;
    orbit.update();
    scene.add(new T.HemisphereLight(0xffffff, 0x6c788c, 2));
    const light = new T.DirectionalLight(0xffffff, 2.5);
    light.position.set(4, 12, 5);
    scene.add(light);
    const floor = new T.Mesh(
      new T.PlaneGeometry(size, size),
      new T.MeshStandardMaterial({ color: 0xe6e9ee, roughness: 0.9 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(size / 2, -0.015, size / 2);
    scene.add(floor);
    for (const [objects, color] of [
      [session.state.obstacles, 0x768392],
      [session.state.terrain, 0xb4bec8],
    ] as const) {
      for (const box of objects) {
        const mesh = new T.Mesh(
          new T.BoxGeometry(box.size[0], box.size[2], box.size[1]),
          new T.MeshStandardMaterial({ color, roughness: 0.7 }),
        );
        mesh.position.set(box.position[0], box.position[2], box.position[1]);
        scene.add(mesh);
      }
    }
    const goal = new T.Mesh(
      new T.RingGeometry(0.45, 0.65, 48),
      new T.MeshBasicMaterial({ color: 0x167548, side: T.DoubleSide }),
    );
    goal.rotation.x = -Math.PI / 2;
    goal.position.set(session.state.goal[0], 0.02, session.state.goal[1]);
    scene.add(goal);
    const agent = new T.Mesh(
      new T.SphereGeometry(session.state.agent_radius, 32, 24),
      new T.MeshStandardMaterial({
        color: 0x0071e3,
        roughness: 0.25,
        metalness: 0.25,
      }),
    );
    scene.add(agent);
    function resize() {
      const w = Math.max(1, element!.clientWidth),
        h = Math.max(1, element!.clientHeight);
      renderer.setPixelRatio(
        Math.min(devicePixelRatio || 1, 2.5, Math.sqrt(4_000_000 / (w * h))),
      );
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    resize();
    let frame = 0;
    function paint() {
      const state = latest.current;
      agent.position.set(
        state.position[0],
        state.position[2],
        state.position[1],
      );
      renderer.render(scene, camera);
      frame = requestAnimationFrame(paint);
    }
    paint();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      orbit.dispose();
      scene.traverse((object) => {
        if (object instanceof T.Mesh) {
          object.geometry.dispose();
          for (const m of [object.material].flat()) m.dispose();
        }
      });
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [session.id]);
  return (
    <div
      ref={host}
      className="physics-canvas"
      role="img"
      aria-label="Live MuJoCo simulation. Blue agent, green goal and generated physical obstacles. Drag to orbit the camera."
    />
  );
}

export default function PhysicalWorlds() {
  const [prompt, setPrompt] = useState(
    "Создай склад, где мобильный робот доставляет груз и избегает препятствий",
  );
  const [spec, setSpec] = useState(initial),
    [session, setSession] = useState<Session>(),
    [running, setRunning] = useState(false);
  const [policy, setPolicy] = useState(""),
    [jobs, setJobs] = useState<TrainingJob[]>([]),
    [job, setJob] = useState<TrainingJob>();
  const [budget, setBudget] = useState(4096),
    [strategy, setStrategy] = useState("fixed"),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [plan, setPlan] = useState<RecordValue>();
  const sessionRef = useRef(session);
  useEffect(() => {
    sessionRef.current = session;
  }, [session]);
  async function act(work: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await work();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    void request<TrainingJob[]>("/worlds10/jobs")
      .then(setJobs)
      .catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.state)) return;
    let stopped = false;
    const timer = setTimeout(() => {
      void request<TrainingJob>("/worlds10/jobs/" + job.id)
        .then((next) => {
          if (!stopped) {
            setJob(next);
            setJobs((old) => [next, ...old.filter((j) => j.id !== next.id)]);
          }
        })
        .catch((e) => {
          if (!stopped) setError(e.message);
        });
    }, 1000);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [job]);
  useEffect(() => {
    if (!running || !session) return;
    let stopped = false,
      timer: ReturnType<typeof setTimeout>;
    const abort = new AbortController();
    async function step() {
      try {
        const next = await request<Session>(
          "/worlds10/sessions/" + sessionRef.current!.id + "/step",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ policy_id: policy, steps: 4 }),
            signal: abort.signal,
          },
        );
        if (stopped) return;
        setSession((old) => (old ? { ...old, state: next.state } : old));
        if (next.state.terminated || next.state.truncated) setRunning(false);
        else timer = setTimeout(step, 160);
      } catch (e) {
        if (!stopped) {
          setError((e as Error).message);
          setRunning(false);
        }
      }
    }
    void step();
    return () => {
      stopped = true;
      abort.abort();
      clearTimeout(timer);
    };
  }, [running, session?.id, policy]);
  async function reset() {
    setRunning(false);
    await act(async () => {
      if (session)
        await request("/worlds10/sessions/" + session.id, { method: "DELETE" });
      setSession(await post<Session>("/worlds10/sessions", { spec }));
    });
  }
  async function nudge(action: number[]) {
    await act(async () => {
      if (!session) return;
      const next = await post<Session>(
        "/worlds10/sessions/" + session.id + "/step",
        { action, steps: 4 },
      );
      setSession({ ...session, state: next.state });
    });
  }
  return (
    <div className="stack physical-worlds">
      {error && (
        <p role="alert" className="notice error">
          {error}
        </p>
      )}
      <section className="panel stack">
        <h2>Generate a physical training world</h2>
        <p>
          A real MuJoCo simulation runs separately from this 3D view. Controls
          change the next generated world; policy playback uses the actual
          trained controller.
        </p>
        <div>
          <button
            className="button secondary"
            disabled={busy || running}
            onClick={() =>
              void act(async () => {
                setRunning(false);
                const saved = await post<TrainingJob>("/worlds10/demo");
                const demoSpec = {
                  ...(record(saved.config.spec) as unknown as Spec),
                  seed: 2026,
                };
                if (session)
                  await request("/worlds10/sessions/" + session.id, {
                    method: "DELETE",
                  });
                setSpec(demoSpec);
                setSession(
                  await post<Session>("/worlds10/sessions", { spec: demoSpec }),
                );
                setJob(saved);
                setJobs((old) => [
                  saved,
                  ...old.filter((j) => j.id !== saved.id),
                ]);
                setPolicy(saved.id);
              })
            }
          >
            Load published controller demo
          </button>
        </div>
        {job?.progress?.published_example === true && (
          <p role="status">
            Previously trained checkpoint · fixed strategy, seed 11. Run the
            trained policy in fresh physics, then change conditions or start a
            new training experiment.
          </p>
        )}
        <label className="field">
          World description
          <textarea
            rows={3}
            value={prompt}
            maxLength={2000}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </label>
        <div>
          <button
            className="button secondary"
            disabled={busy || running}
            onClick={() =>
              void act(async () => {
                const next = await post<RecordValue>("/worlds10/plan", {
                  prompt,
                });
                setPlan(next);
                if (next.supported)
                  setSpec(record(next.spec) as unknown as Spec);
              })
            }
          >
            Create world specification
          </button>
        </div>
        {plan && (
          <Evidence
            title="Validated world plan and supported dynamics"
            value={plan}
          />
        )}
        <div className="form-grid">
          <label className="field">
            Environment family
            <select
              value={spec.family}
              disabled={running}
              onChange={(e) => setSpec({ ...spec, family: e.target.value })}
            >
              {["warehouse", "maze", "rough_terrain", "mobile_robot"].map(
                (f) => (
                  <option key={f}>{f}</option>
                ),
              )}
            </select>
          </label>
          {(
            [
              ["obstacles", "Obstacles", 0, 24, 1],
              ["friction", "Friction", 0.01, 2, 0.05],
              ["mass", "Agent mass (kg)", 0.3, 10, 0.1],
              ["sensor_noise", "Sensor noise", 0, 0.15, 0.01],
              ["terrain_height", "Terrain height (m)", 0, 0.18, 0.01],
              ["seed", "World seed", 0, 1000000, 1],
            ] as const
          ).map(([key, label, min, max, step]) => (
            <label className="field" key={key}>
              {label}
              <input
                type="number"
                min={min}
                max={max}
                step={step}
                value={spec[key]}
                disabled={running}
                onChange={(e) =>
                  setSpec({ ...spec, [key]: Number(e.target.value) })
                }
              />
            </label>
          ))}
        </div>
        <div>
          <button
            className="button primary"
            disabled={busy || running}
            onClick={() => void reset()}
          >
            <RotateCcw size={15} />
            {session ? "Apply changes and reset" : "Open live simulation"}
          </button>
        </div>
      </section>
      <section className="panel stack">
        <div className="panel-title">
          <h2>Live world</h2>
          {session && <Status good>MuJoCo · local physics</Status>}
        </div>
        {session ? (
          <>
            <Scene session={session} />
            <Grid
              heads={["Step", "Reward", "Collisions", "Energy"]}
              rows={[
                [
                  session.state.step,
                  fmt(session.state.reward),
                  session.state.collisions,
                  fmt(session.state.energy),
                ],
              ]}
            />
            <div className="actions">
              <button
                className="button secondary"
                disabled={
                  busy ||
                  running ||
                  session.state.terminated ||
                  session.state.truncated
                }
                onClick={() => void nudge([1, 0])}
              >
                Apply +X force
              </button>
              <button
                className="button secondary"
                disabled={
                  busy ||
                  running ||
                  session.state.terminated ||
                  session.state.truncated
                }
                onClick={() => void nudge([0, 1])}
              >
                Apply +Y force
              </button>
              <button
                className="button secondary"
                disabled={
                  busy ||
                  running ||
                  session.state.terminated ||
                  session.state.truncated
                }
                onClick={() => void nudge([0, 0])}
              >
                Release forces
              </button>
            </div>
            <label className="field">
              Trained policy
              <select
                value={policy}
                onChange={(e) => {
                  setRunning(false);
                  setPolicy(e.target.value);
                }}
              >
                <option value="">Select a completed training run</option>
                {jobs
                  .filter((j) => j.state === "completed")
                  .map((j) => (
                    <option key={j.id} value={j.id}>
                      {j.id.slice(0, 10)}
                      {j.progress?.published_example
                        ? " · published checkpoint"
                        : ""}
                    </option>
                  ))}
              </select>
            </label>
            <div>
              <button
                className="button primary"
                disabled={
                  !policy ||
                  busy ||
                  session.state.terminated ||
                  session.state.truncated
                }
                onClick={() => setRunning(!running)}
              >
                {running ? <Pause size={15} /> : <Play size={15} />}{" "}
                {running ? "Pause policy playback" : "Run trained policy"}
              </button>
            </div>
            {(session.state.terminated || session.state.truncated) && (
              <p role="status">
                {session.state.terminated
                  ? "Goal reached."
                  : "Episode budget reached."}{" "}
                Reset the simulation to try another policy or world.
              </p>
            )}
          </>
        ) : (
          <Empty>
            Open a simulation to inspect actual physical states and test forces.
          </Empty>
        )}
      </section>
      <section className="panel stack">
        <h2>Train and evaluate a policy</h2>
        <p>
          Small local PPO policy with numeric checkpoints. Evaluation uses
          separate seeds; adaptive training is experimental and is compared with
          fixed and randomized conditions.
        </p>
        <div className="form-grid">
          <label className="field">
            Training strategy
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value)}
            >
              {["fixed", "random", "domain_randomization", "adaptive"].map(
                (s) => (
                  <option key={s}>{s}</option>
                ),
              )}
            </select>
          </label>
          <label className="field">
            Environment step budget
            <input
              type="number"
              min={256}
              max={32768}
              step={256}
              value={budget}
              onChange={(e) => setBudget(Number(e.target.value))}
            />
          </label>
        </div>
        <div className="actions">
          <button
            className="button primary"
            disabled={
              busy || job?.state === "running" || job?.state === "queued"
            }
            onClick={() =>
              void act(async () => {
                const next = await post<TrainingJob>("/worlds10/train", {
                  spec,
                  budget_steps: budget,
                  seed: spec.seed,
                  strategy,
                });
                setJob(next);
                setJobs((old) => [next, ...old]);
              })
            }
          >
            Train local policy
          </button>
          {job && ["running", "queued"].includes(job.state) && (
            <button
              className="button secondary"
              disabled={busy}
              onClick={() =>
                void act(async () =>
                  setJob(
                    await post<TrainingJob>(
                      "/worlds10/jobs/" + job.id + "/cancel",
                    ),
                  ),
                )
              }
            >
              Stop training
            </button>
          )}
        </div>
        <label className="field">
          Policy experiment
          <select
            value={job?.id ?? ""}
            onChange={(e) =>
              void act(async () =>
                setJob(
                  await request<TrainingJob>(
                    "/worlds10/jobs/" + e.target.value,
                  ),
                ),
              )
            }
          >
            <option value="">Choose an experiment</option>
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.id.slice(0, 10)} · {j.state}
              </option>
            ))}
          </select>
        </label>
        {job && (
          <>
            <Status good={job.state === "completed"}>{job.state}</Status>
            {job.progress && (
              <Grid
                heads={[
                  "Training steps",
                  "Validation steps",
                  "Elapsed time",
                  "Difficulty",
                ]}
                rows={[
                  [
                    String(job.progress.training_steps ?? 0),
                    String(job.progress.validation_steps ?? 0),
                    typeof job.progress.training_seconds === "number"
                      ? fmt(job.progress.training_seconds) + " s"
                      : "—",
                    String(job.progress.difficulty ?? "—"),
                  ],
                ]}
              />
            )}
            {job.error && <p role="alert">{job.error}</p>}
            <Evidence
              title="Measured training progress and evaluation"
              value={job}
            />
            {job.state === "completed" && (
              <a
                className="button primary"
                href={BASE + "/worlds10/jobs/" + job.id + "/export"}
              >
                <Download size={15} />
                Download policy and inference code
              </a>
            )}
            {["paused", "cancelled", "failed"].includes(job.state) && (
              <button
                className="button secondary"
                disabled={busy}
                onClick={() =>
                  void act(async () => {
                    const next = await post<TrainingJob>(
                      "/worlds10/jobs/" + job.id + "/resume",
                      { budget_steps: budget },
                    );
                    setJob(next);
                  })
                }
              >
                Resume checkpoint
              </button>
            )}
          </>
        )}
        <p className="muted">
          Supported physics: a sliding rigid body with planar force actuators.
          Drone flight, manipulation, road vehicles and real robot deployment
          are unsupported.
        </p>
      </section>
    </div>
  );
}
