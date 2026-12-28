"use client";

import { useEffect, useState } from "react";
import { post, request } from "../api";
import { Empty, Status } from "./panels";

type Session = { id: string; goal: string; state: string; mode: string; budget_limit: Record<string, number>; created: string };
type Gap = { kind: string; record_ids: string[]; missing?: string; observed?: number; required?: number };
type SessionEvent = { seq: number; at: string; from_state: string | null; to_state: string | null; actor: string; payload: Record<string, unknown> };
type PlanAction = { kind: string; title: string; score: number; eligible: boolean; reason: string; requires_approval: boolean; evidence_ids: string[] };
type Plan = { decision_id: string; selected_action: PlanAction | null; candidates: PlanAction[]; execution_dispatched: boolean; reason: string };
type Hypothesis = { id: string; version: number; status: string; payload: { assertion: string; independent_variable: string; dependent_variable: string; control: string; expected_direction: string; practical_effect_threshold: number } };

export default function ResearchSessions() {
  const [rows, setRows] = useState<Session[]>([]);
  const [selected, setSelected] = useState("");
  const [goal, setGoal] = useState("");
  const [mode, setMode] = useState<"ASSISTED" | "SUPERVISED_AUTONOMY" | "BOUNDED_AUTONOMY">("ASSISTED");
  const [budget, setBudget] = useState({ max_experiments: 8, max_trials: 32, cpu_seconds: 600, wall_seconds: 900, memory_bytes: 2_000_000_000, max_concurrent_jobs: 1 });
  const [gaps, setGaps] = useState<Gap[]>([]);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [hypotheses, setHypotheses] = useState<Hypothesis[]>([]);
  const [events, setEvents] = useState<SessionEvent[]>([]);
  const [assertion, setAssertion] = useState("");
  const [independent, setIndependent] = useState("");
  const [dependent, setDependent] = useState("");
  const [control, setControl] = useState("");
  const [direction, setDirection] = useState<"lower" | "higher">("lower");
  const [threshold, setThreshold] = useState("0.02");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function refresh() {
    const result = await request<Session[]>("/research/sessions");
    setRows(result);
    if (!selected && result.length) setSelected(result[0].id);
  }
  useEffect(() => { void refresh().catch((e: Error) => setError(e.message)); }, []);
  useEffect(() => {
    if (!selected) { setGaps([]); setPlan(null); setHypotheses([]); setEvents([]); return; }
    void Promise.all([
      request<{ gaps: Gap[] }>(`/research/sessions/${selected}/gaps`),
      request<Plan>(`/research/sessions/${selected}/plan`),
      request<Hypothesis[]>(`/research/sessions/${selected}/hypotheses`),
      request<{ events: SessionEvent[] }>(`/research/sessions/${selected}`),
    ]).then(([value, decision, savedHypotheses, detail]) => { setGaps(value.gaps); setPlan(decision); setHypotheses(savedHypotheses); setEvents(detail.events); }).catch((e: Error) => setError(e.message));
  }, [selected]);
  async function create() {
    if (!goal.trim() || busy) return;
    setBusy(true); setError("");
    try {
      const row = await post<Session>("/research/sessions", { goal: goal.trim(), mode, budget });
      setGoal(""); setSelected(row.id); await refresh();
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  async function addHypothesis() {
    if (!selected || !assertion.trim() || !independent.trim() || !dependent.trim() || !control.trim() || busy) return;
    setBusy(true); setError("");
    try {
      await post<Hypothesis>(`/research/sessions/${selected}/hypotheses`, {
        assertion: assertion.trim(), independent_variable: independent.trim(), dependent_variable: dependent.trim(),
        control: control.trim(), expected_direction: direction, practical_effect_threshold: Number(threshold),
        alternative_explanations: [], required_replicates: 5,
      });
      setAssertion("");
      const [nextPlan, saved] = await Promise.all([
        request<Plan>(`/research/sessions/${selected}/plan`),
        request<Hypothesis[]>(`/research/sessions/${selected}/hypotheses`),
      ]);
      setPlan(nextPlan); setHypotheses(saved);
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  return <section className="panel stack">
    <div className="panel-title"><div><p className="eyebrow">PHASE 5 · RESEARCH SESSIONS</p><h2>Evidence guided research</h2></div></div>
    <p>Create an auditable research session, inspect deterministic evidence gaps, and review its recorded state. Experiment dispatch stays gated until isolated holdout evaluation is available.</p>
    <label className="field"><span>Research goal</span><textarea value={goal} onChange={(event) => setGoal(event.target.value)} maxLength={2000} placeholder="State the question and the comparison you want to study" /></label>
    <div className="research-session-grid">
      <label className="field"><span>Autonomy mode</span><select value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}><option value="ASSISTED">Assisted · decisions require operator action</option><option value="SUPERVISED_AUTONOMY">Supervised autonomy · operator review required</option><option value="BOUNDED_AUTONOMY">Bounded autonomy · configured limits apply</option></select></label>
      <label className="field"><span>Maximum experiments</span><input aria-label="Maximum experiments" type="number" min="1" max="100" value={budget.max_experiments} onChange={(event) => setBudget({ ...budget, max_experiments: Number(event.target.value) })} /></label>
      <label className="field"><span>Maximum trials</span><input aria-label="Maximum trials" type="number" min="1" max="1200" value={budget.max_trials} onChange={(event) => setBudget({ ...budget, max_trials: Number(event.target.value) })} /></label>
      <label className="field"><span>CPU seconds</span><input aria-label="CPU seconds" type="number" min="1" step="any" value={budget.cpu_seconds} onChange={(event) => setBudget({ ...budget, cpu_seconds: Number(event.target.value) })} /></label>
      <label className="field"><span>Wall seconds</span><input aria-label="Wall seconds" type="number" min="1" step="any" value={budget.wall_seconds} onChange={(event) => setBudget({ ...budget, wall_seconds: Number(event.target.value) })} /></label>
      <label className="field"><span>Memory bytes</span><input aria-label="Memory bytes" type="number" min="1" value={budget.memory_bytes} onChange={(event) => setBudget({ ...budget, memory_bytes: Number(event.target.value) })} /></label>
      <label className="field"><span>Concurrent jobs</span><input aria-label="Concurrent jobs" type="number" min="1" max="4" value={budget.max_concurrent_jobs} onChange={(event) => setBudget({ ...budget, max_concurrent_jobs: Number(event.target.value) })} /></label>
    </div>
    <div className="actions"><button className="button primary" disabled={!goal.trim() || busy} onClick={() => void create()}>{busy ? "Creating…" : "Create research session"}</button></div>
    {error && <p role="alert" className="error">{error}</p>}
    {rows.length ? <label className="field"><span>Session</span><select value={selected} onChange={(event) => setSelected(event.target.value)}>{rows.map((row) => <option key={row.id} value={row.id}>{row.goal} · {row.state}</option>)}</select></label> : <Empty>No research sessions</Empty>}
    {selected && <><div className="panel-title"><h3>Detected evidence gaps</h3><Status>{rows.find((row) => row.id === selected)?.state ?? "loading"}</Status></div>
      <p className="research-session-summary">Mode: {rows.find((row) => row.id === selected)?.mode} · Budget: <code>{JSON.stringify(rows.find((row) => row.id === selected)?.budget_limit)}</code></p>
      <div className="stack" role="region" aria-label="Session history"><h3>Session history</h3>{events.length ? <ol className="evidence-list">{events.map((event) => <li key={event.seq}><strong>{event.to_state ?? "RECORD"}</strong><span>{event.from_state ? `${event.from_state} → ${event.to_state}` : "Session created"} · {event.actor}</span><small>{new Date(event.at).toLocaleString()}</small></li>)}</ol> : <p>Loading saved session events…</p>}</div>
      {gaps.length ? <ul className="evidence-list">{gaps.map((gap, index) => <li key={`${gap.kind}-${index}`}><strong>{gap.kind.replaceAll("_", " ")}</strong><span>{gap.missing ?? (gap.required !== undefined ? `${gap.observed ?? 0} of ${gap.required} independent observations` : "Linked records: " + gap.record_ids.join(", "))}</span></li>)}</ul> : <p>No evidence gaps detected in the saved session records.</p>}
    </>}
    {selected && <div className="stack" aria-label="Hypothesis registry">
      <h3>Hypothesis versions</h3>
      {hypotheses.map((hypothesis) => <article className="evidence-list" key={hypothesis.id}><strong>v{hypothesis.version} · {hypothesis.status}</strong><span>{hypothesis.payload.assertion}</span><small>{hypothesis.payload.independent_variable} → {hypothesis.payload.dependent_variable}; control: {hypothesis.payload.control}</small></article>)}
      <label className="field"><span>Falsifiable assertion</span><textarea value={assertion} onChange={(event) => setAssertion(event.target.value)} maxLength={2000} /></label>
      <div className="research-session-grid">
        <label className="field"><span>Independent variable</span><input value={independent} onChange={(event) => setIndependent(event.target.value)} maxLength={500} /></label>
        <label className="field"><span>Dependent metric</span><input value={dependent} onChange={(event) => setDependent(event.target.value)} maxLength={500} /></label>
        <label className="field"><span>Control</span><input value={control} onChange={(event) => setControl(event.target.value)} maxLength={500} /></label>
        <label className="field"><span>Expected direction</span><select value={direction} onChange={(event) => setDirection(event.target.value as "lower" | "higher")}><option value="lower">Lower</option><option value="higher">Higher</option></select></label>
        <label className="field"><span>Practical effect threshold</span><input type="number" min="0.000001" step="any" value={threshold} onChange={(event) => setThreshold(event.target.value)} /></label>
      </div>
      <button className="button secondary" disabled={!assertion.trim() || !independent.trim() || !dependent.trim() || !control.trim() || busy} onClick={() => void addHypothesis()}>{busy ? "Saving…" : "Save hypothesis version"}</button>
    </div>}
    {selected && plan && <div className="stack" aria-label="Research planner decision">
      <div className="panel-title"><h3>Planner’s next action</h3><Status>{plan.selected_action?.kind ?? "NO ELIGIBLE ACTION"}</Status></div>
      {plan.selected_action ? <><strong>{plan.selected_action.title}</strong><p>{plan.selected_action.reason}</p><p>Decision score: {plan.selected_action.score.toFixed(3)} · Approval required: {plan.selected_action.requires_approval ? "yes" : "no"}</p></> : <p>No safe action is currently eligible.</p>}
      <p>{plan.reason}</p><details><summary>Ranked alternatives ({plan.candidates.length})</summary><ul className="evidence-list">{plan.candidates.map((action, index) => <li key={`${action.kind}-${index}`}><strong>{action.kind} · {action.eligible ? "eligible" : "blocked"}</strong><span>{action.reason}</span></li>)}</ul></details>
      <small>Decision {plan.decision_id.slice(0, 24)} · dispatch: {plan.execution_dispatched ? "started" : "not started"}</small>
    </div>}
  </section>;
}
