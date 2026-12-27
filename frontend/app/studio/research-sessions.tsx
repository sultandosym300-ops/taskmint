"use client";

import { useEffect, useState } from "react";
import { post, request } from "../api";
import { Empty, Status } from "./panels";

type Session = { id: string; goal: string; state: string; mode: string; budget_limit: Record<string, number>; created: string };
type Gap = { kind: string; record_ids: string[]; missing?: string; observed?: number; required?: number };

export default function ResearchSessions() {
  const [rows, setRows] = useState<Session[]>([]);
  const [selected, setSelected] = useState("");
  const [goal, setGoal] = useState("");
  const [gaps, setGaps] = useState<Gap[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function refresh() {
    const result = await request<Session[]>("/research/sessions");
    setRows(result);
    if (!selected && result.length) setSelected(result[0].id);
  }
  useEffect(() => { void refresh().catch((e: Error) => setError(e.message)); }, []);
  useEffect(() => {
    if (!selected) { setGaps([]); return; }
    void request<{ gaps: Gap[] }>(`/research/sessions/${selected}/gaps`).then((value) => setGaps(value.gaps)).catch((e: Error) => setError(e.message));
  }, [selected]);
  async function create() {
    if (!goal.trim() || busy) return;
    setBusy(true); setError("");
    try {
      const row = await post<Session>("/research/sessions", { goal: goal.trim(), mode: "ASSISTED" });
      setGoal(""); setSelected(row.id); await refresh();
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  return <section className="panel stack">
    <div className="panel-title"><div><p className="eyebrow">PHASE 5 · RESEARCH SESSIONS</p><h2>Evidence guided research</h2></div></div>
    <p>Create an auditable research session, inspect deterministic evidence gaps, and review its recorded state. Experiment dispatch stays gated until isolated holdout evaluation is available.</p>
    <label className="field"><span>Research goal</span><textarea value={goal} onChange={(event) => setGoal(event.target.value)} maxLength={2000} placeholder="State the question and the comparison you want to study" /></label>
    <div className="actions"><button className="button primary" disabled={!goal.trim() || busy} onClick={() => void create()}>{busy ? "Creating…" : "Create assisted session"}</button></div>
    {error && <p role="alert" className="error">{error}</p>}
    {rows.length ? <label className="field"><span>Session</span><select value={selected} onChange={(event) => setSelected(event.target.value)}>{rows.map((row) => <option key={row.id} value={row.id}>{row.goal} · {row.state}</option>)}</select></label> : <Empty>No research sessions</Empty>}
    {selected && <><div className="panel-title"><h3>Detected evidence gaps</h3><Status>{rows.find((row) => row.id === selected)?.state ?? "loading"}</Status></div>
      {gaps.length ? <ul className="evidence-list">{gaps.map((gap, index) => <li key={`${gap.kind}-${index}`}><strong>{gap.kind.replaceAll("_", " ")}</strong><span>{gap.missing ?? (gap.required !== undefined ? `${gap.observed ?? 0} of ${gap.required} independent observations` : "Linked records: " + gap.record_ids.join(", "))}</span></li>)}</ul> : <p>No evidence gaps detected in the saved session records.</p>}
    </>}
  </section>;
}
