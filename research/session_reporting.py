"""Render reports only from persisted session, experiment and evidence records."""
from __future__ import annotations

import csv
import io
import json

from research.gaps import detect_gaps
from research.orchestrator import Orchestrator
from research.session import SessionRepository


def session_report(store, ident):
    session = SessionRepository(store).get(ident)
    repo = Orchestrator(store)
    hypotheses = repo.hypotheses(ident)
    evidence = repo.evidence(ident)
    with store.conn() as db:
        experiments = [dict(row) for row in db.execute("SELECT id,state,protocol_sha256,created FROM research_experiments WHERE session=? AND owner=? ORDER BY created,id", (ident, store.owner))]
    return {"schema": "taskmint.phase5.session-report.v1", "session": session, "hypotheses": hypotheses,
            "experiments": experiments, "evidence": evidence, "gaps": detect_gaps(store, ident),
            "conclusions": [{"evidence_id": row["id"], "claim": row["payload"].get("claim"), "status": row["payload"].get("hypothesis_status", "UNVERIFIED")}
                            for row in evidence if row["kind"] in {"STATISTICAL_RESULT", "INTERPRETATION", "UNVERIFIED_CLAIM"}]}


def export_session_report(report, format):
    if format == "json":
        return json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2).encode(), "application/json"
    if format == "md":
        lines = [f"# Research session {report['session']['id']}", "", f"State: **{report['session']['state']}**", "",
                 "## Goal", "", report["session"]["goal"], "", "## Hypotheses", ""]
        lines += [f"- `{h['id']}` v{h['version']} **{h['status']}** — {h['payload']['assertion']}" for h in report["hypotheses"]] or ["No hypotheses recorded."]
        lines += ["", "## Evidence gaps", ""]
        lines += [f"- **{g['kind']}** — records: {', '.join(g['record_ids'])}" for g in report["gaps"]] or ["No known gaps in persisted records."]
        lines += ["", "## Evidence", ""]
        lines += [f"- `{e['id']}` **{e['kind']}** SHA-256 `{e['sha256']}`" for e in report["evidence"]] or ["No evidence records."]
        return ("\n".join(lines) + "\n").encode(), "text/markdown; charset=utf-8"
    if format == "csv":
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=["evidence_id", "kind", "sha256", "created"])
        writer.writeheader()
        for item in report["evidence"]:
            writer.writerow({key: item.get(key) for key in writer.fieldnames})
        return output.getvalue().encode(), "text/csv; charset=utf-8"
    raise ValueError("Unsupported session report format")
