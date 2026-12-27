"""Deterministic gap checks over persisted session records."""

from research.orchestrator import Orchestrator


def detect_gaps(store, session):
    repo = Orchestrator(store)
    hypotheses = repo.hypotheses(session)
    evidence = repo.evidence(session)
    with store.conn() as db:
        repo._session(db, session)
        experiments = [dict(r) for r in db.execute("SELECT * FROM research_experiments WHERE session=? AND owner=?", (session, store.owner))]
        replicates = [dict(r) for r in db.execute("SELECT rr.* FROM research_replicates rr JOIN research_experiments e ON e.id=rr.experiment WHERE e.session=?", (session,))]
    gaps = []
    for hypothesis in hypotheses:
        hid = hypothesis["id"]
        linked = [e for e in experiments if e["hypothesis"] == hid]
        if not linked:
            gaps.append({"kind": "UNTESTED_HYPOTHESIS", "record_ids": [hid], "missing": "approved experiment"})
        completed_seed_repeats = sum(r["state"] == "COMPLETED" for r in replicates if any(r["experiment"] == e["id"] for e in linked))
        needed = hypothesis["payload"]["required_replicates"]
        # Current built-in datasets expose no independent subject/site sampling unit. Seeds
        # are algorithmic repeats and cannot satisfy a scientific independence requirement.
        gaps.append({"kind": "INSUFFICIENT_INDEPENDENT_OBSERVATIONS", "record_ids": [hid] + [e["id"] for e in linked],
                     "observed": 0, "required": needed, "completed_seed_repeats": completed_seed_repeats,
                     "reason": "no verified independent sampling-unit manifest is available"})
        for e in linked:
            p = __import__("json").loads(e["protocol"])
            if not p.get("baseline"):
                gaps.append({"kind": "MISSING_BASELINE", "record_ids": [e["id"]]})
            if len(p.get("methods", [])) < 2:
                gaps.append({"kind": "MISSING_CONTROL", "record_ids": [e["id"]]})
            if not p.get("source_manifest"):
                gaps.append({"kind": "MISSING_SOURCE_MANIFEST", "record_ids": [e["id"]]})
            if not p.get("dataset_manifest"):
                gaps.append({"kind": "MISSING_DATA_MANIFEST", "record_ids": [e["id"]]})
    if not evidence and experiments:
        gaps.append({"kind": "MISSING_EVIDENCE", "record_ids": [e["id"] for e in experiments]})
    return gaps
