"""Predeclared Phase 4 four-arm decision-layer comparison.

Same task data, baseline, split seeds, search space, trial caps and stopping
rules. Selection sees validation only; independent test is evaluated afterward.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.runner import run_benchmark
from research.intelligence import infer_hypotheses

DATASETS = ("diabetes", "breast_cancer", "wine")
SEEDS = (17, 29, 43, 71, 101)
METHODS = ("taskmint_cold", "random_search", "optuna", "research_intelligence_phase4", "research_intelligence", "ri_validation_only", "ri_validation_uncertainty", "ri_validation_cost", "ri_validation_exploration")
CONFIG = {"datasets": list(DATASETS), "seeds": list(SEEDS), "methods": list(METHODS),
          "trials": 4, "epochs": 8, "seconds": 60.0, "hidden": 16,
          "metric": "auto", "memory_warmup": False, "device": "cpu"}


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues)); running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * float(pvalues[index])))
        adjusted[index] = running
    return adjusted.tolist()


def paired(rows):
    index = {(r["dataset"], r["seed"], r["method"]): r for r in rows}
    contrasts, ps = [], []
    for dataset in DATASETS:
        for baseline in METHODS[:-1]:
            diffs = np.array([index[(dataset, seed, baseline)]["test_loss"] -
                              index[(dataset, seed, "research_intelligence")]["test_loss"] for seed in SEEDS])
            n = len(diffs); avg = float(diffs.mean()); sd = float(diffs.std(ddof=1))
            se = sd / np.sqrt(n); half = float(t.ppf(.975, n - 1) * se)
            if sd == 0:
                pvalue = 1.0 if avg == 0 else 0.0
            else:
                from scipy.stats import ttest_1samp
                pvalue = float(ttest_1samp(diffs, 0).pvalue)
            contrasts.append({"dataset": dataset, "baseline": baseline,
                              "difference_definition": "baseline test loss - research_intelligence test loss; positive favors intelligence",
                              "paired_seed_differences": diffs.tolist(), "n_pairs": n, "mean_difference": avg,
                              "sd_difference": sd, "ci95_t": [avg-half, avg+half],
                              "cohen_dz": avg/sd if sd else None, "p_unadjusted": pvalue})
            ps.append(pvalue)
    for row, adj in zip(contrasts, holm(ps)):
        row["p_holm_24_contrasts"] = adj
        row["conclusion"] = ("research_intelligence favored" if row["ci95_t"][0] > 0 and adj < .05
                             else "baseline favored" if row["ci95_t"][1] < 0 and adj < .05
                             else "no statistically resolved difference")
    return contrasts


def resource_summary(rows):
    output = []
    for dataset in DATASETS:
        for method in METHODS:
            arm = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            output.append({"dataset": dataset, "method": method, "n": len(arm),
                           "test_loss_mean": float(np.mean([r["test_loss"] for r in arm])),
                           "test_loss_sd": float(np.std([r["test_loss"] for r in arm], ddof=1)),
                           "cpu_seconds_mean": float(np.mean([r["costs"]["cpu_seconds"] for r in arm])),
                           "wall_seconds_mean": float(np.mean([r["costs"]["wall_seconds"] for r in arm])),
                           "peak_rss_sampled_mean_bytes": float(np.mean([r["costs"]["peak_rss_bytes_sampled"] for r in arm])),
                           "evaluations_mean": float(np.mean([r["costs"]["training_runs"] for r in arm])),
                           "epochs_mean": float(np.mean([r["costs"]["epochs"] for r in arm])),
                           "failed_experiments": int(sum(r["failed_experiments"] for r in arm))})
    return output


def decision_quality(rows):
    arms = [r for r in rows if r["method"] == "research_intelligence"]
    decisions = [d for r in arms for d in r.get("decision_audit", [])]
    grouped = {}
    for row in arms:
        for trial in row["trials"]:
            hypothesis_id = json.dumps(trial["params"], sort_keys=True, separators=(",", ":"))
            grouped.setdefault((row["dataset"], hypothesis_id), []).append({
                "hypothesis_id": hypothesis_id, "seed": row["seed"],
                "validation_gain": trial["validation_gain"], "completed": trial["epochs"] > 0})
    hypotheses = []
    for (dataset, hypothesis_id), records in sorted(grouped.items()):
        for item in infer_hypotheses(records, min_replicates=3):
            hypotheses.append({"dataset": dataset, **item})
    return {"runs": len(arms), "hypothesis_outcomes": hypotheses, "decision_count": len(decisions),
            "complete_audit_fraction": float(np.mean([bool(d.get("decision_id") and d.get("memory_digest") and d.get("rationale")) for d in decisions])) if decisions else 0.,
            "decision_test_data_used_count": sum(bool(d.get("test_data_used")) for d in decisions),
            "duplicate_selected_parameter_count": sum(1 for r in arms if len({json.dumps(t["params"],sort_keys=True) for t in r["trials"]}) != len(r["trials"])),
            "mean_information_value": float(np.mean([d["information_value"] for d in decisions])) if decisions else None,
            "interpretation": "Audit completeness and duplicate avoidance are software properties; information_value is the selector's heuristic score, not validated information gain."}


def main():
    out = Path("examples/phase4_1/benchmark.json")
    report = run_benchmark(CONFIG)
    expected = len(DATASETS) * len(SEEDS) * len(METHODS)
    if len(report["rows"]) != expected:
        raise RuntimeError(f"Incomplete comparison: expected {expected}, got {len(report['rows'])}")
    contrast = paired(report["rows"])
    result = {"protocol": "taskmint.phase4.1-selector-ablation/1", "predeclared_at": "before fixed comparison execution",
              "run_at_utc": datetime.now(timezone.utc).isoformat(), "config": CONFIG,
              "environment": report["environment"], "dataset_manifests": report["dataset_manifests"],
              "rows": report["rows"], "paired_analysis": contrast,
              "resource_summary": resource_summary(report["rows"]),
              "decision_quality": decision_quality(report["rows"]),
              "test_boundary": "All arms were selected and frozen before the runner evaluated test arrays. Decision layer receives validation-only prior and current trial rows.",
              "limitations": ["Five fixed seeds per dataset are repeated split draws from only three small datasets; intervals are seed-conditional, not population evidence.",
                              "Holm correction covers 24 paired contrasts. Small n gives low power; no significant result is not equivalence.",
                              "Wall/CPU caps are checked between epochs and may overshoot within one epoch.",
                              "Sampled RSS at 10 ms can miss brief peaks.",
                              "Information value is a deterministic heuristic and has not been calibrated against ground-truth information gain.",
                              "This single fixed run does not establish general superiority or practical value."]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"path": str(out), "rows": len(result["rows"]), "paired_analysis": contrast,
                      "decision_quality": result["decision_quality"]}, indent=2))


if __name__ == "__main__":
    main()
