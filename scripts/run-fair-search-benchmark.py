"""Run the preregistered TaskMint/random/Optuna CPU search comparison."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.runner import run_benchmark

DATASETS = ("diabetes", "breast_cancer", "wine")
SEEDS = (17, 29, 43, 71, 101)
METHODS = ("taskmint_cold", "random_search", "optuna")
CONFIG = {"datasets": list(DATASETS), "seeds": list(SEEDS), "methods": list(METHODS),
          "trials": 4, "epochs": 8, "seconds": 60., "hidden": 16, "metric": "auto",
          "memory_warmup": False, "device": "cpu"}


def holm_adjust(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.
    count = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, min(1., (count-rank)*float(p_values[index])))
        adjusted[index] = running
    return adjusted.tolist()


def paired_analysis(rows):
    output = []
    pending_p = []
    for dataset in DATASETS:
        part = [row for row in rows if row["dataset"] == dataset]
        indexed = {(row["seed"], row["method"]): row for row in part}
        for comparator in ("random_search", "optuna"):
            pairs = [(indexed[(seed, comparator)], indexed[(seed, "taskmint_cold")]) for seed in SEEDS]
            # Positive differences mean TaskMint has lower test loss.
            gains = np.asarray([baseline["test_loss"]-taskmint["test_loss"] for baseline, taskmint in pairs], dtype=float)
            n = len(gains)
            mean = float(gains.mean())
            sd = float(gains.std(ddof=1)) if n > 1 else 0.
            se = sd / np.sqrt(n) if n > 1 else None
            critical = float(__import__("scipy").stats.t.ppf(.975, n-1)) if n > 1 else None
            low = mean-critical*se if n > 1 else None
            high = mean+critical*se if n > 1 else None
            if sd > 0:
                p = float(ttest_rel([b["test_loss"] for b, _ in pairs],
                                    [a["test_loss"] for _, a in pairs]).pvalue)
            else:
                p = 1. if mean == 0 else 0.
            output.append({"dataset": dataset, "taskmint_minus_reference": "reference_test_loss - taskmint_test_loss",
                           "reference": comparator, "n_paired_seeds": n,
                           "per_seed_gains": gains.tolist(), "mean_gain": mean, "sd_gain": sd,
                           "ci95_t": [low, high] if low is not None else None,
                           "cohen_dz": mean/sd if sd > 0 else None, "p_unadjusted": p,
                           "confidence_scope": "paired seed-conditional split-level interval; not independent dataset population evidence"})
            pending_p.append(p)
    for row, adjusted in zip(output, holm_adjust(pending_p)):
        row["p_holm_6_comparisons"] = adjusted
        row["conclusion"] = ("TaskMint favored on this dataset and seed set" if row["ci95_t"] and row["ci95_t"][0] > 0 and adjusted < .05
                             else "reference favored on this dataset and seed set" if row["ci95_t"] and row["ci95_t"][1] < 0 and adjusted < .05
                             else "no statistically resolved difference")
    return output


def summarize_resources(rows):
    summaries = []
    for dataset in DATASETS:
        for method in METHODS:
            arm = [row for row in rows if row["dataset"] == dataset and row["method"] == method]
            first_target_costs = []
            for row in arm:
                cumulative = 0.
                reached = None
                target_gain = .01 * max(abs(row["diagnostics"]["baseline"]), 1e-12)
                for trial in row["trials"]:
                    cumulative += trial["cpu_seconds"]
                    if trial["validation_gain"] >= target_gain:
                        reached = cumulative
                        break
                first_target_costs.append(reached)
            summaries.append({"dataset": dataset, "method": method, "seed_count": len(arm),
                              "mean_test_loss": float(np.mean([r["test_loss"] for r in arm])),
                              "sd_test_loss": float(np.std([r["test_loss"] for r in arm], ddof=1)),
                              "mean_cpu_seconds": float(np.mean([r["costs"]["cpu_seconds"] for r in arm])),
                              "mean_wall_seconds": float(np.mean([r["costs"]["wall_seconds"] for r in arm])),
                              "mean_peak_rss_bytes_sampled": float(np.mean([r["costs"]["peak_rss_bytes_sampled"] for r in arm])),
                              "mean_evaluations": float(np.mean([r["costs"]["training_runs"] for r in arm])),
                              "mean_epochs": float(np.mean([r["costs"]["epochs"] for r in arm])),
                              "non_improving_trials": sum(r["failed_experiments"] for r in arm),
                              "completed_arm_runs": len(arm), "execution_failures": 0,
                              "first_1pct_validation_gain_cpu_seconds": first_target_costs,
                              "first_1pct_validation_gain_seed_coverage": sum(v is not None for v in first_target_costs)})
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("examples/phase3-fair-search/report.json"))
    args = parser.parse_args()
    report = run_benchmark(CONFIG)
    expected_rows = len(DATASETS) * len(SEEDS) * len(METHODS)
    if len(report["rows"]) != expected_rows:
        raise RuntimeError(f"Incomplete benchmark: expected {expected_rows} arm-seed rows, got {len(report['rows'])}")
    result = {"protocol": "taskmint.phase3-fair-search/1", "predeclared_at": "before this benchmark run",
              "run_at_utc": datetime.now(timezone.utc).isoformat(), "config": CONFIG,
              "environment": report["environment"], "dataset_manifests": report["dataset_manifests"],
              "rows": report["rows"], "paired_analysis": paired_analysis(report["rows"]),
              "resource_summary": summarize_resources(report["rows"]),
              "test_access": "All three methods selected by validation before the runner made any test predictions.",
              "limits": ["Five predetermined seeds per dataset; seed splits overlap and are not independent datasets.",
                         "95% intervals are paired seed-conditional t intervals; Holm adjustment spans six method-by-dataset contrasts.",
                         "Peak RSS is sampled every 10ms in the shared benchmark process, so very brief spikes may be missed.",
                         "All methods share four unique parameter evaluations (TPE may repeat a configuration), eight epochs per trial, common initial checkpoint, and the same wall/CPU cap.",
                         "Execution failures are zero for this completed run; non-improving validation trials are reported separately and are not called worker failures.",
                         "Early stopping can result in fewer epochs; actual counts and costs are retained for every arm.",
                         "First 1% validation-gain cost is a descriptive validation-only threshold fixed before the run; it is not a test selection rule.",
                         "No claim of general or practical superiority is made without consistent paired evidence."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"path": str(args.out), "rows": len(result["rows"]),
                      "comparisons": result["paired_analysis"], "resource_summary": result["resource_summary"]}, indent=2))


if __name__ == "__main__":
    main()
