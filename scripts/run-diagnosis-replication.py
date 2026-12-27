"""Run a fresh, preregistered diagnosis holdout without changing calibration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start-seed', type=int, default=20000)
    parser.add_argument('--seed-count', type=int, default=48)
    parser.add_argument('--out', type=Path, default=ROOT/'examples'/'engine-overhaul'/'diagnosis-replication.json')
    args = parser.parse_args()
    if args.start_seed < 0 or not 1 <= args.seed_count <= 1000:
        parser.error('start-seed must be nonnegative and seed-count must be in 1..1000')

    from backend.published_reports import load_json
    from reliable.benchmark import evaluate_diagnosis
    from threadpoolctl import threadpool_limits

    calibration_path = ROOT/'reliable'/'calibration.json'
    calibration_raw = calibration_path.read_bytes()
    calibration = json.loads(calibration_raw)
    development = {int(value.rsplit(':', 1)[1]) for value in calibration['development_source_ids']}
    prior_report = load_json(ROOT/'examples'/'final-diagnosis'/'report.json')
    prior = {int(row['seed']) for row in prior_report['diagnosis']['rows']}
    seeds = list(range(args.start_seed, args.start_seed+args.seed_count))
    overlap = sorted(set(seeds) & (development | prior))
    if overlap:
        raise SystemExit(f'Evaluation seeds overlap frozen calibration/evaluation seeds: {overlap[:8]}')
    output = args.out.resolve()
    if output.exists():
        raise SystemExit(f'Refusing to overwrite a published report: {output}')

    started = monotonic()
    with threadpool_limits(limits=1):
        diagnosis = evaluate_diagnosis(seeds)
    report = {
        'protocol': 'taskmint.engine-overhaul-independent-diagnosis/1',
        'calibration_sha256': hashlib.sha256(calibration_raw).hexdigest(),
        'evaluation_seeds': seeds,
        'development_seed_overlap': False,
        'previous_evaluation_seed_overlap': False,
        'thresholds_changed': False,
        'evaluation_used_for_tuning': False,
        'evaluation_used_for_model_selection': False,
        'python': platform.python_version(),
        'wall_seconds': monotonic()-started,
        'diagnosis': diagnosis,
        'claim_scope': 'Independent synthetic iid numeric linear regression/binary-classification controls only. No architecture-wide or causal diagnostic claim.',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+'.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, output)
    healthy = diagnosis['healthy']
    print(json.dumps({'path': str(output), 'healthy': healthy,
                      'faults': diagnosis['observable_faults'],
                      'case_level_metrics': diagnosis['case_level_metrics'],
                      'wall_seconds': report['wall_seconds']}, indent=2))


if __name__ == '__main__':
    main()
