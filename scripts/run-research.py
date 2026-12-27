"""Run a frozen local benchmark configuration and export its raw evidence."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.benchmarks import BenchmarkConfig
from research.reporting import export_report
from research.runner import run_benchmark
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = BenchmarkConfig.model_validate_json(args.config.read_text(encoding='utf-8-sig')).model_dump()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = json.dumps(config, sort_keys=True, indent=2).encode()
    (args.out / 'frozen-config.json').write_bytes(frozen)
    config_hash = hashlib.sha256(frozen).hexdigest()
    print(json.dumps({'event': 'protocol_frozen', 'sha256': config_hash, 'config': config}), flush=True)
    with threadpool_limits(limits=1):
        result = run_benchmark(config, emit=lambda event: print(json.dumps(event), flush=True))
    result['config_sha256'] = config_hash
    for format in ('json', 'csv', 'pdf'):
        content, _ = export_report(result, format)
        (args.out / f'report.{format}').write_bytes(content)
    print(json.dumps({'event': 'exports_written', 'directory': str(args.out), 'rows': len(result['rows'])}), flush=True)


if __name__ == '__main__':
    main()
