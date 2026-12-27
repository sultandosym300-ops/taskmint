"""Reproducible local creation smoke study, not a cross-system superiority study."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from platform10.core import run_task
from platform10.knowledge import KnowledgeEngine
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--online-source-check',action='store_true')
    args = parser.parse_args()
    output = ROOT/'examples'/'platform10'
    output.mkdir(parents=True,exist_ok=True)
    rows = []
    cases = [('wine','Train a wine classifier'),('audio','Classify spoken digits audio'),('timeseries','Forecast CO2 time series')]
    with threadpool_limits(limits=1):
        for case,request in cases:
            for seed in (7,17,29):
                started = time.perf_counter()
                result = run_task({'request':request,'seed':seed,'seconds':20})
                blobs = result.pop('artifact_blobs')
                if seed == 17:
                    for blob in blobs:
                        (output/f'{case}-{blob["role"]}.zip').write_bytes(blob['payload'])
                result['case'], result['seed'], result['end_to_end_seconds'] = case, seed, time.perf_counter()-started
                rows.append(result)
                print(case,seed,result['metrics'],flush=True)
    sources = []
    if args.online_source_check:
        engine = KnowledgeEngine(ROOT/'data'/'platform10-source-check')
        for source,query in [('commons','wine'),('openverse','wine'),('huggingface','sms'),('openstax','physics'),('gutenberg','physics'),('arxiv','machine learning')]:
            result = engine.search(source,query,limit=2)
            sources.append(result)
            print('source',source,result['status'],len(result['items']),flush=True)
    report = {'version':'10.0','executed_at_unix':time.time(),'rows':rows,'source_checks':sources,
              'scope':'Nine real training executions; packaged Wine, pinned two-digit single-speaker FSDD, NOAA monthly CO2 1990-2019.',
              'limitations':['Not a competitive benchmark. Dummy/persistence baselines only.',
                             'Published timings use warm local data caches; cold downloads are not included in these timings.',
                             'FSDD test contains only 10 recordings from one speaker; fixed split and deterministic models repeat across seeds.',
                             'CO2 temporal dependence prevents formal independent promotion; selected remains baseline and candidate can be explicitly downloaded.',
                             'No proof of 90% labor savings, 50% compute savings, general autonomy or scientific superiority.',
                             'Online metadata licenses and relevance require per-material review. Unavailable sources are reported honestly.']}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    lines = ['# Platform 10 real local creation study','','These are measured small-data smoke results, not claims of superiority.','', '| Case | Seed | Baseline | Candidate | End-to-end seconds |','|---|---:|---:|---:|---:|']
    for row in rows:
        metric = 'accuracy' if row['case'] != 'timeseries' else 'mae'
        lines.append(f'| {row["case"]} {metric} | {row["seed"]} | {row["metrics"]["baseline"][metric]:.5f} | {row["metrics"]["candidate"][metric]:.5f} | {row["end_to_end_seconds"]:.3f} |')
    lines += ['',*['- '+item for item in report['limitations']]]
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
