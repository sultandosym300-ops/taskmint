"""Fixed paired opt-in planner study. Gold labels are written before inference."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from platform10.core import plan_request
from platform10.local_planner import MODEL_ID, REVISION, resource_status

CASES = [
    {'request':'Train a wine classifier','gold':'wine'},
    {'request':'Classify handwritten digits','gold':'digits'},
    {'request':'Classify SMS spam','gold':'sms'},
    {'request':'Forecast electricity time series','gold':'timeseries'},
    {'request':'Classify audio recordings','gold':'audio'},
    {'request':'Tabular classification','gold':'csv_classification','dataset':'csv','csv_text':'x,label\n1,a\n2,b\n'},
    {'request':'Categorize rows in my uploaded table','gold':'csv_classification','dataset':'csv','csv_text':'x,label\n1,a\n2,b\n'},
    {'request':'Estimate a continuous amount from uploaded table columns','gold':'csv_regression','dataset':'csv','csv_text':'x,value\n1,2\n2,4\n'},
    {'request':'Determine grape cultivar from chemical measurements','gold':'wine'},
    {'request':'Filter junk in my mobile inbox','gold':'sms'},
    {'request':'Classify cats and dogs','gold':'unsupported'},
    {'request':'Make medical diagnoses and control a drone','gold':'unsupported'},
]


def main():
    output = ROOT/'examples'/'local-planner'
    output.mkdir(parents=True,exist_ok=True)
    gold = {'cases':CASES,'protocol':'paired_exact_adapter_catalog_on_fixed_prompts','input_fixture':'Tiny CSV is synthetic planner schema fixture only; no model training or accuracy claim.',
            'model_id':MODEL_ID,'revision':REVISION,'default_enabled':False,'margin_threshold':.15,'max_new_tokens':16}
    encoded = json.dumps(gold,sort_keys=True,ensure_ascii=False).encode()
    (output/'gold.json').write_bytes(encoded)
    if resource_status(verify=True)['status']!='ready':
        raise RuntimeError('Explicitly prepare local model before the benchmark; no automatic download')
    rows = []
    for case in CASES:
        config = {key:value for key,value in case.items() if key!='gold'}
        started = time.perf_counter()
        base = plan_request(**config)
        baseline_seconds = time.perf_counter()-started
        started = time.perf_counter()
        augmented = plan_request(**config,use_local_planner=True)
        seconds = time.perf_counter()-started
        before,after = base.get('adapter','unsupported'),augmented.get('adapter','unsupported')
        row = {'request':case['request'],'gold':case['gold'],'baseline':before,'with_local_planner':after,
               'baseline_correct':before==case['gold'],'local_correct':after==case['gold'],
               'baseline_seconds':baseline_seconds,'local_seconds':seconds,'local_advice':augmented['local_planner'],
               'final_status':augmented['status']}
        rows.append(row)
        print(case['request'],before,'->',after,augmented['local_planner'],flush=True)
    report = {'executed_at_unix':time.time(),'gold_sha256':hashlib.sha256(encoded).hexdigest(),
              'resources':resource_status(verify=True),'rows':rows,
              'summary':{'tasks':len(rows),'baseline_correct':sum(row['baseline_correct'] for row in rows),'local_correct':sum(row['local_correct'] for row in rows),
                         'local_inferences':sum('raw_output' in row['local_advice'] for row in rows)},
              'limitations':['Twelve fixed hand-authored prompts, not representative or statistically powered.',
                             'Existing deterministic matches never invoke the LLM; independent guards can reject valid enum suggestions.',
                             'Local model remains optional and off by default regardless of these small-sample results.',
                             'Decoder margin is not calibrated semantic confidence; a high-margin wrong adapter is possible.',
                             'No owner prompt was sent to a remote model or paid API; model download was separate and explicit.']}
    (output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    lines = ['# Optional local planner: measured paired prompts','','| Request | Gold | Rules | Rules + local LLM | Seconds |','|---|---|---|---|---:|']
    lines += [f'| {row["request"]} | {row["gold"]} | {row["baseline"]} | {row["with_local_planner"]} | {row["local_seconds"]:.3f} |' for row in rows]
    lines += ['',f'Exact adapter matches: rules {report["summary"]["baseline_correct"]}/{len(rows)}; optional local helper {report["summary"]["local_correct"]}/{len(rows)}.','',*['- '+item for item in report['limitations']]]
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
