"""Fresh online accumulation smoke evidence; does not rerun frozen research."""
import json
from pathlib import Path
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from backend.main import create_app


def main():
    with tempfile.TemporaryDirectory(prefix='taskmint-online-memory-') as temp:
        with TestClient(create_app(Path(temp)/'evidence.sqlite3',False)) as client:
            session=client.post('/api/v1/auth/register',json={'email':'online-evidence@example.test','password':'local-online-evidence-password','confirm_password':'local-online-evidence-password'}).json()
            client.headers['X-CSRF-Token']=session['csrfToken']
            example=client.post('/api/v1/autonomy/examples/regression').json()
            m,d=example['model']['id'],example['dataset']['id']
            response=client.post('/api/v1/autonomy/jobs',json={'model':m,'dataset':d,'seconds':15,'trials':3,'epochs':3,'allowed_interventions':['fine_tune','learning_rate','regularize']})
            response.raise_for_status();ident=response.json()['id']
            deadline=time.monotonic()+50
            while time.monotonic()<deadline:
                job=client.get('/api/v1/autonomy/jobs/'+ident).json()
                if job['state'] not in ('queued','running'):break
                time.sleep(.1)
            if job['state']!='completed':raise RuntimeError(str(job))
            snapshot=client.get(f'/api/v1/autonomy/memory?model={m}&dataset={d}').json()
            cases=snapshot['cases']
            report={'protocol':'taskmint.online-memory-smoke/1','source':'explicitly synthetic bundled numeric regression example',
                    'seed':42,'state':job['state'],'training_costs':job['result']['costs'],
                    'partition_rows':{key:len(job['result']['manifest'][key]) for key in ('train','calibration','validation','memory','test')},
                    'persisted_cases':len(cases),'positive_control_intervals':sum(row['control_comparison']['status']=='supports_validation_benefit' for row in cases),
                    'cases':cases,'same_source_exclusion':snapshot['target_advice'],
                    'memory_enabled_by_default':False,'current_candidate_selected_before_memory':True,
                    'population_transfer_benefit_proven':False,
                    'limitations':['One synthetic source does not establish transfer benefit','Evidence can be negative or inconclusive and still accumulates honestly','Three compatible independent positive sources required before priors are enabled','Final test outcomes are absent from every memory case']}
    out=ROOT/'examples'/'online-memory';out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('state','partition_rows','persisted_cases','positive_control_intervals')}))
if __name__=='__main__':main()
