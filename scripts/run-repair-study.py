"""Freeze a 3.0 protocol and code identity before execution; retain authoritative raw evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repair3.runner import run_study,validate
from repair3.reporting import export_report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    config=validate(json.loads(args.config.read_text(encoding='utf-8-sig')))
    args.out.mkdir(parents=True,exist_ok=True)
    frozen=json.dumps(config,sort_keys=True,indent=2).encode()
    (args.out/'frozen-config.json').write_bytes(frozen)
    code={str(path.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(path.read_text(encoding='utf-8-sig').replace('\r\n','\n').encode()).hexdigest()
          for path in [*sorted((ROOT/'repair3').glob('*.py')),ROOT/'research/engine.py',ROOT/'research/evaluation.py']
          if path.name!='reporting.py'}
    (args.out/'frozen-code.json').write_text(json.dumps(code,indent=2),encoding='utf-8')
    sha=hashlib.sha256(frozen).hexdigest()
    print(json.dumps({'event':'protocol_frozen','sha256':sha,'config':config}),flush=True)
    result=run_study(config,emit=lambda event:print(json.dumps(event,allow_nan=False),flush=True))
    result['config_sha256']=sha
    result['code_manifest']=code
    result['base_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    for format in ('json','csv','pdf'):
        content,_=export_report(result,format)
        (args.out/f'report.{format}').write_bytes(content)
    print(json.dumps({'event':'exports_written','evaluations':len(result['rows']),'costs':result['total_costs']}),flush=True)


if __name__=='__main__':main()
