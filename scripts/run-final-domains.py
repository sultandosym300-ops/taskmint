"""Actual CPU domain evidence, retaining standalone safe checkpoints."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    from domains.vision import run_experiment as vision
    from domains.transformer import run_experiment as transformer
    out=ROOT/'examples'/'final-domains';out.mkdir(parents=True,exist_ok=True)
    for domain,run,seconds,epochs in [('vision',vision,30,12),('transformer',transformer,120,3)]:
        try:
            report=run({'seed':17,'seconds':seconds,'epochs':epochs})
            blobs=report.pop('artifact_blobs')
            for item in blobs:(out/item['filename']).write_bytes(item['payload'])
            (out/(domain+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            print(json.dumps({'domain':domain,'baseline':report['baseline'],'candidate':report['candidate'],'proof':report['proof']['accepted'],'costs':report['costs']}),flush=True)
        except Exception as exc:
            (out/(domain+'-failure.json')).write_text(json.dumps({'domain':domain,'status':'failed','error':str(exc)},indent=2),encoding='utf-8')
            raise
if __name__=='__main__':main()
